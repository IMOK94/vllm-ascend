# SPDX-License-Identifier: Apache-2.0
"""Opt-in HY4 prefill isolation with batched speculative decoding."""

from vllm.logger import logger
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.output import SchedulerOutput


class HY4BatchScheduler(AsyncScheduler):
    """Preserve each prompt's standalone prefill shape and batch all ready decodes.

    HY4 chooses projection, reduction and collective paths by token count.
    Admitting a second prompt or a decode into a prefill step changes that
    count and can split the new prompt at a different chunk boundary.
    This explicit accuracy policy trades prefill throughput for isolation.
    The ordinary scheduler still owns all requests, KV allocation, preemption,
    speculative tokens and the worker's persistent request slots.
    """

    # Bound decode starvation even with an unbounded arrival stream.
    MAX_PREFILL_STEPS = 8

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        config = self.vllm_config
        if (
            config.model_config.hf_text_config.model_type != "hy_v4_flash"
            or config.model_config.quantization != "fp8"
            or config.device_config.device_type != "npu"
            or not config.parallel_config.enable_expert_parallel
            or config.parallel_config.tensor_parallel_size not in (4, 8)
            or config.parallel_config.data_parallel_size != 1
            or config.parallel_config.pipeline_parallel_size != 1
            or config.parallel_config.prefill_context_parallel_size != 1
            or not config.scheduler_config.async_scheduling
        ):
            raise ValueError(
                "HY4BatchScheduler requires HY4 Flash FP8 on NPU, TP4/8, EP, DP1, PP1, PCP1 and async scheduling"
            )
        if config.scheduler_config.long_prefill_token_threshold:
            raise ValueError("HY4BatchScheduler requires long_prefill_token_threshold=0 to preserve chunk sizes")
        if self.max_num_scheduled_tokens < config.scheduler_config.max_num_batched_tokens:
            raise ValueError("HY4BatchScheduler requires equal prefill and scheduler token budgets")
        transfer = config.kv_transfer_config
        if transfer is not None and (
            transfer.kv_connector != "AscendStoreConnector"
            or (transfer.kv_connector_extra_config or {}).get("load_async", False)
        ):
            raise ValueError("HY4BatchScheduler supports local KV or synchronous AscendStoreConnector only")
        grid = config.compilation_config.decode_cudagraph_capture_request_sizes
        self._decode_width = grid[0] if grid and len(grid) == 1 else None
        self._last_served: dict[str, int] = {}
        if self._decode_width:
            spec = config.speculative_config
            draft_slots = spec.max_num_new_slots_for_drafting if spec else 0
            q = 1 + self.num_spec_tokens
            graph_limit = config.compilation_config.max_decode_cudagraph_capture_tokens
            if (
                self._decode_width * q > self.max_num_scheduled_tokens
                or self._decode_width * (q + draft_slots) > config.scheduler_config.max_num_batched_tokens
                or (graph_limit is not None and self._decode_width * q > graph_limit)
            ):
                raise ValueError("HY4 fixed decode width exceeds the token budget")
        self._consecutive_prefills = 0
        if self._decode_width:
            logger.info("HY4 fixed decode graph: at most %d requests per step", self._decode_width)
        logger.info(
            "HY4 prefill isolation enabled: one prompt per prefill step, batched decoding after at most %d steps. "
            "This may increase time to first token and inter-token latency.",
            self.MAX_PREFILL_STEPS,
        )

    def _decode_group(self, ready: list[str]) -> set[str] | None:
        width = self._decode_width
        if not width or len(ready) <= 1:
            return None

        # Serve the oldest requests first. Only successful schedules advance
        # the clock, even as the set of ready decodes changes.
        ready.sort(key=lambda key: self._last_served.get(key, self.current_step))
        if width > 1 and self.num_spec_tokens:
            # vLLM clips the verification query at the model length. A clipped
            # request must not force other requests off their uniform graph.
            limit = self.max_model_len - self.num_sampled_tokens_per_step - (1 + self.num_spec_tokens)
            full = [key for key in ready if self.requests[key].num_computed_tokens <= limit]
            if not full or full[0] != ready[0]:
                return {ready[0]}
            ready = full
        return set(ready[:width])

    def _prefill_budget(self, ready_count: int) -> int:
        return self.MAX_PREFILL_STEPS

    def _extra_decode_group(self, ready: list[str]) -> set[str] | None:
        return None

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        if self.pause_state == PauseState.PAUSED_ALL:
            return super().schedule(throttle_prefills=throttle_prefills)

        active, waiting = self.get_request_counts()
        active += self.num_waiting_for_streaming_input
        previous_limit = self.max_num_active_reqs
        partial = next((req for req in self.running if req.is_prefill_chunk), None)
        can_admit = (
            waiting > 0
            and active < previous_limit
            and (self.pause_state == PauseState.UNPAUSED or bool(self.kv_holding_waiting))
        )
        ready = [
            req.request_id
            for req in self.running
            if not req.is_prefill_chunk
            and not self._needs_no_more_steps(req)
            and req.next_decode_eligible_step <= self.current_step + 1
        ]
        prefill = (partial is not None or can_admit) and (
            not ready or (not throttle_prefills and self._consecutive_prefills < self._prefill_budget(len(ready)))
        )

        # Temporarily use the existing per-request cadence gate. Keep every
        # request in self.running so its blocks, LoRA, counters and preemption
        # eligibility are visible to the parent scheduler. The cadence gate
        # also prevents a blocked admission from latching the idle-step cache
        # while deferred decodes still have work.
        selected = self._extra_decode_group(ready) if prefill else self._decode_group(ready)
        if selected:
            prefill = False
        postponed = []
        after_step = self.current_step + 2
        try:
            self.max_num_active_reqs = active + 1 if prefill and partial is None else 0
            for req in self.running:
                skip = req is not partial if prefill else req.is_prefill_chunk
                if selected is not None and req.request_id not in selected:
                    skip = True
                if skip and req.next_decode_eligible_step < after_step:
                    postponed.append((req, req.next_decode_eligible_step))
                    req.next_decode_eligible_step = after_step
            result = super().schedule(throttle_prefills=throttle_prefills)
        finally:
            self.max_num_active_reqs = previous_limit
            for req, eligible_step in postponed:
                req.next_decode_eligible_step = eligible_step

        if self._decode_width:
            served = result.num_scheduled_tokens
            self._last_served = {
                req.request_id: self.current_step
                if req.request_id in served
                else self._last_served.get(req.request_id, self.current_step)
                for req in self.running
            }
        self._record_step(prefill, result)
        return result

    def _record_step(self, prefill: bool, result: SchedulerOutput) -> None:
        if prefill:
            # On KV pressure or a blocked waiting queue, allow decodes to
            # drain immediately before retrying admission.
            if result.total_num_scheduled_tokens:
                self._consecutive_prefills += 1
            else:
                self._consecutive_prefills = self.MAX_PREFILL_STEPS
        else:
            self._consecutive_prefills = 0


class HY4InterleavedScheduler(HY4BatchScheduler):
    """Overlap paired decoding with prompt processing without mixing their rows."""

    def _prefill_budget(self, ready_count: int) -> int:
        # Do not run a padded single decode just because a second prompt
        # has not been admitted yet. Preserve the original starvation bound.
        if self._decode_width == 2 and ready_count >= 2:
            return 1
        return super()._prefill_budget(ready_count)


class HY4StreamScheduler(HY4InterleavedScheduler):
    """Give ready pairs more decode steps after an isolated prefill."""

    LONG_PREFILL_TOKENS = 512
    # (decode steps, prefill steps), including the normal interleaved step.
    # A long prefill can otherwise stall several rounds of outstanding
    # streams. Three paired verifications bound that backlog on TP8.
    LONG_DECODE_RATIO = (3, 1)
    SHORT_DECODE_RATIO = (7, 4)
    MAX_CATCHUP_PAIRS = 2
    REFILL_MIN_READY = 16
    REFILL_MAX_WAITING = 2
    REFILL_EXIT_WAITING = 8
    DRAIN_PAIRS = 3

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._long_prefill_step: int | None = None
        self._catchup_left = 0
        self._drained_pairs = 0
        self._refilling = False
        self._pair_ratio: tuple[int, int] | None = None
        self._extra_pairs = 0
        self._remainders = {self.SHORT_DECODE_RATIO: 0, self.LONG_DECODE_RATIO: 0}
        if any(not 0 < prefills <= decodes for decodes, prefills in self._remainders):
            raise ValueError("Decode ratios require at least one decode step per prefill")

    def _extra_decode_group(self, ready: list[str]) -> set[str] | None:
        if self._decode_width != 2 or len(ready) < 2:
            return None
        marker = self._long_prefill_step
        if not self._extra_pairs and marker is None:
            return None
        if marker is None and self._refilling and len(ready) >= self.REFILL_MIN_READY:
            # Do not mistake the tail of the first burst for new arrivals.
            # A genuine refill can skip a bonus, never the ordinary pair.
            _, waiting = self.get_request_counts()
            if 0 < waiting <= self.REFILL_MAX_WAITING and not any(r.is_prefill_chunk for r in self.running):
                return None
        # At high sustained occupancy, one rotation would require many
        # extra pairs. Keep the normal budget if even two more pairs could
        # not cover a rotation. This limit does not reduce ordinary steps.
        if marker is not None and not self._extra_pairs:
            pairs, prefills = self.LONG_DECODE_RATIO
            capacity = self._decode_width * (pairs // prefills + self.MAX_CATCHUP_PAIRS)
            if len(ready) > capacity:
                return None
        group = self._decode_group(ready)
        if not group or len(group) != 2:
            return None
        if self._extra_pairs:
            return group
        # Bound catch-up so a large backlog cannot starve a new prompt.
        # Only pairs containing a stream older than the last long prefill
        # can extend the budget. A clipped or lone decoder never qualifies.
        if (
            marker is not None
            and self._catchup_left
            and any(self._last_served.get(key, marker) < marker for key in group)
        ):
            return group
        return None

    def _record_step(self, prefill: bool, result: SchedulerOutput) -> None:
        super()._record_step(prefill, result)
        if self._decode_width != 2:
            return
        scheduled = result.num_scheduled_tokens
        active, waiting = self.get_request_counts()
        # A small cluster of new arrivals pauses the shortcut. Only
        # a fresh burst or a thin active set resets the drain history.
        if active < self.REFILL_MIN_READY or waiting > self.REFILL_EXIT_WAITING:
            self._refilling = False
            self._drained_pairs = 0
        elif not prefill and len(scheduled) == 2 and not waiting:
            self._drained_pairs = min(self._drained_pairs + 1, self.DRAIN_PAIRS)
            if self._drained_pairs == self.DRAIN_PAIRS:
                self._refilling = True
        else:
            self._drained_pairs = 0
        if prefill:
            # Count the scheduled suffix, including a chunk tail after a hit.
            # A new prompt replaces any unspent steps from the last prompt.
            self._extra_pairs = 0
            rows = sum(scheduled.values())
            self._pair_ratio = None
            self._long_prefill_step = None
            self._catchup_left = 0
            if rows >= self.LONG_PREFILL_TOKENS:
                self._catchup_left = self.MAX_CATCHUP_PAIRS
                self._long_prefill_step = self.current_step
                self._pair_ratio = self.LONG_DECODE_RATIO
            elif rows:
                req = self.requests.get(next(iter(scheduled)))
                # A full short prompt has less attention work to amortize
                # than an equally short suffix of a long prompt. Retain the
                # original one-pair cadence for short or unknown requests.
                if req is not None and req.num_prompt_tokens >= self.LONG_PREFILL_TOKENS:
                    self._pair_ratio = self.SHORT_DECODE_RATIO
        elif len(scheduled) != 2:
            self._catchup_left = 0
            self._long_prefill_step = None
            self._pair_ratio = None
            self._extra_pairs = 0
        elif self._pair_ratio is not None:
            # Only advance the fraction when the first pair actually ran.
            ratio = self._pair_ratio
            self._pair_ratio = None
            decodes, prefills = ratio
            self._extra_pairs, self._remainders[ratio] = divmod(self._remainders[ratio] + decodes - prefills, prefills)
        elif self._extra_pairs:
            self._extra_pairs -= 1
        elif self._catchup_left:
            self._catchup_left -= 1
            if not self._catchup_left:
                self._long_prefill_step = None
