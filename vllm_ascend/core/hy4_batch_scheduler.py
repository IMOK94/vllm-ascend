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
        transfer = config.kv_transfer_config
        if transfer is not None and (
            transfer.kv_connector != "AscendStoreConnector"
            or (transfer.kv_connector_extra_config or {}).get("load_async", False)
        ):
            raise ValueError("HY4BatchScheduler supports local KV or synchronous AscendStoreConnector only")
        self._consecutive_prefills = 0
        logger.info(
            "HY4 prefill isolation enabled: one prompt per prefill step, batched decoding after at most %d steps. "
            "This may increase time to first token and inter-token latency.",
            self.MAX_PREFILL_STEPS,
        )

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
        decode_ready = any(not req.is_prefill_chunk and not self._needs_no_more_steps(req) for req in self.running)
        prefill = (partial is not None or can_admit) and (
            not decode_ready or (not throttle_prefills and self._consecutive_prefills < self.MAX_PREFILL_STEPS)
        )

        # Temporarily use the existing per-request cadence gate. Keep every
        # request in self.running so its blocks, LoRA, counters and preemption
        # eligibility are visible to the parent scheduler. The cadence gate
        # also prevents a blocked admission from latching the idle-step cache
        # while deferred decodes still have work.
        postponed = []
        after_step = self.current_step + 2
        try:
            self.max_num_active_reqs = active + 1 if prefill and partial is None else 0
            for req in self.running:
                skip = req is not partial if prefill else req.is_prefill_chunk
                if skip and req.next_decode_eligible_step < after_step:
                    postponed.append((req, req.next_decode_eligible_step))
                    req.next_decode_eligible_step = after_step
            result = super().schedule(throttle_prefills=throttle_prefills)
        finally:
            self.max_num_active_reqs = previous_limit
            for req, eligible_step in postponed:
                req.next_decode_eligible_step = eligible_step

        if prefill:
            # On KV pressure or a blocked waiting queue, allow decodes to
            # drain immediately before retrying admission.
            if result.total_num_scheduled_tokens:
                self._consecutive_prefills += 1
            else:
                self._consecutive_prefills = self.MAX_PREFILL_STEPS
        else:
            self._consecutive_prefills = 0
        return result
