# SPDX-License-Identifier: Apache-2.0
"""Exercise admission and retry against the vLLM scheduler and CPU block manager."""

import unittest
from unittest.mock import patch

from tests.ut.distributed.kv_transfer import kv_connector_utils as fixtures
from vllm_ascend.core.hy4_batch_scheduler import HY4BatchScheduler, HY4InterleavedScheduler, HY4StreamScheduler


class TestHY4BatchScheduler(unittest.TestCase):
    def scheduler(self, *lengths, threshold=0, grid=None, budget=None, cls=HY4BatchScheduler):
        cfg = fixtures.create_vllm_config(max_num_batched_tokens=1024, block_size=128)
        cfg.kv_transfer_config = None
        cfg.device_config.device_type = "npu"
        cfg.model_config.hf_text_config.model_type = "hy_v4_flash"
        cfg.model_config.quantization = "fp8"
        cfg.parallel_config.tensor_parallel_size = 8
        cfg.parallel_config.enable_expert_parallel = True
        cfg.scheduler_config.async_scheduling = True
        cfg.scheduler_config.long_prefill_token_threshold = threshold
        cfg.scheduler_config.max_num_scheduled_tokens = budget
        cfg.compilation_config.decode_cudagraph_capture_request_sizes = grid
        with patch.object(fixtures, "Scheduler", cls):
            scheduler = fixtures.create_scheduler(cfg)
        for i, n in enumerate(lengths, start=1):
            scheduler.add_request(fixtures.create_request(i, num_tokens=n, block_size=128))
        return scheduler

    def test_keep_prefill_unmixed_and_decode_multiple_requests(self):
        # Neither id-1's ready decode nor id-3 may join id-2's single-token tail.
        scheduler = self.scheduler(704, 1025, 512)
        for i, n in ((1, 704), (2, 1024), (2, 1), (3, 512)):
            self.assertEqual(scheduler.schedule().num_scheduled_tokens, {f"id-{i}": n})
        self.assertEqual(scheduler.schedule().num_scheduled_tokens, {"id-1": 1, "id-2": 1, "id-3": 1})

    def test_pair_two_three_row_verifications_with_a_waiting_prompt(self):
        scheduler = self.scheduler(512, 576, 704, grid=[2])
        scheduler.num_spec_tokens = 2
        scheduler.max_num_active_reqs = 2
        self.assertEqual(scheduler.schedule().num_scheduled_tokens, {"id-1": 512})
        self.assertEqual(scheduler.schedule().num_scheduled_tokens, {"id-2": 576})
        step = scheduler.schedule()
        self.assertEqual(step.num_scheduled_tokens, {"id-1": 3, "id-2": 3})
        self.assertEqual(step.total_num_scheduled_tokens, 6)
        drafts = {key: len(tokens) for key, tokens in step.scheduled_spec_decode_tokens.items()}
        self.assertEqual(drafts, {"id-1": 2, "id-2": 2})
        self.assertEqual([r.request_id for r in scheduler.waiting], ["id-3"])

    def test_interleave_only_after_two_requests_are_ready(self):
        scheduler = self.scheduler(512, 576, 704, 640, grid=[2], cls=HY4InterleavedScheduler)
        scheduler.num_spec_tokens = 2
        self.assertEqual(scheduler.schedule().num_scheduled_tokens, {"id-1": 512})
        self.assertEqual(scheduler.schedule().num_scheduled_tokens, {"id-2": 576})
        self.assertEqual(scheduler.schedule().num_scheduled_tokens, {"id-1": 3, "id-2": 3})
        self.assertEqual(scheduler.schedule().num_scheduled_tokens, {"id-3": 704})
        served = scheduler.schedule().num_scheduled_tokens
        self.assertEqual(sorted(served.values()), [3, 3])
        self.assertEqual(scheduler.schedule().num_scheduled_tokens, {"id-4": 640})
        self.assertIn("id-3", scheduler.schedule().num_scheduled_tokens)

    def test_interleaved_fallback_preserves_other_capture_sizes(self):
        for cls in (HY4InterleavedScheduler, HY4StreamScheduler):
            with self.subTest(cls=cls):
                scheduler = self.scheduler(512, 576, 704, 640, grid=[1], cls=cls)
                for index in range(4):
                    self.assertEqual(list(scheduler.schedule().num_scheduled_tokens), [f"id-{index + 1}"])

    def test_stream_interleaves_actual_pairs_by_prefill_length(self):
        class QuarterScheduler(HY4StreamScheduler):
            LONG_DECODE_RATIO = (3, 2)
            SHORT_DECODE_RATIO = (5, 4)

        # The first prompt has no partner. Long and short chunks alternate
        # independently. After the sixth prefill, the fractional policy
        # spends two ordinary pairs, then covers its remaining older stream.
        lengths = (512, 511, 512, 128, 192, 576, 128, 256)
        for cls, steps in (
            (HY4StreamScheduler, (0, 1, 3, 1, 1, 3, 1, 1)),
            (QuarterScheduler, (0, 1, 1, 1, 1, 3, 1, 1)),
        ):
            with self.subTest(cls=cls):
                scheduler = self.scheduler(*lengths, grid=[2], cls=cls)
                scheduler.num_spec_tokens = 2
                for index, (rows, pairs) in enumerate(zip(lengths, steps), start=1):
                    self.assertEqual(scheduler.schedule().num_scheduled_tokens, {f"id-{index}": rows})
                    for _ in range(pairs):
                        served = scheduler.schedule().num_scheduled_tokens
                        self.assertEqual(list(served.values()), [3, 3])

    def test_stream_distinguishes_equal_suffix_and_short_prompt(self):
        scheduler = self.scheduler(512, 65, grid=[2], cls=HY4StreamScheduler)
        step = scheduler.schedule()
        self.assertEqual(scheduler._pair_ratio, (3, 1))
        step.num_scheduled_tokens = {"id-1": 65}
        scheduler._record_step(True, step)
        self.assertEqual(scheduler._pair_ratio, (7, 4))
        step.num_scheduled_tokens = {"id-2": 65}
        scheduler._record_step(True, step)
        self.assertIsNone(scheduler._pair_ratio)
        step.num_scheduled_tokens = {"released": 65}
        scheduler._record_step(True, step)
        self.assertIsNone(scheduler._pair_ratio)

    def test_stream_short_suffixes_carry_fraction_between_actual_pairs(self):
        scheduler = self.scheduler(512, 512, grid=[2], cls=HY4StreamScheduler)
        step = scheduler.schedule()
        for extra in (0, 1, 1, 1, 0):
            step.num_scheduled_tokens = {"id-1": 128}
            scheduler._record_step(True, step)
            step.num_scheduled_tokens = {"id-1": 3, "id-2": 3}
            scheduler._record_step(False, step)
            self.assertEqual(scheduler._extra_pairs, extra)

    def test_stream_bound_old_pairs_per_long_prefill(self):
        scheduler = self.scheduler(*([512] * 12), grid=[2], cls=HY4StreamScheduler)
        step = scheduler.schedule()
        marker = scheduler.current_step
        ids = list(scheduler.requests)[:8]
        scheduler._last_served = dict.fromkeys(ids, marker - 1)
        for _ in range(3):
            group = scheduler._decode_group(ids.copy())
            step.num_scheduled_tokens = dict.fromkeys(group, 3)
            scheduler._record_step(False, step)
            scheduler._last_served.update(dict.fromkeys(group, marker + 1))
        self.assertEqual(scheduler._extra_pairs, 0)
        self.assertIsNone(scheduler._extra_decode_group(ids[:6]))
        self.assertIsNone(scheduler._extra_decode_group(ids[-1:]))
        # Eleven ready streams cannot fit in a 3+2 pair rotation.
        self.assertIsNone(scheduler._extra_decode_group(list(scheduler.requests)[:11]))
        # Even if all streams remain overdue, the budget must expire.
        for _ in range(2):
            self.assertEqual(scheduler._extra_decode_group(ids.copy()), set(ids[6:]))
            step.num_scheduled_tokens = dict.fromkeys(ids[6:], 3)
            scheduler._record_step(False, step)
        self.assertIsNone(scheduler._extra_decode_group(ids.copy()))

    def test_stream_admit_small_refill_queue_before_optional_pair(self):
        scheduler = self.scheduler(*([512] * 20), grid=[2], cls=HY4StreamScheduler)
        ready = list(scheduler.requests)[:16]
        step = scheduler.schedule()
        step.num_scheduled_tokens = dict.fromkeys(ready[:2], 3)
        scheduler._long_prefill_step = None
        scheduler._pair_ratio = None
        scheduler._extra_pairs = 1
        with patch.object(scheduler, "get_request_counts", return_value=(16, 1)):
            self.assertEqual(scheduler._extra_decode_group(ready.copy()), set(ready[:2]))
        with patch.object(scheduler, "get_request_counts", return_value=(16, 0)):
            for _ in range(3):
                scheduler._record_step(False, step)
        scheduler._extra_pairs = 1
        for waiting in [1, 2, 3]:
            with patch.object(scheduler, "get_request_counts", return_value=(16, waiting)):
                group = scheduler._extra_decode_group(ready.copy())
                self.assertEqual(group, None if waiting <= 2 else set(ready[:2]))
                self.assertEqual(scheduler._extra_decode_group(ready[:15]), set(ready[:2]))
                self.assertEqual(scheduler._extra_pairs, 1)
        with patch.object(scheduler, "get_request_counts", return_value=(16, 3)):
            scheduler._record_step(False, step)
            self.assertTrue(scheduler._refilling)
        with patch.object(scheduler, "get_request_counts", return_value=(16, 9)):
            scheduler._record_step(False, step)
            self.assertFalse(scheduler._refilling)

    def test_stream_drops_extra_decode_when_only_one_request_is_eligible(self):
        scheduler = self.scheduler(512, 512, 128, 192, grid=[2], cls=HY4StreamScheduler)
        scheduler.schedule()
        scheduler.schedule()
        self.assertEqual(scheduler.schedule().num_scheduled_tokens, {"id-1": 1, "id-2": 1})
        scheduler.running[0].next_decode_eligible_step = scheduler.current_step + 2
        self.assertEqual(scheduler.schedule().num_scheduled_tokens, {"id-3": 128})
        self.assertEqual(list(scheduler.schedule().num_scheduled_tokens.values()), [1, 1])
        self.assertEqual(scheduler.schedule().num_scheduled_tokens, {"id-4": 192})

    def test_stream_blocked_admission_runs_one_pair_before_retry(self):
        scheduler = self.scheduler(512, 512, 704, grid=[2], cls=HY4StreamScheduler)
        scheduler.schedule()
        scheduler.schedule()
        for _ in range(3):
            self.assertEqual(scheduler.schedule().num_scheduled_tokens, {"id-1": 1, "id-2": 1})
        with patch.object(scheduler.kv_cache_manager, "allocate_slots", return_value=None):
            self.assertEqual(scheduler.schedule().num_scheduled_tokens, {})
        self.assertEqual(scheduler.schedule().num_scheduled_tokens, {"id-1": 1, "id-2": 1})
        self.assertEqual(scheduler.schedule().num_scheduled_tokens, {"id-3": 704})

    def test_rotate_decodes_on_a_single_capture_size(self):
        scheduler = self.scheduler(512, 576, 704, 640, grid=[2])
        for i in range(4):
            self.assertEqual(list(scheduler.schedule().num_scheduled_tokens), [f"id-{i + 1}"])
        self.assertEqual(scheduler.schedule().num_scheduled_tokens, {"id-1": 1, "id-2": 1})
        self.assertEqual(scheduler.schedule().num_scheduled_tokens, {"id-3": 1, "id-4": 1})

    def test_do_not_fill_a_partial_decode_with_ineligible_requests(self):
        scheduler = self.scheduler(512, 576, 704, grid=[2])
        for _ in range(3):
            scheduler.schedule()
        first, second, _ = scheduler.running
        first.next_decode_eligible_step = second.next_decode_eligible_step = scheduler.current_step + 3
        self.assertEqual(scheduler.schedule().num_scheduled_tokens, {"id-3": 1})
        self.assertEqual(first.next_decode_eligible_step, scheduler.current_step + 2)

    def test_unserved_decode_precedes_a_new_admission(self):
        scheduler = self.scheduler(512, 576, 704, grid=[1])
        scheduler.MAX_PREFILL_STEPS = 2
        scheduler.schedule()
        scheduler.schedule()
        self.assertEqual(scheduler.schedule().num_scheduled_tokens, {"id-1": 1})
        self.assertEqual(scheduler.schedule().num_scheduled_tokens, {"id-3": 704})
        self.assertEqual(scheduler.schedule().num_scheduled_tokens, {"id-2": 1})

    def test_rejects_incompatible_token_budgets(self):
        with self.assertRaisesRegex(ValueError, "equal prefill and scheduler"):
            self.scheduler(budget=512)
        with self.assertRaisesRegex(ValueError, "fixed decode width"):
            self.scheduler(grid=[1025])

    def test_clip_near_context_limit_separately(self):
        scheduler = self.scheduler(512, 576, 704, grid=[4])
        scheduler.num_spec_tokens = 5
        limit = scheduler.max_model_len - scheduler.num_sampled_tokens_per_step
        for req, left in zip(scheduler.requests.values(), [6, 4, 20]):
            req.num_computed_tokens = limit - left
        self.assertEqual(scheduler._decode_group(["id-1", "id-2", "id-3"]), {"id-1", "id-3"})
        self.assertEqual(scheduler._decode_group(["id-2", "id-1", "id-3"]), {"id-2"})

    def test_multisize_grid_keeps_default_decode_behavior(self):
        scheduler = self.scheduler(512, 576, 704, grid=[1, 2])
        for _ in range(3):
            scheduler.schedule()
        self.assertEqual(scheduler.schedule().num_scheduled_tokens, {"id-1": 1, "id-2": 1, "id-3": 1})

    def test_rejects_batch_dependent_prefill_threshold(self):
        with self.assertRaisesRegex(ValueError, "long_prefill_token_threshold=0"):
            self.scheduler(threshold=128)

    def test_bound_prefill_streak_when_more_prompts_are_waiting(self):
        scheduler = self.scheduler(512, 576, 704)
        scheduler.MAX_PREFILL_STEPS = 2
        scheduler.schedule()
        scheduler.schedule()
        self.assertEqual(scheduler.schedule().num_scheduled_tokens, {"id-1": 1, "id-2": 1})
        self.assertEqual(scheduler.schedule().num_scheduled_tokens, {"id-3": 704})

    def test_blocked_admission_releases_deferred_decode(self):
        scheduler = self.scheduler(512, 704)
        scheduler.schedule()
        first = scheduler.running[0]
        eligible = first.next_decode_eligible_step
        limit = scheduler.max_num_active_reqs
        with patch.object(scheduler.kv_cache_manager, "allocate_slots", return_value=None):
            self.assertEqual(scheduler.schedule().num_scheduled_tokens, {})
        self.assertEqual(scheduler.max_num_active_reqs, limit)
        self.assertEqual(first.next_decode_eligible_step, eligible)
        self.assertEqual(scheduler.schedule().num_scheduled_tokens, {"id-1": 1})
        self.assertEqual(scheduler.schedule().num_scheduled_tokens, {"id-2": 704})

    def test_admission_error_restores_decode_cadence(self):
        scheduler = self.scheduler(512, 704)
        scheduler.schedule()
        first = scheduler.running[0]
        eligible = first.next_decode_eligible_step
        limit = scheduler.max_num_active_reqs
        with (
            patch.object(scheduler.kv_cache_manager, "allocate_slots", side_effect=RuntimeError("interrupted")),
            self.assertRaisesRegex(RuntimeError, "interrupted"),
        ):
            scheduler.schedule()
        self.assertEqual(scheduler.max_num_active_reqs, limit)
        self.assertEqual(first.next_decode_eligible_step, eligible)
