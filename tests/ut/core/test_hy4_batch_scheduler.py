# SPDX-License-Identifier: Apache-2.0
"""Exercise admission and retry against the vLLM scheduler and CPU block manager."""

import unittest
from unittest.mock import patch

from tests.ut.distributed.kv_transfer import kv_connector_utils as fixtures
from vllm_ascend.core.hy4_batch_scheduler import HY4BatchScheduler


class TestHY4BatchScheduler(unittest.TestCase):
    def scheduler(self, *lengths, threshold=0):
        cfg = fixtures.create_vllm_config(max_num_batched_tokens=1024, block_size=128)
        cfg.kv_transfer_config = None
        cfg.device_config.device_type = "npu"
        cfg.model_config.hf_text_config.model_type = "hy_v4_flash"
        cfg.model_config.quantization = "fp8"
        cfg.parallel_config.tensor_parallel_size = 8
        cfg.parallel_config.enable_expert_parallel = True
        cfg.scheduler_config.async_scheduling = True
        cfg.scheduler_config.long_prefill_token_threshold = threshold
        with patch.object(fixtures, "Scheduler", HY4BatchScheduler):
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
