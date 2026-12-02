#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2023 The vLLM team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
"""HY4 Flash (HY4 Next) four-card E2E regression.

Scope
-----
One 4-NPU service: TP4 + EP, text-only, FP8 KV cache, DFly speculative
decoding and FULL_DECODE_ONLY graph replay.  This is the smallest topology
that still exercises the model's real execution path; the two-node and
four-node PD deployments are covered by the nightly suite instead.

Prerequisites
-------------
- Ascend 950DT (A5), 4 visible NPUs.
- vLLM with the HY4 Flash companion patch and ``VLLM_USE_V2_MODEL_RUNNER=1``.
- A HY4 Flash checkpoint.  Override the default path with
  ``HY4_FLASH_MODEL_PATH``.

Recording the golden baseline
-----------------------------
The first run on a new checkpoint/version should print the reference token
ids instead of asserting them::

    HY4_FLASH_RECORD_GOLDEN=1 pytest -sv \
        tests/e2e/pull_request/four_card/test_hy4_flash.py -k basic_greedy

Copy the printed ``GOLDEN_TOKEN_IDS`` into this file, then rerun without the
environment variable.  Until the list is filled, the exact-token assertion is
skipped and only the semantic checks run.
"""

import json
import os

# These must be set before vLLM is imported by tests.e2e.conftest.
os.environ.setdefault("VLLM_USE_V2_MODEL_RUNNER", "1")
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("PYTORCH_NPU_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HCCL_BUFFSIZE", "1024")

import pytest
import torch
from vllm import SamplingParams
from vllm.v1.metrics.reader import Counter, Vector

from tests.e2e.conftest import VllmRunner
from tests.e2e.pull_request.one_card.model_runner_v2.utils import (
    calculate_acceptance_per_pos,
)
from vllm_ascend.device.device_config import AscendDeviceType, get_ascend_device_type

MODEL = os.environ.get("HY4_FLASH_MODEL_PATH", "/home/hy4nxt")
TP_SIZE = 4
MAX_MODEL_LEN = int(os.environ.get("HY4_FLASH_MAX_MODEL_LEN", "8192"))
MAX_NUM_SEQS = 16
MAX_NUM_BATCHED_TOKENS = 4096
GPU_MEMORY_UTILIZATION = float(os.environ.get("HY4_FLASH_GPU_MEM_UTIL", "0.85"))
NUM_SPECULATIVE_TOKENS = 5

# Set to "ascend" for ModelSlim W4A8_MXFP checkpoints; leave unset for FP8.
# A 440 GB FP8 checkpoint is tight on four cards; W4A8 is the recommended
# four-card variant.  Use TP8 for FP8 if the runner has eight A5 NPUs.
QUANTIZATION = os.environ.get("HY4_FLASH_QUANTIZATION") or None
QUANT_LABEL = "W4A8" if QUANTIZATION else "W8A8"

# Optional Engram CPU offload, e.g.
# '{"cpu_offload":true,"dp_shared_memory":false}'.
ENGRAM_CONFIG = os.environ.get("HY4_FLASH_ENGRAM_CONFIG")
if ENGRAM_CONFIG:
    ENGRAM_CONFIG = json.loads(ENGRAM_CONFIG)

PROMPTS = [
    "The capital of France is",
    "2 + 2 =",
    "Hello, my name is",
]
MAX_TOKENS = 16

# Fill from a HY4_FLASH_RECORD_GOLDEN=1 run.  Each entry is the full
# prompt+generation token sequence returned by ``generate_greedy``.
GOLDEN_TOKEN_IDS: list[list[int]] = []


def _runner_kwargs() -> dict:
    kwargs = dict(
        max_model_len=MAX_MODEL_LEN,
        max_num_seqs=MAX_NUM_SEQS,
        max_num_batched_tokens=MAX_NUM_BATCHED_TOKENS,
        dtype="bfloat16",
        tensor_parallel_size=TP_SIZE,
        enable_expert_parallel=True,
        gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
        language_model_only=True,
        kv_cache_dtype="fp8",
        enable_prefix_caching=True,
        compilation_config={
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": [1, 2, 4, 8, 16],
        },
        speculative_config={
            "method": "dfly",
            "num_speculative_tokens": NUM_SPECULATIVE_TOKENS,
        },
        additional_config={
            "enable_mlapo": False,
            "enable_fused_mc2": 0,
            "multistream_overlap_shared_expert": True,
            "ascend_compilation_config": {"enable_npugraph_ex": False},
        },
    )
    if QUANTIZATION:
        kwargs["quantization"] = QUANTIZATION
    if ENGRAM_CONFIG:
        kwargs["engram_config"] = ENGRAM_CONFIG
    return kwargs


@pytest.fixture(scope="module")
def hy4_runner():
    """Load the 220B checkpoint once and reuse it across the module's checks."""
    if get_ascend_device_type() != AscendDeviceType.A5:
        pytest.skip("HY4 Flash requires Ascend 950DT (A5)")
    if torch.npu.device_count() < TP_SIZE:
        pytest.skip(f"HY4 Flash TP{TP_SIZE} requires {TP_SIZE} NPUs")

    with VllmRunner(MODEL, **_runner_kwargs()) as runner:
        yield runner


@pytest.mark.e2e_model(MODEL)
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="spec_decode,prefix_caching",
    parallel="TP,EP",
    deploy="pd_mix",
    hardware="A5",
    quantization=QUANT_LABEL,
    graph_mode="full_decode_only",
)
def test_hy4_flash_tp4_basic_greedy(hy4_runner):
    """Greedy accuracy and prefix-cache consistency on one TP4 service."""
    outputs = hy4_runner.generate_greedy(PROMPTS, MAX_TOKENS)
    assert len(outputs) == len(PROMPTS)

    for output_ids, output_str in outputs:
        assert output_ids, "HY4 Flash returned an empty token sequence"
        assert output_str.strip(), "HY4 Flash returned empty text"

    # Semantic checks catch a wrong/garbage checkpoint without a golden file.
    assert "Paris" in outputs[0][1], f"unexpected capital answer: {outputs[0][1]!r}"
    assert "4" in outputs[1][1], f"unexpected arithmetic answer: {outputs[1][1]!r}"

    if GOLDEN_TOKEN_IDS:
        for index, (output_ids, _) in enumerate(outputs):
            assert output_ids == GOLDEN_TOKEN_IDS[index], (
                f"token mismatch for prompt {PROMPTS[index]!r}: "
                f"got {output_ids}, expected {GOLDEN_TOKEN_IDS[index]}"
            )
    elif os.environ.get("HY4_FLASH_RECORD_GOLDEN") == "1":
        print("GOLDEN_TOKEN_IDS =", [output_ids for output_ids, _ in outputs], flush=True)
    else:
        pytest.skip(
            "GOLDEN_TOKEN_IDS is empty; rerun with "
            "HY4_FLASH_RECORD_GOLDEN=1 and copy the printed baseline"
        )

    # A second identical request must hit the local prefix cache and produce
    # the same tokens; this also proves the paged MLA cache path is stable.
    warm = hy4_runner.generate_greedy([PROMPTS[0]], MAX_TOKENS)[0]
    assert warm[0] == outputs[0][0], "prefix-cache hit changed the generated tokens"


@pytest.mark.e2e_model(MODEL)
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="spec_decode",
    parallel="TP,EP",
    deploy="pd_mix",
    hardware="A5",
    quantization=QUANT_LABEL,
    graph_mode="full_decode_only",
)
def test_hy4_flash_tp4_dfly_acceptance(hy4_runner):
    """DFly must actually draft and accept tokens, not silently fall back."""
    sampling = SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS)
    hy4_runner.generate(PROMPTS, sampling)

    metrics = hy4_runner.model.get_metrics()
    assert any(metric.name == "vllm:spec_decode_num_drafts" for metric in metrics), (
        "DFly did not report speculative-decoding metrics; it may have fallen back"
    )
    acceptance = calculate_acceptance_per_pos(metrics, NUM_SPECULATIVE_TOKENS, Counter, Vector)
    assert sum(acceptance) > 0, f"DFly accepted no draft tokens: {acceptance}"
    print(f"HY4 Flash DFly acceptance per position: {acceptance}", flush=True)
