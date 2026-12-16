# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.hy_v4_flash import encode_indexpool_fp8 as pack_c8_queries_ops
from vllm_ascend.ops.triton.hy_v4_flash import select_indexpool as select_indexpool_ops
from vllm_ascend.ops.triton.hy_v4_flash.attention_ops import native_indexpool_select
from vllm_ascend.ops.triton.hy_v4_flash.indexpool_cache import copy_pool_keys

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5")


@pytest.mark.parametrize("batch,quantized", [(1, False), (1, True), (16, False), (16, True), (32, False), (32, True)])
@torch.inference_mode()
def test_cann_indexpool_keeps_request_topk_and_partial_group(batch, quantized):
    queries, heads, width, groups, page, budget, ratio = 6, 16, 128, 640, 16, 511, 4
    ranks = (torch.arange(groups)[None] + 17 * torch.arange(batch)[:, None]).remainder(groups)
    # Adjacent ranks remain distinct after BF16/FP8 rounding, avoiding a tie
    # oracle that would incorrectly require one particular valid TopK order.
    keys = (1.125 ** ranks.float()).bfloat16()[..., None].expand(-1, -1, width).contiguous()
    table = torch.arange(batch * (groups // page), dtype=torch.int32).reshape(batch, -1).flip(1).contiguous()
    pages = torch.empty(batch * groups // page, page, 1, width, dtype=torch.bfloat16, device="npu")
    pages[table.flatten().long().to("npu")] = keys.reshape(-1, page, 1, width).to("npu")
    scales = None
    if quantized:
        codes, scales = pack_c8_queries_ops.pack_c8_queries(pages)
        pages, scales = codes, scales.reshape(-1, page, 1)
    end = torch.tensor([min((511 + i % 3 * 64) * ratio + 2, groups * ratio - 1) for i in range(batch)])
    visible = end[:, None] - torch.arange(queries - 1, -1, -1)
    visible[0, 0] = -1
    query = torch.full((batch * queries, heads, width), 1 / width, dtype=torch.bfloat16, device="npu")
    weights = torch.ones(batch, queries, heads, device="npu")
    expected = torch.full((batch, queries, (budget + 1) * ratio), -1, dtype=torch.int64)
    for request in range(batch):
        for row in range(queries):
            position = int(visible[request, row])
            cutoff = position // ratio
            if cutoff <= budget:
                length = max(0, position + 1)
                expected[request, row, :length] = torch.arange(length)
            else:
                chosen = ranks[request, :cutoff].argsort()[-budget:].sort().values
                expected[request, row, : budget * ratio] = (chosen[:, None] * ratio + torch.arange(ratio)).flatten()
                tail = cutoff * ratio + torch.arange(ratio)
                expected[request, row, budget * ratio :] = tail.masked_fill(tail > position, -1)
    table, visible = table.to("npu"), visible.to("npu")
    if quantized:
        actual = select_indexpool_ops.select_pages(query, weights, pages, table, visible, groups, scales=scales)
    else:
        # The BF16 accuracy policy calls CANN one request at a time.
        actual = torch.cat(
            [
                select_indexpool_ops.select_pages(
                    query.reshape(batch, queries, heads, width)[request],
                    weights[request : request + 1],
                    pages,
                    table[request : request + 1],
                    visible[request : request + 1],
                    groups,
                )
                for request in range(batch)
            ]
        )
    assert torch.equal(actual.cpu(), expected)


@pytest.mark.parametrize("pads", [0, 1, 2, 5, 6])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@torch.inference_mode()
def test_hy4_contiguous_indexpool_padded_geometry(pads, dtype):
    visible = torch.arange(4090, 4096, dtype=dtype)
    visible[6 - pads :] = -1
    expected = select_indexpool_ops._indexpool_selection_geometry(visible)
    actual = select_indexpool_ops._indexpool_selection_geometry(visible.to("npu"))
    for device, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(device.cpu(), reference)


@torch.inference_mode()
def test_hy4_contiguous_indexpool_reuses_buffer_with_trailing_padding():
    # A poisoned tail detects any dependence on keys outside seqused_k.
    # Reuse the same workspace across long -> short -> long transitions.
    rows, width, groups, block, ratio, budget = 6, 128, 768, 64, 4, 511
    table = torch.arange(groups * ratio // block, dtype=torch.int32).flip(0).to("npu")
    cache = torch.zeros((groups * ratio, 1000), dtype=torch.uint8, device="npu")
    keys = (1.125 ** (torch.arange(groups).float() - 384)).bfloat16()[:, None].expand(-1, width).contiguous().to("npu")
    copy_pool_keys(cache, table, keys, 0, block, ratio, write=True)
    query = torch.full((rows, 16, width), 1 / width, dtype=torch.bfloat16, device="npu")
    weights = torch.ones(rows, 16, device="npu")
    scratch = torch.full_like(keys, 1e23)
    for length, pads in ((2556, 2), (384, 0), (2048, 0), (2049, 0), (2305, 1)):
        end = length // ratio
        before = scratch.clone()
        copy_pool_keys(
            cache,
            table,
            scratch,
            0,
            block,
            ratio,
            write=False,
            end_group=torch.tensor(end, device="npu"),
            min_read_groups=budget + 1,
        )
        bound = max(end, budget + 1)
        assert torch.equal(scratch[:end], keys[:end])
        assert torch.equal(scratch[end:bound], torch.zeros_like(scratch[end:bound]))
        assert torch.equal(scratch[bound:], before[bound:])
        if length <= (budget + 1) * ratio:
            continue
        visible = torch.arange(length - rows, length)
        visible[rows - pads :] = -1
        actual = native_indexpool_select(query, weights, scratch, visible.to("npu"), fuse_postprocess=True).cpu()
        for i, position in enumerate(visible.tolist()):
            cutoff = position // ratio
            if cutoff <= budget:
                continue  # The decode dispatcher substitutes dense rows.
            history = torch.arange((cutoff - budget) * ratio, cutoff * ratio)
            tail = cutoff * ratio + torch.arange(ratio)
            reference = torch.cat((history, tail.masked_fill(tail > position, -1)))
            assert torch.equal(actual[i], reference)
