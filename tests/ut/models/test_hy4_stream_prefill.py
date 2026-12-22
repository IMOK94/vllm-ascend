# SPDX-License-Identifier: Apache-2.0
"""No NPU needed. Check geometry, overwritten inputs, tails and graph reuse."""

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.models.hy_v4_flash.stream_prefill import _Bands, _geometry, replay_tiles


@pytest.mark.parametrize("window", [False, True])
@pytest.mark.parametrize(
    "first,rows", [(0, 512), (384, 192), (512, 192), (896, 129), (1920, 127), (1920, 128), (0, 2047)]
)
def test_band_indices_and_output_ownership(monkeypatch, window, first, rows):
    cpu = torch.device("cpu")
    bands = _Bands(cpu, window)
    base = max(0, first - 511) if window else 0
    start = 0 if window else max(0, 256 - first)
    end = rows // 16 * 16
    q = torch.zeros((rows, 1, 1))
    out = torch.full((rows, *bands.out.shape[1:]), -1, dtype=bands.out.dtype)
    ids = torch.arange(base, first + rows, dtype=torch.float32)[:, None]
    activations = []

    def capture(key):
        tiles = _geometry(cpu, key, window)

        def replay():
            lo = activations[-1] if activations else start
            hi = min(lo + 128, end)
            assert torch.equal(bands.q[: hi - lo, 0, 0], q[lo:hi, 0, 0])
            for tile, (selected, indices) in enumerate(tiles):
                left = lo + 16 * tile
                if left >= hi:
                    break
                positions = first + left + torch.arange(16)[:, None]
                if window:
                    expected = positions + torch.arange(-511, 1)
                else:
                    cols = torch.arange(first + left + 16).expand(16, -1)
                    expected = cols.masked_fill(cols > positions, -1)
                assert torch.equal(expected < 0, selected < 0)
                kv = bands.kv[:, 0].index_select(0, indices).view_as(selected)
                assert torch.equal(kv, expected.clamp_min(0) + bias)
            bands.out.fill_(bias)
            activations.append(hi)

        graph = SimpleNamespace(replay=replay)
        bands.graphs[key] = (graph, tiles)
        return graph

    monkeypatch.setattr(bands, "_capture", capture)
    for bias in [2, 5]:
        activations.clear()
        q[:, 0, 0] = torch.arange(rows) + bias
        span = bands.write(
            q, ids + bias, torch.full_like(bands.wv, bias), torch.full_like(bands.sink, bias), first, out
        )
        assert span == (start, end)
        assert torch.all(bands.wv == bias) and torch.all(bands.sink == bias)
        assert torch.all(out[start:end] == bias)
        assert torch.all(out[:start] == -1) and torch.all(out[end:] == -1)
        assert activations[-1] == end


def test_cpu_uses_eager_path():
    out = torch.full((16, 1), -1)
    assert replay_tiles(torch.ones(16), None, None, None, 0, out, True, 0.0625) == (0, 0)
    assert torch.all(out == -1)
