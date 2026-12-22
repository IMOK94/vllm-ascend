# SPDX-License-Identifier: Apache-2.0
"""No NPU needed. Check geometry, overwritten inputs, tails and graph reuse."""

from contextlib import nullcontext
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

    def capture(key, width=512, rows=128):
        tiles = _geometry(cpu, key, window, width, rows)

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
        if rows < 128:
            bands.tail_graphs[key, rows] = (graph, tiles)
        else:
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


@pytest.mark.parametrize("first,width", [(0, 16), (0, 127), (0, 128), (0, 129), (128, 255), (256, 273), (384, 511)])
def test_short_window_geometry_preserves_reduction_width(first, width):
    tiles = _geometry(torch.device("cpu"), first, True, width)
    assert len(tiles) == min(128, width - first) // 16
    for tile, (selected, indices) in enumerate(tiles):
        positions = first + tile * 16 + torch.arange(16)[:, None]
        expected = positions + torch.arange(1 - width, 1)
        assert torch.equal(selected, expected.clamp_min(-1))
        assert torch.equal(indices, expected.clamp_min(0).flatten())


def test_short_window_graph_limit_keeps_cached_widths_and_full_windows(monkeypatch):
    bands = _Bands(torch.device("cpu"), True)
    wv = torch.zeros_like(bands.wv)
    sink = torch.zeros_like(bands.sink)

    # Keep the real capture keys and admission logic. Only the NPU execution
    # is replaced, copying a marker from the latest staged query on replay.
    class Graph:
        def pool(self):
            return 1

        def replay(self):
            bands.out.copy_(bands.q[:, :1, :1])

    monkeypatch.setattr(
        torch, "npu", SimpleNamespace(NPUGraph=Graph, graph=lambda *a, **kw: nullcontext()), raising=False
    )
    monkeypatch.setattr(bands, "_run", lambda first, tiles: None)

    def write(width, marker, first=0, *, fallback=False):
        rows = width - first
        out = torch.full((rows, *bands.out.shape[1:]), -1, dtype=bands.out.dtype)
        span = bands.write(torch.full((rows, 1, 1), marker), torch.zeros(width, 1), wv, sink, first, out)
        end = 0 if fallback else rows // 16 * 16
        assert span == (0, end)
        assert torch.all(out[:end] == marker)
        assert torch.all(out[end:] == -1)

    widths = (129, 127, 384, 16, 511, 255, 128, 273)
    for marker, width in enumerate(widths):
        write(width, marker)
    expected = {(i, width) for width in widths for i in range(0, width // 16 * 16, 128)}
    assert set(bands.graphs) == expected
    cached = bands.graphs.copy()
    write(256, 9, fallback=True)
    write(511, 10, first=384)
    write(127, 11)
    assert set(bands.graphs) == expected
    assert all(bands.graphs[key][0] is entry[0] for key, entry in cached.items())
    write(512, 12)
    assert set(bands.graphs) == expected | {0, 128, 256, 384}


def test_full_recall_replays_early_tiles_only_with_matching_reader(monkeypatch):
    bands = _Bands(torch.device("cpu"), False)
    out = torch.full((512, 4, 256), -1, dtype=bands.out.dtype)
    keys = []

    def capture(first):
        keys.append(first)
        return SimpleNamespace(replay=lambda: bands.out.fill_(first))

    monkeypatch.setattr(bands, "_capture", capture)
    args = torch.zeros(512, 1, 1), torch.zeros(512, 1), bands.wv, bands.sink, 0, out
    assert bands.write(*args) == (256, 512)
    assert keys == [256, 384]
    assert (out[:256] == -1).all()
    keys.clear()
    assert bands.write(*args, fused_history=True) == (0, 512)
    assert keys == [0, 128, 256, 384]
    assert all((out[i : i + 128] == i).all() for i in keys)


def test_cpu_uses_eager_path():
    out = torch.full((16, 1), -1)
    assert replay_tiles(torch.ones(16), None, None, None, 0, out, True, 0.0625) == (0, 0)
    assert torch.all(out == -1)


@pytest.mark.parametrize("window", [False, True])
def test_tail_graphs_keep_real_tiles_and_bound_cache(monkeypatch, window):
    from vllm_ascend.models.hy_v4_flash import stream_prefill

    monkeypatch.setattr(stream_prefill, "_MAX_TAIL_GRAPHS", 2)
    bands = _Bands(torch.device("cpu"), window)
    seen = []

    class Graph:
        def pool(self):
            return 1

        def replay(self):
            bands.out.copy_(bands.q[:, :1, :1])

    monkeypatch.setattr(
        torch, "npu", SimpleNamespace(NPUGraph=Graph, graph=lambda *a, **kw: nullcontext()), raising=False
    )
    monkeypatch.setattr(bands, "_run", lambda first, tiles: seen.append((first, len(tiles))))

    def write(first, n, marker):
        end = n // 16 * 16
        out = torch.full((n, *bands.out.shape[1:]), -1, dtype=bands.out.dtype)
        kv_rows = (min(511, first) if window else first) + n
        interval = bands.write(torch.full((n, 1, 1), marker), torch.zeros(kv_rows, 1), bands.wv, bands.sink, first, out)
        assert interval == (0, end)
        assert torch.all(out[:end] == marker)
        assert torch.all(out[end:] == -1)

    write(1920, 127, 1)
    write(512, 64, 2)
    first_band = 512 if window else 1920
    assert set(bands.tail_graphs) == {(first_band, 112), (512, 64)}
    for (band, rows), (_, tiles) in bands.tail_graphs.items():
        original = _geometry(torch.device("cpu"), band, window)
        assert len(tiles) == rows // 16
        for (sel, idx), (ref, ref_idx) in zip(tiles, original[: len(tiles)], strict=True):
            assert torch.equal(sel, ref) and torch.equal(idx, ref_idx)
    write(512, 31, 3)
    assert len(bands.tail_graphs) == 2
    assert len(bands.graphs[512][1]) == 8
    assert not bands.q[16:].count_nonzero()
    assert not bands.kv[(511 if window else 512) + 16 :].count_nonzero()
    write(512, 128, 4)
    write(1920, 127, 5)
    assert seen[::2] == [(first_band, 7), (512, 4), (512, 8)]
