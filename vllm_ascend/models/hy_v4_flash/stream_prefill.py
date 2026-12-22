# SPDX-License-Identifier: Apache-2.0
"""Fixed, isolated 128-row spans of the existing 16-row HY4 attention loop."""

from __future__ import annotations

from threading import local

import torch

from vllm_ascend.ops.triton.hy_v4_flash.attention_ops import mla_attention_probs
from vllm_ascend.ops.triton.hy_v4_flash.mla_utils import head_bmm

_SPAN = 128
_TILE = 16
_WINDOW = 512
_HISTORY = 2048
_MAX_SHORT_WIDTHS = 8
_MAX_TAIL_GRAPHS = 8
_state = local()


def _geometry(device, first, window, width=_WINDOW, rows=_SPAN):
    """The first SWA row uses at most 511 preceding rows of the staging tensor."""
    if window and width < _WINDOW:
        rows = min(rows, (width - first) // _TILE * _TILE)
    q = torch.arange(first, first + rows, device=device)
    tiles = []
    for i in range(0, rows, _TILE):
        logical = q[i : i + _TILE]
        if window:
            selected = (logical[:, None] + torch.arange(1 - width, 1, device=device)).clamp_min(-1)
            indices = (selected - max(0, first + 1 - _WINDOW)).clamp_min(0)
        else:
            cols = torch.arange(first + i + _TILE, device=device)
            selected = cols.expand(_TILE, -1).masked_fill(cols > logical[:, None], -1)
            indices = selected.clamp_min(0)
        tiles.append((selected, indices.flatten()))
    return tiles


class _Bands:
    """One stream owns the staging area and all private graph temporaries.

    Only graph-independent inputs, indices and output buffers survive a replay.
    No buffer is returned to the caller. All output copies precede the next
    replay on the same stream. Graphs never exchange intermediate tensors.
    """

    def __init__(self, device, window):
        self.window = window
        heads = 8 if window else 4
        self.q = torch.zeros((_SPAN, heads, 576), dtype=torch.float32, device=device)
        self.kv = torch.zeros((_WINDOW + _SPAN - 1 if window else _HISTORY, 576), dtype=torch.float32, device=device)
        self.sink = torch.zeros(heads, dtype=torch.float32, device=device)
        self.wv = torch.zeros((heads, 512, 256), dtype=torch.bfloat16, device=device)
        self.out = torch.empty((_SPAN, heads, 256), dtype=torch.bfloat16, device=device)
        self.graphs = {}
        self.tail_graphs = {}
        self.short_widths: set[int] = set()
        self.pool = None

    def _run(self, first, tiles):
        for j, (selected, indices) in enumerate(tiles):
            i = j * _TILE
            kv = self.kv.index_select(0, indices).view(_TILE, -1, 576)
            probs = mla_attention_probs(
                self.q[i : i + _TILE],
                kv,
                selected,
                self.sink,
                0.0625,
                all_valid=self.window and first + i >= _WINDOW - 1,
            )
            context = torch.bmm(probs, kv[..., :512]).to(torch.bfloat16)
            self.out[i : i + _TILE].copy_(head_bmm(context, self.wv))

    def _capture(self, first, width=_WINDOW, rows=_SPAN):
        tiles = _geometry(self.q.device, first, self.window, width, rows)
        self._run(first, tiles)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, pool=self.pool):
            self._run(first, tiles)
        if self.pool is None:
            self.pool = graph.pool()
        if rows < _SPAN:
            self.tail_graphs[first, rows] = (graph, tiles)
        else:
            self.graphs[first if width == _WINDOW else (first, width)] = (graph, tiles)
        return graph

    def write(self, q, kv, wv, sink, first, out, *, fused_history=False):
        # Only complete tiles are used. Padded rows never participate in a
        # visible row's reduction. Partial 16-row tiles stay in eager mode.
        start = 0 if self.window or fused_history else max(0, 256 - first)
        end = q.size(0) // _TILE * _TILE
        if end <= start:
            return 0, 0
        # Short SWA reductions must use the exact sequence length. Bound
        # graph growth for workloads with many distinct short prompts.
        width = min(_WINDOW, first + q.size(0)) if self.window else _WINDOW
        if width < _WINDOW and width not in self.short_widths:
            if len(self.short_widths) >= _MAX_SHORT_WIDTHS:
                return 0, 0
            self.short_widths.add(width)
        self.sink.copy_(sink.view(-1))
        self.wv.copy_(wv)
        if not self.window:
            self.kv[: kv.size(0)].copy_(kv)
        for lo in range(start, end, _SPAN):
            hi = min(end, lo + _SPAN)
            pos = first + lo
            band = min(pos, _WINDOW) if self.window else pos
            self.q[: hi - lo].copy_(q[lo:hi])
            if self.window:
                size = min(_WINDOW - 1, pos) + (hi - lo)
                k0 = max(0, pos + 1 - _WINDOW) - max(0, first + 1 - _WINDOW)
                self.kv[:size].copy_(kv[k0 : k0 + size])
            rows = hi - lo
            if width < _WINDOW:
                # Short SWA geometry already stops at the last complete tile.
                key = (band, width)
                graph = self.graphs[key][0] if key in self.graphs else self._capture(band, width)
            elif rows < _SPAN and ((band, rows) in self.tail_graphs or len(self.tail_graphs) < _MAX_TAIL_GRAPHS):
                # Drop only entire unused 16-row calls. No visible reduction
                # changes shape, and the eager path still owns partial tiles.
                cached = self.tail_graphs.get((band, rows))
                graph = cached[0] if cached is not None else self._capture(band, rows=rows)
            else:
                if rows < _SPAN:
                    # Keep the original padded graph once the tail cache fills.
                    self.q[rows:].zero_()
                    pad = size if self.window else first + hi
                    self.kv[pad : pad + _SPAN - rows].zero_()
                graph = self.graphs[band][0] if band in self.graphs else self._capture(band)
            graph.replay()
            out[lo:hi].copy_(self.out[: hi - lo].view_as(out[lo:hi]))
        return start, end


def replay_tiles(q, kv, wv, sink, first, out, window, scale, *, fused_history=False):
    """Return the interval written by replay, or the empty interval on fallback."""
    heads = 8 if window else 4
    if (
        q.device.type != "npu"
        or torch.is_grad_enabled()
        or torch.npu.is_current_stream_capturing()
        or first < 0
        or first % _SPAN
        or torch.is_autocast_enabled("npu")
        or scale != 0.0625
        or q.dtype != torch.float32
        or q.shape[1:] != (heads, 576)
        or kv is None
        or kv.ndim != 2
        or kv.size(1) != 576
        or kv.dtype != torch.float32
        or kv.size(0) != q.size(0) + (min(first, 511) if window else first)
        or (not window and first + q.size(0) > _HISTORY)
        or wv.shape != (heads, 512, 256)
        or wv.dtype != torch.bfloat16
        or sink.numel() != heads
        or sink.dtype != torch.float32
        or out.dtype != torch.bfloat16
        or out.numel() != q.size(0) * heads * 256
        or any(x.device != q.device for x in (kv, wv, sink, out))
    ):
        return 0, 0
    stream = torch.npu.current_stream(q.device)
    if not hasattr(_state, "bands"):
        _state.bands = {}
        _state.owner = (q.device, stream.npu_stream)
    if _state.owner != (q.device, stream.npu_stream):
        return 0, 0
    if window not in _state.bands:
        _state.bands[window] = _Bands(q.device, window)
    return _state.bands[window].write(q, kv, wv, sink, first, out, fused_history=fused_history)
