"""A staged HiSparse refill must publish the same slots and bytes as the host path."""

import sys
from unittest.mock import patch

import pytest
import torch

from sglang.kernels.ops.kvcache.copy_pages import scatter_rows
from sglang.kernels.ops.kvcache.hisparse import (
    load_blocks_to_device_buffer_mha,
    load_cache_to_device_buffer_dsv4_mla,
    load_cache_to_device_buffer_mla,
)
from sglang.srt.mem_cache.hisparse.backend import HiSparseRefill
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")


def _word_offsets(paged):
    # The paged pool stores 64 values, then 64 scales, then alignment padding.
    slots = torch.arange(128)[:, None]
    if not paged:
        return slots * 4 + torch.arange(4), (128, 32)
    page_bytes = ((576 + 8) * 64 + 575) // 576 * 576
    start = (slots // 64) * (page_bytes // 8)
    values = start + (slots % 64) * 72 + torch.arange(72)
    scales = start + 64 * 72 + slots % 64
    return torch.cat((values, scales), dim=1), (2, page_bytes)


class _TensorStore:
    """GPU history indexed by layer, request and logical row, with per-row faults."""

    def __init__(self, *, segments, offsets):
        self.segments = segments
        self.offsets = offsets
        device = offsets.device
        self.generations = torch.tensor([1, 2], device=device)
        self.readable = torch.ones((2, 2, 8), dtype=torch.bool, device=device)
        self.batch = torch.arange(3, device=device)
        self.columns = torch.arange(4, device=device)
        self.staged = [s.new_empty((3, 4, *s.shape[3:])) for s in segments]

    def stage(
        self,
        *,
        pool_layer,
        req_pool_indices,
        generations,
        num_real_reqs,
        miss_rows,
        miss_count,
        success,
    ):
        real = self.batch < num_real_reqs
        req = torch.where(real, req_pool_indices, 0)
        active = real[:, None] & (self.columns < miss_count[:, None])
        rows = torch.where(active, miss_rows, 0)
        valid = self.readable[pool_layer, req[:, None], rows]
        current = generations == self.generations[req]
        success.copy_(~real | (current & (valid | ~active).all(dim=1)))
        for src, staged in zip(self.segments, self.staged, strict=True):
            staged.copy_(src[pool_layer, req[:, None], rows])

    def scatter(self, *, pool_layer, device_buffers, miss_dst, miss_count):
        # Slot zero is reserved. Keep every launch fixed-size during graph replay.
        active = self.columns < miss_count[:, None]
        slots = torch.where(active, miss_dst, 0)
        words = torch.where(active[:, :, None], self.offsets[slots], 0).flatten()
        for dst, staged in zip(device_buffers, self.staged, strict=True):
            scatter_rows(dst.view(-1, 8), words, staged.view(-1, 8))


class _Case:
    def __init__(self, layout, device="cuda"):
        self.layout = layout
        offsets, shape = _word_offsets(layout == "paged")
        self.host_locs = torch.tensor(
            [[12, 9, 3, 7, 64, 63, 4, 5], [1, 2, 6, 8, 127, 10, 11, 0]]
        )
        generator = torch.Generator().manual_seed(31)
        self.host = []
        self.buffers = []
        segments = []
        for _ in range(2 if layout == "split" else 1):
            host = torch.randint(
                0, 256, (2, *shape), generator=generator, dtype=torch.uint8
            )
            segments.append(host.view(2, -1, 8)[:, offsets[self.host_locs]].to(device))
            self.host.append(host.pin_memory() if device == "cuda" else host)
            self.buffers.append(torch.full_like(host, 0xA5, device=device))
        self.store = _TensorStore(segments=segments, offsets=offsets.to(device))
        self.ids = torch.tensor([1, 0, -1], device=device)
        self.real = torch.tensor([2], dtype=torch.int32, device=device)
        self.lengths = torch.tensor([8, 8, 0], dtype=torch.int32, device=device)
        self.locs = torch.tensor(
            [[9, 7, 8, 6, 5], [4, 3, 63, 64, 65]], dtype=torch.int32, device=device
        ).repeat(2, 1, 1)
        self.tokens = torch.tensor(
            [0, 1, 2, 3, -1], dtype=torch.int32, device=device
        ).repeat(2, 2, 1)
        self.lru = torch.arange(4, dtype=torch.int16, device=device).repeat(2, 2, 1)
        selection = [0, 2] if layout == "split" else [0, 1, 4, 5]
        self.top_k = torch.tensor(selection, dtype=torch.int32, device=device).repeat(
            3, 1
        )
        self.refill = HiSparseRefill(
            backend=self.store,
            output=self.tokens.new_empty((3, 4)),
            device_buffer_tokens=self.tokens,
            device_buffer_locs=self.locs,
            lru_slots=self.lru,
            num_real_reqs=self.real,
            block_size=256,
        )
        for slot in (0, 1, 1):
            self.refill.start_request(slot)

    def run(self, layer):
        return self.refill.swap_in(
            pool_layer=layer,
            device_buffers=tuple(buf[layer] for buf in self.buffers),
            req_pool_indices=self.ids,
            seq_lens=self.lengths,
            top_k=self.top_k,
            sparse_block_size=2 if self.layout == "split" else 1,
        )

    def host_reference(self, layer):
        tokens = self.tokens[layer].clone()
        lru = self.lru[layer].clone()
        buffers = [buf[layer].clone() for buf in self.buffers]
        output = self.tokens.new_empty((3, 4))
        common = dict(
            device_buffer_tokens=tokens,
            device_buffer_locs=self.locs[layer],
            host_cache_locs=self.host_locs.to(self.ids.device),
            top_k_device_locs=output,
            req_pool_indices=self.ids,
            seq_lens=self.lengths,
            num_real_reqs=self.real,
            lru_slots=lru,
            hot_buffer_size=4,
        )
        if self.layout == "split":
            load_blocks_to_device_buffer_mha(
                top_k_blocks=self.top_k,
                host_cache_k=self.host[0][layer],
                host_cache_v=self.host[1][layer],
                device_buffer_k=buffers[0],
                device_buffer_v=buffers[1],
                item_size_bytes=32,
                sparse_block_size=2,
                **common,
            )
        else:
            paged = self.layout == "paged"
            load = (
                load_cache_to_device_buffer_dsv4_mla
                if paged
                else load_cache_to_device_buffer_mla
            )
            load(
                top_k_tokens=self.top_k,
                host_cache=self.host[0][layer],
                device_buffer=buffers[0],
                item_size_bytes=584 if paged else 32,
                num_top_k=4,
                page_size=64 if paged else 1,
                **common,
            )
        return output, tokens, lru, buffers

    def check_against_host(self, layer, run):
        output, tokens, lru, buffers = self.host_reference(layer)
        assert torch.equal(run(), output)
        assert torch.equal(self.tokens[layer], tokens)
        assert torch.equal(self.lru[layer], lru)
        for actual, expected in zip(self.buffers, buffers, strict=True):
            assert torch.equal(actual[layer], expected)

    def capture(self):
        self.real.zero_()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self.run(0)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output = self.run(0)

        def replay():
            graph.replay()
            return output

        return replay


@pytest.mark.parametrize("layout", ["linear", "split", "paged"])
def test_refill_matches_host_across_layers(layout):
    case = _Case(layout)
    for layer in (1, 0):
        case.check_against_host(layer, lambda layer=layer: case.run(layer))


@pytest.mark.parametrize("fault", ["read", "generation"])
def test_failed_refill_preserves_both_requests_and_previous_layer(fault):
    case = _Case("split")
    case.run(0)
    live = [case.tokens, case.lru, *case.buffers]
    before = [t.clone() for t in live]
    if fault == "read":
        case.store.readable[1, 0, 5] = False
    else:
        case.refill.start_request(0)

    # Capture the final predicate instead of poisoning the CUDA context.
    # Start true so a missing failure signal also fails this test.
    status = case.real.new_ones((), dtype=torch.bool)
    with patch.object(torch, "_assert_async", lambda ok, msg: status.copy_(ok)):
        case.run(1)
    assert not status.item()
    for actual, expected in zip(live, before, strict=True):
        assert torch.equal(actual, expected)


def test_graph_replay_uses_current_requests_and_miss_counts():
    case = _Case("paged")
    replay = case.capture()
    case.real.fill_(2)
    case.check_against_host(0, replay)
    before = case.buffers[0].clone()
    case.store.readable.fill_(False)
    case.ids[:2].copy_(case.ids[:2].flip(0))
    case.real.fill_(1)
    assert replay().tolist() == [[9, 7, 8, 6], [-1] * 4, [-1] * 4]
    assert torch.equal(case.buffers[0], before)
    case.store.readable.fill_(True)
    case.top_k[0, 2] = 6
    case.check_against_host(0, replay)
    case.real.zero_()
    assert replay().eq(-1).all()


def test_graph_replay_checks_read_status_before_scatter():
    case = _Case("split")
    status = case.real.new_ones((), dtype=torch.bool)
    with patch.object(torch, "_assert_async", lambda ok, msg: status.copy_(ok)):
        replay = case.capture()

    live = [case.tokens, case.lru, *case.buffers]
    before = [t.clone() for t in live]
    case.real.fill_(2)
    case.store.readable[0, 1, 4] = False
    replay()
    assert not status.item()
    for actual, expected in zip(live, before, strict=True):
        assert torch.equal(actual, expected)

    case.real.zero_()
    replay()
    assert status.item()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
