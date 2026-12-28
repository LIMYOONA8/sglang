"""HiSparse CUDA storage mapping, with no storage driver or SSD."""

import sys

import pytest
import torch

from sglang.srt.mem_cache.hisparse.storage import HiSparseStorageAllocator
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(
    not torch.version.cuda or not torch.cuda.is_available(), reason="Requires CUDA"
)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_mapping_replay_rejects_stale_and_invalid_rows(dtype):
    from sglang.kernels.ops.kvcache.hisparse_storage import (
        publish_hisparse_rows,
        resolve_hisparse_rows,
    )

    device = torch.device("cuda")
    allocator = HiSparseStorageAllocator(
        6, request_capacity=2, row_bytes=[584, 8192], device=device
    )

    def bind(gen):
        return allocator.bind(allocator.reserve([2, 4]), 1, gen, row_limits=[10, 2])

    lease = bind(1)
    args = allocator.mapping.layer_args(0)
    table = args[0]
    address = table.data_ptr()
    indices = torch.tensor([1, -1], dtype=dtype, device=device)
    generations = torch.tensor([1, 0], device=device)
    real = torch.tensor([1], dtype=torch.int32, device=device)
    rows = torch.tensor([[0, 6, 7], [-1, -1, -1]], device=device)
    counts = torch.tensor([3, 99], dtype=torch.int32, device=device)
    blocks = torch.empty_like(rows)
    offsets = torch.empty_like(rows, dtype=torch.int32)
    success = torch.empty(2, dtype=torch.bool, device=device)
    starts = torch.zeros_like(generations)
    ends = torch.tensor([7, 0], device=device)
    completed = torch.ones_like(success)
    batch = (indices, generations, real)

    def publish():
        publish_hisparse_rows(*args, *batch, starts, ends, completed, success)

    def resolve(layer=0, write=False):
        resolve_hisparse_rows(
            *allocator.mapping.layer_args(layer),
            *batch,
            rows,
            counts,
            blocks,
            offsets,
            success,
            write=write,
        )

    resolve(write=True)
    assert blocks.tolist() == [[4, 4, 5], [-1, -1, -1]]
    assert offsets[0].tolist() == [0, 3504, 0]
    publish()
    assert success.tolist() == [True, True]
    resolve()
    assert success.tolist() == [False, True]
    assert blocks.eq(-1).all()
    starts[0], ends[0] = 7, 10
    publish()
    assert table[1, 0, 4].item() == 10
    resolve(write=True)
    assert not success[0].item()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        resolve()
    graph.replay()
    assert blocks[0].tolist() == [4, 4, 5]
    for bad in (-1, 10, 2**63 - 1):
        rows[0, 1] = bad
        graph.replay()
        assert success.tolist() == [False, True]
        assert blocks.eq(-1).all() and offsets.eq(0).all()
    rows[0, 1] = 1
    real.zero_()
    graph.replay()
    assert success.all() and blocks.eq(-1).all()
    real.fill_(1)
    for bad in (-1, 2):
        indices[0] = bad
        graph.replay()
        assert not success[0].item()
    indices[0] = 1

    event = torch.cuda.Event()
    event.record()
    allocator.retire(lease, [event])
    allocator.drain()
    bind(2)
    assert table.data_ptr() == address
    starts[0] = 0
    publish()
    assert not success[0].item() and table[1, 0, 4].item() == 0
    generations[0] = 2
    publish()
    generations[0] = 1
    graph.replay()
    assert not success[0].item() and blocks.eq(-1).all()
    generations[0] = 2
    graph.replay()
    assert blocks[0].tolist() == [4, 4, 5]

    counts[0] = 2
    resolve(layer=1, write=True)
    assert blocks[0].tolist() == [0, 2, -1]
    table[1, 1, 1] = 3
    resolve(layer=1, write=True)
    assert not success[0].item() and blocks.eq(-1).all()


def test_publication_cannot_skip_groups_or_publish_failed_writes():
    from sglang.kernels.ops.kvcache.hisparse_storage import publish_hisparse_rows

    device = torch.device("cuda")
    allocator = HiSparseStorageAllocator(
        4, request_capacity=2, row_bytes=[512], device=device
    )
    for slot in range(2):
        allocator.bind(allocator.reserve([2]), slot, 1, row_limits=[12])
    args = allocator.mapping.layer_args(0)
    indices = torch.tensor([1, 0], device=device)
    gens = torch.ones_like(indices)
    real = torch.tensor([2], dtype=torch.int32, device=device)
    starts = torch.tensor([8, 0], device=device)
    ends = torch.tensor([12, 7], device=device)
    done = torch.ones(2, dtype=torch.bool, device=device)
    status = torch.empty_like(done)

    def publish():
        publish_hisparse_rows(*args, indices, gens, real, starts, ends, done, status)

    publish()
    assert status.tolist() == [False, False]
    assert args[0][:, 0, 4:].tolist() == [[0, 2], [0, 2]]
    starts.zero_()
    ends.fill_(8)
    done[0] = False
    publish()
    assert status.tolist() == [False, True]
    assert args[0][:, 0, 4:].tolist() == [[8, 2], [0, 3]]
    done.fill_(True)
    publish()
    assert status.tolist() == [False, False]
    assert args[0][:, 0, 4:].tolist() == [[8, 2], [0, 3]]


def test_mapping_rejects_overlapping_workspace_before_publication():
    from sglang.kernels.ops.kvcache.hisparse_storage import (
        publish_hisparse_rows,
        resolve_hisparse_rows,
    )

    device = torch.device("cuda")
    allocator = HiSparseStorageAllocator(
        2, request_capacity=2, row_bytes=[512], device=device
    )
    for i in range(2):
        allocator.bind(allocator.reserve([1]), i, 1, row_limits=[8])
    mapping = allocator.mapping.layer_args(0)
    table = mapping[0]
    ids = torch.arange(2, device=device)
    gens = torch.ones_like(ids)
    real = torch.tensor([2], device=device, dtype=torch.int32)
    starts, ends = torch.zeros_like(ids), torch.full_like(ids, 8)
    masks = torch.tensor([True, False, False, False], device=device)
    before = table.clone()
    for src, dst in ((0, 0), (0, 1), (1, 0)):
        with pytest.raises(Exception, match="buffers overlap"):
            publish_hisparse_rows(
                *mapping,
                ids,
                gens,
                real,
                starts,
                ends,
                masks[src : src + 2],
                masks[dst : dst + 2],
            )
    rows = torch.zeros(5, device=device, dtype=torch.int64)
    counts = torch.full_like(ids, 2, dtype=torch.int32)
    offsets = torch.zeros((2, 2), device=device, dtype=torch.int32)
    with pytest.raises(Exception, match="buffers overlap"):
        resolve_hisparse_rows(
            *mapping,
            ids,
            gens,
            real,
            rows[:4].view(2, 2),
            counts,
            rows[1:].view(2, 2),
            offsets,
            masks[:2],
            write=True,
        )
    assert torch.equal(table, before) and not rows.any()
    assert masks.tolist() == [True, False, False, False]
    # Adjacent slices are legal, as are empty views with identical pointers.
    publish_hisparse_rows(
        *mapping, ids[:0], gens[:0], real, starts[:0], ends[:0], masks[:0], masks[:0]
    )
    publish_hisparse_rows(*mapping, ids, gens, real, starts, ends, masks[:2], masks[2:])
    assert masks.tolist() == [True, False, True, False]
    assert table[:, 0, 4:].tolist() == [[8, 2], [0, 3]]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
