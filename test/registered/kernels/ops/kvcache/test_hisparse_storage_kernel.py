"""HiSparse CUDA storage mapping, with no storage driver or SSD."""

import sys

import pytest
import torch

from sglang.srt.mem_cache.hisparse.storage import HiSparseStorageAllocator
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")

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


def test_transfer_checks_all_segments_before_launch():
    from sglang.kernels.ops.kvcache.hisparse_storage import (
        pack_hisparse_rows,
        unpack_hisparse_rows,
    )

    device = torch.device("cuda")
    slab = torch.full((2, 4096), 77, dtype=torch.uint8, device=device)
    pages = slab[:1]
    kv = slab[1:, :512].view(1, 2, 256)
    slots = torch.zeros((1, 1), dtype=torch.int32, device=device)
    ids = slots.long()
    offsets = slots.clone()
    counts = torch.ones(1, device=device, dtype=torch.int32)
    real = counts.clone()
    success = torch.ones(1, device=device, dtype=torch.bool)
    args = (ids, offsets, counts, real, success)
    embedded = pages.view(torch.int32)[:, :1]
    embedded.fill_(1)
    before = slab.clone()
    with pytest.raises(Exception, match="buffers overlap"):
        pack_hisparse_rows((kv,), pages, embedded, *args, row_bytes=256)
    for op in (pack_hisparse_rows, unpack_hisparse_rows):
        with pytest.raises(ValueError, match="buffers overlap"):
            op((pages[:, -256:].view(1, 1, 256),), pages, slots, *args, row_bytes=256)
    with pytest.raises(Exception, match="buffers overlap"):
        unpack_hisparse_rows(
            (kv,),
            pages,
            slots,
            *args[:-1],
            slots.view(torch.bool).flatten()[:1],
            row_bytes=256,
        )
    # The third segment belongs to a later launch. It must veto the first.
    third = ids.view(torch.uint8).view(1, 2, 4)
    with pytest.raises(ValueError, match="buffers overlap"):
        unpack_hisparse_rows(
            (kv[:, :, :128], kv[:, :, 128:], third), pages, slots, *args, row_bytes=260
        )
    for op in (pack_hisparse_rows, unpack_hisparse_rows):
        for width in (128, 512):
            with pytest.raises(ValueError, match="mapped row width"):
                op((kv,), pages, slots, *args, row_bytes=width)
    assert torch.equal(slab, before) and success.all() and not slots.any()
    # Individually valid segments may still write the same bytes, even
    # across separate launches. Detect this before changing any output.
    for starts in ((0, 2), (0, 4, 2)):
        segments = tuple(kv[:, :, i : i + 4] for i in starts)
        with pytest.raises(ValueError, match="overlap"):
            unpack_hisparse_rows(
                segments, pages, slots, *args, row_bytes=4 * len(starts)
            )
        assert torch.equal(slab, before) and success.all()
    # Disjoint columns share a backing allocation and overlapping bounding boxes.
    unpack_hisparse_rows(
        (kv[:, :, :4], kv[:, :, 4:8]), pages, slots, *args, row_bytes=8
    )
    assert torch.equal(kv[0, 0, :8], pages[0, :8])
    slab.copy_(before)
    # A descriptor can occupy the gap between two padded rows.
    padded = slab[1:].view(1, 2, 2048)[:, :, :256]
    gap = slab[1:, 256:260].view(torch.int32)
    gap.fill_(1)
    pages.fill_(33)
    unpack_hisparse_rows((padded,), pages, gap, *args, row_bytes=256)
    assert success.all() and gap.item() == 1
    assert padded[0, 0].eq(77).all() and padded[0, 1].eq(33).all()


def _segments(slab, widths):
    pos = 0
    segments = []
    for size in widths:
        end = pos + 64 * size
        segments.append(slab[:, pos:end].view(2, 64, size))
        pos = end
    return tuple(segments)


@pytest.mark.parametrize(
    "widths",
    [(1152,), (656,), (384, 128), (576, 8), (33, 17, 19, 21), (4097,), (6144, 2048)],
)
def test_storage_row_round_trip(widths):
    from sglang.kernels.ops.kvcache.hisparse_storage import (
        pack_hisparse_rows,
        unpack_hisparse_rows,
    )

    device = torch.device("cuda")
    width = sum(widths)
    span = (width + 4095) // 4096
    group = max(1, 4096 // width)
    buf = torch.randint(
        256,
        (2, 37440 if widths == (576, 8) else 64 * width + 13),
        dtype=torch.uint8,
        device=device,
    )

    segments = _segments(buf, widths)
    pages = torch.full((2 * span + 1, 4096), 123, dtype=torch.uint8, device=device)
    src = [63, 64, 9] if group > 1 else [63, 64]
    ids = [1, 1, 1 + span] if group > 1 else [1, 1 + span]
    positions = [0, (group - 1) * width, 0] if group > 1 else [0, 0]
    expected = torch.zeros_like(pages)
    expected[0].fill_(123)
    for slot, page, offset in zip(src, ids, positions):
        row = torch.cat([s[slot // 64, slot % 64] for s in segments])
        expected.view(-1)[page * 4096 + offset : page * 4096 + offset + width].copy_(
            row
        )

    def descriptors(values, dtype):
        return torch.tensor(
            [values + [-1], [-1] * (len(values) + 1)], device=device, dtype=dtype
        )

    slots = descriptors(src, torch.int32)
    success = torch.ones(2, dtype=torch.bool, device=device)
    args = (
        pages,
        slots,
        descriptors(ids, torch.int64),
        descriptors(positions, torch.int32),
        torch.tensor([len(src), 999], dtype=torch.int32, device=device),
        torch.tensor([1], dtype=torch.int32, device=device),
        success,
    )
    pack_hisparse_rows(segments, *args, row_bytes=width)
    assert success.all() and torch.equal(pages, expected)

    dst = torch.full_like(buf, 77)
    reference = dst.clone()
    for i, slot in enumerate(src):
        slots[0, i] = i
        for out, inp in zip(_segments(reference, widths), segments):
            out[0, i].copy_(inp[slot // 64, slot % 64])
    unpack_hisparse_rows(_segments(dst, widths), *args, row_bytes=width)
    assert success.all() and torch.equal(dst, reference)
    assert torch.equal(pages, expected)

    # A truncated final group must suppress even the first, in-range row.
    truncated = pages[:-1]
    dst.fill_(77)
    unpack_hisparse_rows(_segments(dst, widths), truncated, *args[1:], row_bytes=width)
    assert success.tolist() == [False, True] and dst.eq(77).all()
    success.fill_(True)
    pack_hisparse_rows(_segments(dst, widths), truncated, *args[1:], row_bytes=width)
    assert success.tolist() == [False, True] and torch.equal(pages, expected)


def test_storage_patch_shared_reads_and_request_failure():
    from sglang.kernels.ops.kvcache.hisparse_storage import (
        pack_hisparse_rows,
        unpack_hisparse_rows,
    )

    device = torch.device("cuda")
    kv = torch.full((4, 1, 512), 42, dtype=torch.uint8, device=device)
    pages = torch.full((2, 4096), 99, dtype=torch.uint8, device=device)
    slots = torch.tensor([[0, 1], [2, 3]], device=device)
    ids = torch.tensor([[0, 0], [1, 2]], device=device)
    offsets = torch.tensor([[0, 512], [0, 512]], dtype=torch.int32, device=device)
    counts = torch.tensor([2, 2], dtype=torch.int32, device=device)
    real = torch.tensor([2], dtype=torch.int32, device=device)
    success = torch.ones(2, dtype=torch.bool, device=device)
    args = ((kv,), pages, slots, ids, offsets, counts, real, success)
    pack_hisparse_rows(*args, row_bytes=512, initialize=False)
    assert success.tolist() == [True, False]
    assert pages[0, :1024].eq(42).all() and pages.view(-1)[1024:].eq(99).all()
    kv.zero_()
    offsets.zero_()
    ids[1, 1] = 1
    unpack_hisparse_rows(*args, row_bytes=512)
    assert kv[:2].eq(42).all() and not kv[2:].any()
    for tensor, bad in ((slots, 4), (offsets, 1), (offsets, 4096), (ids, -1)):
        tensor[0, 1] = bad
        kv.zero_()
        success[0] = True
        unpack_hisparse_rows(*args, row_bytes=512)
        assert not success.any() and not kv.any()
        tensor[0, 1] = 0


class _MockPageStore:
    """Tiny GPU store with one staging slot per block and per-page faults."""

    def __init__(self, capacity, span, device):
        self.span = span
        self.ids = torch.arange(capacity, device=device)
        self.data = torch.full((capacity, 4096), 123, dtype=torch.uint8, device=device)
        self.failed = torch.zeros(capacity, dtype=torch.bool, device=device)
        # Local exposes one completion report for the entire batch.
        self.batch_report = torch.zeros(1, dtype=torch.bool, device=device)
        self.issued = torch.empty_like(self.failed)
        # Guard page zero so confusing SSD blocks with staging IDs is observable.
        self.pages = self.data.new_full((capacity + 1, 4096), 77)

    def submit(self, blocks, success, *, write):
        # A dense mask is sufficient for this small test store. Include every
        # page of a large row, but issue shared pages only once.
        first = blocks.unsqueeze(-1)
        requested = (
            (first >= 0) & (first <= self.ids) & (self.ids < first + self.span)
        ).any(dim=1)
        self.issued.copy_((requested & success[:, None]).any(dim=0))
        completed = self.issued & ~self.failed
        failed = (requested & self.failed).any(dim=1)
        batch_failed = (self.issued & self.failed).any()
        success.logical_and_(~torch.where(self.batch_report, batch_failed, failed))
        src, dst = (self.pages[1:], self.data) if write else (self.data, self.pages[1:])
        torch.where(completed[:, None], src, dst, out=dst)


def _capture(step):
    # Warm up JIT and the mock with an all-padding batch before capture.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        step()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        step()
    return graph


@pytest.mark.parametrize("widths", [(656,), (384, 128), (576, 8), (4097,)])
def test_storage_mock_replay_and_page_failures(widths):
    from sglang.kernels.ops.kvcache.hisparse_storage import (
        pack_hisparse_rows,
        publish_hisparse_rows,
        resolve_hisparse_rows,
        unpack_hisparse_rows,
    )

    device = torch.device("cuda")
    width = sum(widths)
    group = max(1, 4096 // width)
    span = (width + 4095) // 4096
    n = group + 1  # One full group followed by the final row.
    per_request = 2 * span
    capacity = 2 * per_request
    allocator = HiSparseStorageAllocator(
        capacity, request_capacity=2, row_bytes=[width], device=device
    )

    def bind(generation):
        return [
            allocator.bind(
                allocator.reserve([per_request]), i, generation, row_limits=[n]
            )
            for i in range(2)
        ]

    leases = bind(1)
    mapping = allocator.mapping.layer_args(0)
    table = mapping[0]
    store = _MockPageStore(capacity, span, device)
    src = torch.randint(
        256,
        (2, 37440 if widths == (576, 8) else 64 * width + 13),
        dtype=torch.uint8,
        device=device,
    )
    dst = torch.full_like(src, 55)
    source = _segments(src, widths)
    target = _segments(dst, widths)
    indices = torch.arange(2, device=device)
    gens = torch.ones_like(indices)
    real = torch.zeros(1, dtype=torch.int32, device=device)
    batch = (indices, gens, real)
    rows = torch.arange(n, device=device).repeat(2, 1)
    counts = torch.full_like(indices, n, dtype=torch.int32)
    blocks = torch.empty_like(rows)
    offsets = torch.empty_like(rows, dtype=torch.int32)
    ok = torch.empty(2, dtype=torch.bool, device=device)
    published = torch.empty_like(ok)
    starts = torch.zeros_like(indices)
    columns = torch.arange(n, device=device)
    slots = (rows + indices[:, None] * 64).int()

    def addresses():
        return tuple(
            t.data_ptr()
            for t in (
                allocator.mapping.layer_args(0)[0],
                store.data,
                store.pages,
                src,
                dst,
            )
        )

    original_addresses = addresses()

    def step(write):
        resolve_hisparse_rows(
            *mapping, *batch, rows, counts, blocks, offsets, ok, write=write
        )
        args = (store.pages, slots, blocks + 1, offsets, counts, real, ok)
        if write:
            # Only a contiguous prefix of the planned interval can be written.
            active = columns < counts[:, None]
            ok.logical_and_((~active | (rows == starts[:, None] + columns)).all(dim=1))
            ends = starts + counts
            ok.logical_and_((ends <= n) & ((ends == n) | (ends % group == 0)))
            pack_hisparse_rows(source, *args, row_bytes=mapping[2])
            store.submit(blocks, ok, write=True)
            publish_hisparse_rows(*mapping, *batch, starts, ends, ok, published)
        else:
            store.submit(blocks, ok, write=False)
            unpack_hisparse_rows(target, *args, row_bytes=mapping[2])

    writer = _capture(lambda: step(True))
    reader = _capture(lambda: step(False))
    writer.replay()
    assert not store.issued.any() and store.pages.eq(77).all()
    reader.replay()
    assert not store.issued.any() and store.data.eq(123).all() and dst.eq(55).all()
    assert table[:, 0, 4].eq(0).all()

    def check_read(expected, pages, selected=None):
        # Poison staging to rule out a successful read from residual write data.
        store.pages.fill_(77)
        dst.fill_(55)
        reader.replay()
        assert ok.tolist() == expected
        assert store.issued.sum().item() == pages
        reference = torch.full_like(dst, 55)
        for i, valid in enumerate(expected):
            if not valid:
                continue
            order = range(n) if selected is None else selected[i]
            for out, inp in zip(_segments(reference, widths), source):
                for j, row in enumerate(order):
                    out[i, j].copy_(inp[i, row])
        assert torch.equal(dst, reference)
        assert store.pages[0].eq(77).all()

    real.fill_(2)
    counts.zero_()
    writer.replay()
    assert not published.any() and not store.issued.any()
    assert table[:, 0, 4:].tolist() == [[0, 2], [0, 2]]
    counts.fill_(n)

    # Fail only the last page. Successful pages may persist, but an incomplete
    # request must never become readable. The other request still commits.
    store.failed[per_request - 1] = True
    writer.replay()
    assert store.issued.all() and published.tolist() == [False, True]
    assert table[:, 0, 4:].tolist() == [[0, 3], [n, 2]]
    assert store.data[per_request - 1].eq(123).all()
    assert torch.equal(store.data[: per_request - 1], store.pages[1:per_request])
    check_read([False, True], per_request)

    # Reuse the same slots and blocks. Replay stale descriptors against the
    # new leases before updating the generation inputs in place.
    done = torch.cuda.Event()
    done.record()
    for lease in leases:
        allocator.retire(lease, [done])
    allocator.drain()
    leases = bind(2)
    store.failed.zero_()
    src.bitwise_xor_(255)
    old = store.data.clone()
    writer.replay()
    assert not published.any() and not store.issued.any()
    assert torch.equal(old, store.data) and table[:, 0, 4].eq(0).all()
    check_read([False, False], 0)
    gens.fill_(2)
    check_read([False, False], 0)  # Correct generation, still unpublished.
    writer.replay()
    assert published.all() and store.issued.all()
    assert table[:, 0, 4:].tolist() == [[n, 2], [n, 2]]
    store.pages.fill_(77)
    dst.fill_(55)
    step(False)
    eager = dst.clone()
    check_read([True, True], capacity)
    assert torch.equal(eager, dst)

    store.failed[per_request - 1] = True
    check_read([False, True], capacity)
    store.batch_report.fill_(True)
    check_read([False, False], capacity)
    store.failed.zero_()
    for bad in (-1, n):
        rows[0, -1] = bad
        check_read([False, True], per_request)
    rows[0, -1] = n - 1
    gens[0] = 1
    check_read([False, True], per_request)
    gens[0] = 2
    check_read([True, True], capacity)

    # The same graph must ignore stale columns and padded requests, including
    # a previously failed block when that block is no longer requested.
    real.fill_(1)
    counts[1] = n + 1
    counts[0] = 2
    rows[0, 0], rows[0, 1] = n - 1, 0
    check_read([True, True], per_request, [[n - 1, 0], []])
    store.failed[per_request - 1] = True
    rows[0, 0] = 0
    check_read([True, True], span, [[0, 0], []])
    counts[0] = 0
    check_read([True, True], 0, [[], []])
    real.zero_()
    counts.fill_(n + 1)
    check_read([True, True], 0, [[], []])
    assert table[:, 0, 4:].tolist() == [[n, 2], [n, 2]]
    assert addresses() == original_addresses

    # Local's aggregate failure must also suppress both write publications.
    done.record()
    for lease in leases:
        allocator.retire(lease, [done])
    allocator.drain()
    bind(3)
    gens.fill_(3)
    real.fill_(2)
    counts.fill_(n)
    rows.copy_(columns.expand_as(rows))
    store.failed[per_request - 1] = True
    writer.replay()
    assert store.issued.all() and not published.any()
    assert table[:, 0, 4:].tolist() == [[0, 3], [0, 3]]


def test_logical_plan_storage_commit_replay():
    from sglang.kernels.ops.kvcache.hisparse import (
        HiSparseSwapPlan,
        commit_hisparse_swap_in,
        plan_hisparse_swap_in,
    )
    from sglang.kernels.ops.kvcache.hisparse_storage import (
        publish_hisparse_rows,
        resolve_hisparse_rows,
        unpack_hisparse_rows,
    )

    device = torch.device("cuda")
    allocator = HiSparseStorageAllocator(
        2, request_capacity=2, row_bytes=[512], device=device
    )
    for slot in range(2):
        allocator.bind(allocator.reserve([1]), slot, 1, row_limits=[8])
    mapping = allocator.mapping.layer_args(0)
    store = _MockPageStore(2, 1, device)
    # Same logical row, different request data. Other offsets retain poison.
    store.data[0, 2048:2560].fill_(11)
    store.data[1, 2048:2560].fill_(22)
    ids = torch.tensor([1, 0], dtype=torch.int32, device=device)
    gens = torch.ones(2, dtype=torch.int64, device=device)
    real = torch.tensor([2], dtype=torch.int32, device=device)
    lengths = torch.full_like(gens, 8)
    ok = torch.empty_like(ids, dtype=torch.bool)
    batch = (ids, gens, real)
    publish_hisparse_rows(
        *mapping, *batch, torch.zeros_like(gens), lengths, torch.ones_like(ok), ok
    )
    assert ok.all()
    tags = torch.tensor([[0, 1, 2, 3, -1]] * 2, dtype=torch.int32, device=device)
    locs = torch.arange(10, dtype=torch.int32, device=device).view(2, 5)
    lru = torch.arange(4, dtype=torch.int16, device=device).repeat(2, 1)
    top = torch.tensor([[4, 4, 1, 1]] * 2, dtype=torch.int32, device=device)
    kv = torch.full((10, 1, 512), 55, dtype=torch.uint8, device=device)
    plan = HiSparseSwapPlan(
        top_k_device_locs=torch.empty_like(top),
        miss_rows=torch.empty_like(top, dtype=torch.int64),
        miss_dst=torch.empty_like(top),
        miss_count=torch.empty_like(ids),
        miss_slots=torch.empty_like(lru),
        next_lru=torch.empty_like(lru),
    )
    blocks = torch.empty_like(plan.miss_rows)
    offsets = torch.empty_like(top)
    common = dict(
        req_pool_indices=ids,
        num_real_reqs=real,
        device_buffer_tokens=tags,
        lru_slots=lru,
        plan=plan,
    )

    def step():
        plan_hisparse_swap_in(
            top_k=top, device_buffer_locs=locs, seq_lens=lengths, **common
        )
        resolve_hisparse_rows(
            *mapping, *batch, plan.miss_rows, plan.miss_count, blocks, offsets, ok
        )
        store.submit(blocks, ok, write=False)
        unpack_hisparse_rows(
            (kv,),
            store.pages,
            plan.miss_dst,
            blocks + 1,
            offsets,
            plan.miss_count,
            real,
            ok,
            row_bytes=mapping[2],
        )
        commit_hisparse_swap_in(success=ok, **common)

    real.zero_()
    graph = _capture(step)
    real.fill_(2)
    store.failed[0] = True
    graph.replay()
    assert plan.miss_count.tolist() == [1, 1]
    assert plan.top_k_device_locs.tolist() == [[5, 5, 6, 6], [0, 0, 1, 1]]
    assert ok.tolist() == [True, False]
    assert tags[:, 0].tolist() == [0, 4] and lru[0].tolist() == [0, 1, 2, 3]
    expected = torch.full_like(kv, 55)
    expected[5].fill_(22)
    assert torch.equal(kv, expected)

    store.failed.zero_()
    gens[1] = 0
    graph.replay()
    assert ok.tolist() == [True, False] and not store.issued.any()
    assert tags[0, 0].item() == 0 and torch.equal(kv, expected)
    gens[1] = 1
    real.fill_(1)
    graph.replay()
    assert plan.miss_count.tolist() == [0, 0] and not store.issued.any()
    assert tags[0, 0].item() == 0 and torch.equal(kv, expected)
    real.fill_(2)
    graph.replay()
    expected[0].fill_(11)
    assert ok.all() and store.issued.tolist() == [True, False]
    assert tags[:, 0].tolist() == [4, 4] and torch.equal(kv, expected)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
