"""HiSparse storage reservations require neither CUDA nor an external store."""

import random
import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.mem_cache.deepseek_v4_buffer_info import DSV4PagedBufferInfo
from sglang.srt.mem_cache.device_pool_info import (
    DevicePoolInfo,
    KVBufferLayout,
    KVBuffers,
    MHABufferInfo,
    MLABufferInfo,
)
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.hisparse.storage import (
    BlockRange,
    HiSparseStorageAllocator,
    StorageLease,
    StorageReservation,
    describe_hisparse_pool,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _pool(info, layer_ids=(17,)):
    kv = DevicePoolInfo(
        pool_name=PoolName.KV,
        indices_from_pool=PoolName.KV,
        layer_ids=layer_ids,
        buffer_info=info,
    )
    index = SimpleNamespace(pool_name=PoolName.INDEXER)
    return SimpleNamespace(get_device_pool_infos=lambda: (index, kv))


@pytest.mark.parametrize(
    "dtype,width,group", [(torch.bfloat16, 576, 3), (torch.uint8, 656, 6)]
)
def test_mla_physical_order_and_history_capacity(dtype, width, group):
    slab = torch.zeros(2, 8, 1, width + 16, dtype=dtype)
    a, b = slab[:, :, :, 8 : 8 + width]
    info = MLABufferInfo(
        buffers=(b, a),
        data_ptrs=None,
        layer_indices=(1, 0),
        device_layer_num=2,
        page_size=4,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        kv_cache_dim=width,
        dtype=dtype,
        device=a.device,
        packed_fp8=dtype == torch.uint8,
    )
    layers = describe_hisparse_pool(_pool(info, (29, 17)))
    for i, layer in enumerate(layers):
        assert layer.pool_layer == i and layer.slots == 8
        assert layer.row_bytes == width * dtype.itemsize
        (segment,) = layer.segments
        assert segment.dtype == torch.uint8
        assert segment[1, 2].data_ptr() == (a, b)[i][6].data_ptr()
        assert layer.required_blocks(0) == 0
        assert layer.required_blocks(group) == 1
        assert layer.required_blocks(group + 1) == 2
        assert layer.required_blocks(2**60 + 1) == (2**60 + group) // group
    allocator = HiSparseStorageAllocator(
        100,
        request_capacity=1,
        row_bytes=[layer.row_bytes for layer in layers],
        device=a.device,
    )
    limits = [100, 101]
    ticket = allocator.reserve(
        [layer.required_blocks(n) for layer, n in zip(layers, limits)]
    )
    allocator.bind(ticket, 0, 1, row_limits=limits)
    assert allocator.mapping.layer_args(1)[2] == layers[1].row_bytes


def _mha_pool(k, v, layout=KVBufferLayout.NHD):
    buffers = KVBuffers(
        k=(k,), v=(v,), k_data_ptrs=None, v_data_ptrs=None, layout=layout
    )
    return _pool(
        MHABufferInfo(
            buffers=buffers,
            page_size=4,
            head_num=2,
            head_dim=k.size(-1),
            v_head_dim=v.size(-1),
            dtype=k.dtype,
            device=k.device,
        )
    )


def test_kv_widths_strides_and_large_rows():
    slab = torch.empty(5, 4096 + 16, dtype=torch.bfloat16)
    k = slab[:, :3072].view(5, 2, 1536)
    v = slab[:, 3072:4096].view(5, 2, 512)
    (layer,) = describe_hisparse_pool(_mha_pool(k, v))
    keys, values = layer.segments
    assert (keys.size(2), values.size(2)) == (6144, 2048)
    assert keys[4, 0].data_ptr() == k[4].data_ptr()
    assert values[4, 0].data_ptr() == v[4].data_ptr()
    assert layer.required_blocks(7) == 14
    for rows in (-1, True, 2**62):
        with pytest.raises(ValueError):
            layer.required_blocks(rows)


def test_hnd_heads_are_separate_segments():
    k, v = torch.empty(2, 3, 2, 4, 64, dtype=torch.bfloat16)
    (layer,) = describe_hisparse_pool(_mha_pool(k, v, KVBufferLayout.HND))
    assert layer.row_bytes == 512 and layer.slots == 12
    assert [s[2, 3].data_ptr() for s in layer.segments] == [
        buf[2, h, 3].data_ptr() for buf in (k, v) for h in range(2)
    ]


def test_paged_scale_boundary_and_padding():
    pages = torch.zeros(2, 37440, dtype=torch.uint8)
    info = DSV4PagedBufferInfo.from_buffers((pages,), page_slots=64, layout="v4")
    layout = SimpleNamespace(
        value="v4",
        page_bytes=lambda n: 37440,
        row_addressing=lambda n: (576, n * 576, 8),
    )
    pool = SimpleNamespace(
        paged_buffer_info=lambda: info, kv_layout=layout, compress_ratio=4
    )
    (layer,) = describe_hisparse_pool(pool)
    data, scales = layer.segments
    assert (layer.slots, layer.compress_ratio, layer.row_bytes) == (128, 4, 584)
    assert layer.required_blocks(8) == 2
    for row in (63, 64):
        p, s = divmod(row, 64)
        assert data[p, s].data_ptr() == pages[p, 576 * s].data_ptr()
        assert scales[p, s].data_ptr() == pages[p, 36864 + 8 * s].data_ptr()
    scales.fill_(1)
    assert torch.all(pages[:, 36864:37376] == 1)
    assert not pages[:, :36864].any() and not pages[:, 37376:].any()
    pool.compress_ratio = 1
    with pytest.raises(ValueError):
        describe_hisparse_pool(pool)


def test_reject_invalid_kv_views():
    k, v = torch.zeros(2, 8, 2, 64)
    for bad in (k, v[:4], v[:1].expand_as(v), v[:, :, ::2]):
        with pytest.raises(ValueError):
            describe_hisparse_pool(_mha_pool(k, bad))
    slab = torch.empty(8, 256)
    k = slab[:, :128].view(8, 2, 64)
    v = slab[:, 120:248].view(8, 2, 64)
    with pytest.raises(ValueError, match="Overlapping"):
        describe_hisparse_pool(_mha_pool(k, v))


def test_large_block_ids_are_exact_and_layer_order_is_stable():
    capacity = 2**63 - 1
    allocator = HiSparseStorageAllocator(capacity, request_capacity=2)
    ticket = allocator.reserve([2, capacity - 2])
    assert ticket.layers == (BlockRange(capacity - 2, 2), BlockRange(0, capacity - 2))
    assert allocator.available_blocks == 0
    assert allocator.reserve([1]) is None
    assert allocator.cancel_reservation(ticket)
    assert allocator.available_blocks == capacity


def test_fragmentation_rolls_back_all_layers():
    allocator = HiSparseStorageAllocator(10, request_capacity=2)
    left, middle, right, tail = [allocator.reserve([n]) for n in (4, 2, 2, 2)]
    assert allocator.cancel_reservation(left)
    assert allocator.cancel_reservation(right)
    # Six blocks are free, but the second layer cannot fit after the first.
    assert allocator.reserve([3, 3]) is None
    assert allocator.available_blocks == 6
    both = allocator.reserve([2, 4])
    assert both.layers == (BlockRange(6, 2), BlockRange(0, 4))
    for ticket in (middle, tail, both):
        assert allocator.cancel_reservation(ticket)
    assert allocator.reserve([10]).layers == (BlockRange(0, 10),)


def test_stale_cancellation_cannot_free_reallocated_blocks():
    allocator = HiSparseStorageAllocator(4, request_capacity=2)
    old = allocator.reserve([4])
    assert allocator.cancel_reservation(old)
    live = allocator.reserve([4])
    assert live.layers == old.layers
    for stale in (
        old,
        StorageReservation(live.layers),
        HiSparseStorageAllocator(4, request_capacity=2).reserve([4]),
    ):
        assert not allocator.cancel_reservation(stale)
        assert allocator.reserve([1]) is None
    assert allocator.cancel_reservation(live)
    assert not allocator.cancel_reservation(live)
    assert allocator.available_blocks == 4


def test_invalid_sizes_leave_capacity_unchanged():
    allocator = HiSparseStorageAllocator(8, request_capacity=2)
    for invalid in (0, -1, True, 1.5, 2**63):
        with pytest.raises(ValueError):
            HiSparseStorageAllocator(invalid, request_capacity=2)
        with pytest.raises(ValueError):
            allocator.reserve([1, invalid])
    with pytest.raises(ValueError):
        allocator.reserve([])
    assert allocator.reserve([2**62, 2**62]) is None
    assert allocator.available_blocks == 8


def test_reservations_never_overlap():
    rng = random.Random(42)
    allocator = HiSparseStorageAllocator(64, request_capacity=2)
    live = []
    occupied = set()
    for _ in range(1000):
        if live and rng.random() < 0.45:
            ticket, blocks = live.pop(rng.randrange(len(live)))
            assert allocator.cancel_reservation(ticket)
            occupied.difference_update(blocks)
        else:
            counts = [rng.randint(1, 8) for _ in range(rng.randint(1, 4))]
            ticket = allocator.reserve(counts)
            if ticket is not None:
                blocks = {i for base, n in ticket.layers for i in range(base, base + n)}
                assert len(blocks) == sum(counts)
                assert 0 <= min(blocks) <= max(blocks) < 64
                assert blocks.isdisjoint(occupied)
                occupied.update(blocks)
                live.append((ticket, blocks))
        assert allocator.available_blocks == 64 - len(occupied)
    for ticket, _ in live:
        assert allocator.cancel_reservation(ticket)
    assert allocator.reserve([64]).layers == (BlockRange(0, 64),)


class _Event:
    def __init__(self):
        self.done = False
        self.failed = False

    def query(self):
        if self.failed:
            raise RuntimeError("event failed")
        return self.done

    def synchronize(self):
        if self.failed:
            raise RuntimeError("event failed")
        self.done = True


def test_binding_checks_owner_slot_and_generation_before_consuming_ticket():
    allocator = HiSparseStorageAllocator(8, request_capacity=2)
    first = allocator.reserve([4])
    second = allocator.reserve([4])
    for slot in (-1, 2, True, 0.5):
        with pytest.raises(ValueError, match="slot"):
            allocator.bind(first, slot, 1)
    for generation in (0, -1, True, 1.5, 2**63):
        with pytest.raises(ValueError, match="generation"):
            allocator.bind(first, 0, generation)
    with pytest.raises(ValueError, match="unbound"):
        allocator.bind(StorageReservation(first.layers), 0, 1)
    lease = allocator.bind(first, 0, 7)
    assert not allocator.cancel_reservation(first)
    with pytest.raises(ValueError, match="unbound"):
        allocator.bind(first, 1, 7)
    with pytest.raises(RuntimeError, match="in use"):
        allocator.bind(second, 0, 8)
    assert allocator.lookup(0, 7) is lease
    assert allocator.lookup(False, 7) is None
    assert allocator.lookup(0, 7.0) is None
    assert allocator.lookup(0, 8) is None
    assert allocator.retire(lease, [])
    for generation in (6, 7):
        with pytest.raises(ValueError, match="stale"):
            allocator.bind(second, 0, generation)
    assert allocator.cancel_reservation(second)
    assert allocator.available_blocks == 8


def test_retiring_slot_waits_for_all_streams_and_rejects_stale_completion():
    allocator = HiSparseStorageAllocator(8, request_capacity=2)
    lease = allocator.bind(allocator.reserve([1, 3]), 1, 1)
    next_ticket = allocator.reserve([4])
    io, consumer = _Event(), _Event()
    events = [io, consumer]
    assert allocator.retire(lease, events)
    events.clear()
    assert allocator.lookup(1, 1) is None
    assert not allocator.retire(lease, [])
    assert not allocator.cancel_reservation(lease.reservation)
    io.done = True
    assert allocator.reclaim_completed() == 0
    assert allocator.available_blocks == 0
    with pytest.raises(RuntimeError, match="in use"):
        allocator.bind(next_ticket, 1, 2)
    consumer.done = True
    assert allocator.reclaim_completed() == 1
    assert allocator.reclaim_completed() == 0
    assert allocator.cancel_reservation(next_ticket)
    current = allocator.bind(allocator.reserve([1, 3]), 1, 2)
    assert current.reservation.layers == lease.reservation.layers
    assert allocator.lookup(1, 1) is None
    assert not allocator.retire(lease, [])
    assert not allocator.retire(StorageLease(1, 2, current.reservation), [])
    assert allocator.lookup(1, 2) is current
    assert allocator.available_blocks == 4
    assert allocator.retire(current, [])
    assert allocator.available_blocks == 8


def test_ready_slot_can_retire_before_an_earlier_pending_slot():
    allocator = HiSparseStorageAllocator(8, request_capacity=2)
    slow, fast = _Event(), _Event()
    for slot, event in enumerate((slow, fast)):
        lease = allocator.bind(allocator.reserve([4]), slot, 1)
        assert allocator.retire(lease, [event])
    fast.done = True
    assert allocator.reclaim_completed() == 1
    assert not slow.done
    current = allocator.bind(allocator.reserve([4]), 1, 2)
    assert current.reservation.layers == (BlockRange(4, 4),)
    allocator.drain()
    assert slow.done and allocator.available_blocks == 4
    assert allocator.lookup(1, 2) is current
    assert allocator.retire(current, [])
    assert allocator.available_blocks == 8


def test_event_failure_keeps_blocks_and_slot_until_safe_to_reclaim():
    allocator = HiSparseStorageAllocator(4, request_capacity=1)
    lease = allocator.bind(allocator.reserve([4]), 0, 2**63 - 1)
    event = _Event()
    event.failed = True
    assert allocator.retire(lease, [event])
    for reclaim in (allocator.reclaim_completed, allocator.drain):
        with pytest.raises(RuntimeError, match="event failed"):
            reclaim()
        assert allocator.reserve([1]) is None
    event.failed = False
    allocator.drain()
    allocator.drain()
    ticket = allocator.reserve([4])
    for generation in (1, 2**63):
        with pytest.raises(ValueError, match="generation"):
            allocator.bind(ticket, 0, generation)
    assert allocator.cancel_reservation(ticket)


def test_mapping_keeps_address_and_layer_order_across_reuse():
    allocator = HiSparseStorageAllocator(
        8, request_capacity=2, row_bytes=[584, 8192], device=torch.device("cpu")
    )
    table, layer, width, capacity = allocator.mapping.layer_args(1)
    assert (layer, width, capacity) == (1, 8192, 8)
    assert table.shape == (2, 2, 6) and table.is_contiguous()
    address = table.data_ptr()
    ticket = allocator.reserve([2, 6])
    for limits in (None, [7], [0, 1], [15, 3], [14, 4], [True, 1]):
        with pytest.raises(ValueError):
            allocator.bind(ticket, 1, 5, row_limits=limits)
        assert table[:, :, 0].eq(-1).all()
    lease = allocator.bind(ticket, 1, 5, row_limits=[13, 3])
    assert table[1].tolist() == [[6, 2, 5, 13, 0, 2], [0, 6, 5, 3, 0, 2]]
    table[1, 0, 4] = 7
    event = _Event()
    allocator.retire(lease, [event])
    assert table[1, :, 5].tolist() == [4, 4]
    assert allocator.reclaim_completed() == 0
    event.done = True
    assert allocator.reclaim_completed() == 1
    assert table[1].tolist() == [[-1, 0, 0, 0, 0, 0]] * 2
    new = allocator.bind(allocator.reserve([2, 6]), 1, 6, row_limits=[14, 3])
    assert not allocator.retire(lease, [])
    assert allocator.mapping.layer_args(0)[0].data_ptr() == address
    assert table[1, 0].tolist() == [6, 2, 6, 14, 0, 2]
    assert allocator.retire(new, [])
    assert table[1].equal(table[0])


def test_mapping_geometry_and_capacity_boundaries():
    device = torch.device("cpu")
    for widths in ([], [0], [True], [2**63]):
        with pytest.raises(ValueError):
            HiSparseStorageAllocator(
                5, request_capacity=1, row_bytes=widths, device=device
            )
    limit = 2**63 - 1
    allocator = HiSparseStorageAllocator(
        limit, request_capacity=1, row_bytes=[4096], device=device
    )
    for layer in (-1, 1):
        with pytest.raises(IndexError):
            allocator.mapping.layer_args(layer)
    allocator.bind(allocator.reserve([limit]), 0, limit, row_limits=[limit])
    assert allocator.mapping.layer_args(0)[0][0, 0].tolist() == [
        0,
        limit,
        limit,
        limit,
        0,
        2,
    ]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
