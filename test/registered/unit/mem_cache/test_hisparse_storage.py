"""HiSparse storage reservations require neither CUDA nor an external store."""

import random
import sys

import pytest
import torch

from sglang.srt.mem_cache.hisparse.storage import (
    BlockRange,
    HiSparseStorageAllocator,
    StorageLease,
    StorageReservation,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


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
