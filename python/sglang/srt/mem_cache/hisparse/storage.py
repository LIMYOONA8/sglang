"""Request-scoped reservations for HiSparse storage, independent of page I/O."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple, Protocol, Sequence

import torch


def _required_blocks(rows: int, width: int) -> int:
    if type(rows) is not int or not 0 <= rows < 2**63 or not 0 < width < 2**63:
        raise ValueError("Invalid HiSparse storage geometry")
    group = max(1, 4096 // width)
    blocks = ((rows + group - 1) // group) * ((width + 4095) // 4096)
    if blocks >= 2**63:
        raise ValueError("HiSparse block count exceeds int64")
    return blocks


class BlockRange(NamedTuple):
    """A contiguous run of 4 KiB blocks relative to the backing store."""

    base_block: int
    block_count: int


@dataclass(frozen=True, eq=False)
class StorageReservation:
    """Identity is the lease. Reusing the same blocks creates a distinct ticket."""

    layers: tuple[BlockRange, ...]


@dataclass(frozen=True, eq=False)
class StorageLease:
    """One binding of a reservation to a request slot."""

    req_pool_idx: int
    generation: int
    reservation: StorageReservation


class _CompletionEvent(Protocol):
    def query(self) -> bool: ...

    def synchronize(self) -> None: ...


class HiSparseStorageMap:
    """Fixed-address [slot, physical layer, field] table shared by graph replays.

    Updates use the owner's stream, outside capture. Join any side streams
    before changing entries. Only the publication kernel advances the watermark.
    """

    def __init__(
        self,
        request_capacity: int,
        block_count: int,
        row_bytes: Sequence[int],
        device: torch.device,
    ) -> None:
        self._widths = tuple(row_bytes)
        if not self._widths or any(
            type(n) is not int or not 0 < n < 2**63 for n in self._widths
        ):
            raise ValueError("Invalid HiSparse layer row widths")
        self._capacity = block_count
        self._table = torch.zeros(
            (request_capacity, len(self._widths), 6), dtype=torch.int64, device=device
        )
        self._table[:, :, 0].fill_(-1)

    def layer_args(self, pool_layer: int) -> tuple[torch.Tensor, int, int, int]:
        """Shared prefix of the resolve and publish kernel arguments."""
        if not 0 <= pool_layer < len(self._widths):
            raise IndexError("Invalid HiSparse storage layer")
        return self._table, pool_layer, self._widths[pool_layer], self._capacity

    def _bind(self, lease: StorageLease, row_limits: Sequence[int]) -> None:
        layers = lease.reservation.layers
        if len(row_limits) != len(layers) or len(layers) != len(self._widths):
            raise ValueError("Expected one storage range and row limit per layer")
        entries = []
        for run, limit, width in zip(layers, row_limits, self._widths):
            if not 0 < _required_blocks(limit, width) <= run.block_count:
                raise ValueError("Row limit exceeds the reserved storage range")
            # Relative base, length, generation, row limit, published rows, state.
            entries.append((*run, lease.generation, limit, 0, 1))
        dst = self._table[lease.req_pool_idx]
        dst.copy_(
            torch.tensor(entries, dtype=torch.int64, device="cpu"), non_blocking=True
        )
        dst[:, 5].fill_(2)  # ACTIVE, after all fields are visible on this stream.

    def _invalidate(self, slot: int) -> None:
        self._table[slot, :, 5].fill_(4)  # RETIRING

    def _clear(self, slot: int) -> None:
        entry = self._table[slot]
        entry.zero_()
        entry[:, 0].fill_(-1)


class HiSparseStorageAllocator:
    """Single-owner CPU allocator for per-request, per-pool-layer storage.

    A request can reserve before it has a request slot. Only unbound tickets
    can be cancelled. Storage referenced by I/O must stay reserved until the
    caller has retired all users.
    """

    def __init__(
        self,
        block_count: int,
        *,
        request_capacity: int,
        row_bytes: Sequence[int] | None = None,
        device: torch.device | None = None,
    ) -> None:
        if type(block_count) is not int or not 0 < block_count < 2**63:
            raise ValueError("Invalid storage block count")
        if type(request_capacity) is not int or request_capacity <= 0:
            raise ValueError("Invalid request capacity")
        if (row_bytes is None) != (device is None):
            raise ValueError("Provide both layer row widths and a mapping device")
        self.mapping = (
            HiSparseStorageMap(request_capacity, block_count, row_bytes, device)
            if row_bytes is not None and device is not None
            else None
        )
        self._free = [BlockRange(0, block_count)]
        self._reserved: set[StorageReservation] = set()
        self._generations = [0] * request_capacity
        self._active: dict[int, StorageLease] = {}
        self._retiring: dict[
            int, tuple[StorageLease, tuple[_CompletionEvent, ...]]
        ] = {}

    @property
    def available_blocks(self) -> int:
        return sum(run.block_count for run in self._free)

    def reserve(self, blocks_per_layer: Sequence[int]) -> StorageReservation | None:
        """Reserve all physical layers or leave the free list unchanged.

        Each layer needs one contiguous range, including its partial last group.
        A fragmented store may reject a request even with enough total space.
        """
        counts = tuple(blocks_per_layer)
        if not counts or any(type(n) is not int or not 0 < n < 2**63 for n in counts):
            raise ValueError("Expected positive signed 64-bit layer block counts")
        if sum(counts) > self.available_blocks:
            return None

        # Try larger layers first on a private copy. A failed fit never needs
        # to free partial allocations or merge the live list.
        free = self._free.copy()
        bases = [0] * len(counts)
        for layer in sorted(range(len(counts)), key=counts.__getitem__, reverse=True):
            count = counts[layer]
            for i, (base, length) in enumerate(free):
                if length < count:
                    continue
                bases[layer] = base
                if length == count:
                    free.pop(i)
                else:
                    free[i] = BlockRange(base + count, length - count)
                break
            else:
                return None

        ticket = StorageReservation(
            tuple(BlockRange(*pair) for pair in zip(bases, counts))
        )
        self._reserved.add(ticket)
        self._free = free
        return ticket

    def cancel_reservation(self, ticket: StorageReservation) -> bool:
        """Cancel once. Stale or foreign tickets cannot free a reused range."""
        if ticket not in self._reserved:
            return False
        self._release(ticket)
        self._reserved.remove(ticket)
        return True

    def bind(
        self,
        ticket: StorageReservation,
        req_pool_idx: int,
        generation: int,
        *,
        row_limits: Sequence[int] | None = None,
    ) -> StorageLease:
        """Bind once using the slot owner's monotonically increasing generation."""
        if ticket not in self._reserved:
            raise ValueError("Expected an unbound storage reservation")
        if type(req_pool_idx) is not int or not 0 <= req_pool_idx < len(
            self._generations
        ):
            raise ValueError("Invalid request slot")
        if req_pool_idx in self._active or req_pool_idx in self._retiring:
            raise RuntimeError("Request slot is still in use")
        if (
            type(generation) is not int
            or not self._generations[req_pool_idx] < generation < 2**63
        ):
            raise ValueError("Invalid or stale request generation")
        lease = StorageLease(req_pool_idx, generation, ticket)
        if self.mapping is not None:
            if row_limits is None:
                raise ValueError("Mapped reservations require row limits")
            self.mapping._bind(lease, row_limits)
        elif row_limits is not None:
            raise ValueError("Row limits require a storage mapping")
        self._reserved.remove(ticket)
        self._generations[req_pool_idx] = generation
        self._active[req_pool_idx] = lease
        return lease

    def lookup(self, req_pool_idx: int, generation: int) -> StorageLease | None:
        """Resolve a control-plane completion only while its lease is active."""
        if type(req_pool_idx) is not int or type(generation) is not int:
            return None
        lease = self._active.get(req_pool_idx)
        if lease is None or lease.generation != generation:
            return None
        return lease

    def retire(self, lease: StorageLease, events: Sequence[_CompletionEvent]) -> bool:
        """Stop admitting users and retain blocks until all last uses complete.

        The caller must record the events after the last I/O, graph replay and
        consumer on each stream, and must not re-record them before reclamation.
        Pass an empty sequence only when there are no outstanding users.
        """
        slot = lease.req_pool_idx
        if self._active.get(slot) is not lease:
            return False
        pending = tuple(events)
        if self.mapping is not None:
            self.mapping._invalidate(slot)
        if pending:
            self._retiring[slot] = (lease, pending)
        else:
            self._release_lease(lease)
        del self._active[slot]
        return True

    def reclaim_completed(self) -> int:
        """Poll all retiring slots without blocking on the oldest request."""
        reclaimed = 0
        for slot, (lease, events) in list(self._retiring.items()):
            if all(event.query() for event in events):
                self._release_lease(lease)
                del self._retiring[slot]
                reclaimed += 1
        return reclaimed

    def drain(self) -> None:
        """Wait for retired leases at shutdown. Keep ownership on event failure."""
        for slot, (lease, events) in list(self._retiring.items()):
            for event in events:
                event.synchronize()
            self._release_lease(lease)
            del self._retiring[slot]

    def _release_lease(self, lease: StorageLease) -> None:
        if self.mapping is not None:
            self.mapping._clear(lease.req_pool_idx)
        self._release(lease.reservation)

    def _release(self, ticket: StorageReservation) -> None:
        free: list[BlockRange] = []
        for run in sorted([*self._free, *ticket.layers]):
            if free:
                base, length = free[-1]
                end = base + length
                if end > run.base_block:
                    raise RuntimeError("Overlapping HiSparse storage ranges")
                if end == run.base_block:
                    free[-1] = BlockRange(base, length + run.block_count)
                    continue
            free.append(run)

        self._free = free
