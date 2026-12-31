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


def direct_workspace_bytes(
    request_rows: int, selection_width: int, hot_size: int, row_bytes: int, layers: int
) -> int:
    """Conservative fixed device allocation bound, excluding graph temporaries."""
    span = _required_blocks(1, row_bytes)
    pages = selection_width * span + int(row_bytes <= 2048)
    # Page, block ID, native IO request and completion record.
    io_bytes = pages * (4096 + 8 + 24 + 64)
    # Open group, storage mapping and status per local layer.
    layer_bytes = layers * (4096 * int(row_bytes <= 2048) + 6 * 8)
    # Decode plan, identities, success/error and backup status.
    plan_bytes = selection_width * (8 + 4 + 2) + hot_size * 2 + 4 + 16 + 1 + 72
    return request_rows * (io_bytes + layer_bytes + plan_bytes + 81) + 4096


@dataclass(frozen=True, eq=False)
class HiSparseLayerLayout:
    """Zero-copy uint8 segments in storage order, indexed by [page, slot, byte].

    Flat buffers with a partial page use one slot per view page. Each pointer
    includes its offset. The first two strides are in bytes, including padding.
    """

    pool_layer: int
    segments: tuple[torch.Tensor, ...]
    compress_ratio: int = 1

    @property
    def row_bytes(self) -> int:
        return sum(segment.size(2) for segment in self.segments)

    @property
    def slots(self) -> int:
        pages, slots, _ = self.segments[0].shape
        return pages * slots

    def required_blocks(self, logical_rows: int) -> int:
        """History rows are already compressed and may exceed hot pool capacity."""
        return _required_blocks(logical_rows, self.row_bytes)


def _flat_segment(
    buffer: torch.Tensor, heads: int, dim: int, page_size: int
) -> torch.Tensor:
    from sglang.srt.mem_cache.layout.paged_view import paged_row_view

    if (
        buffer.shape[1:] != (heads, dim)
        or min(buffer.size(0), heads, dim, page_size) <= 0
        or buffer.stride(2) != 1
        or (heads > 1 and buffer.stride(1) != dim)
        or buffer.stride(0) < heads * dim
    ):
        raise ValueError("Expected non-overlapping, dense HiSparse KV rows")
    return paged_row_view(
        buffer, page_size if buffer.size(0) % page_size == 0 else 1
    ).view(torch.uint8)


def _paged_layers(pool) -> tuple[HiSparseLayerLayout, ...]:
    info = pool.paged_buffer_info()
    layout = pool.kv_layout
    slots = info.page_slots
    if (
        info.layout != "v4"
        or layout.value != info.layout
        or slots != 64
        or pool.compress_ratio != 4
        or info.page_bytes != layout.page_bytes(slots)
    ):
        raise ValueError("Unsupported HiSparse paged KV layout")
    # Match get_pointer_paged: two dense regions followed by page padding.
    data_stride, scale_base, scale_stride = layout.row_addressing(slots)
    layers = []
    for index, pages in enumerate(info.buffers):
        if (
            pages.dtype != torch.uint8
            or pages.shape[1:] != (info.page_bytes,)
            or pages.size(0) == 0
            or pages.stride() != (info.page_bytes, 1)
        ):
            raise ValueError("Invalid HiSparse KV page geometry")
        data = pages[:, :scale_base].view(pages.size(0), slots, data_stride)
        scales = pages[:, scale_base : scale_base + slots * scale_stride].view(
            pages.size(0), slots, scale_stride
        )
        layers.append(HiSparseLayerLayout(index, (data, scales), pool.compress_ratio))
    return tuple(layers)


def _check_kv_ranges(k: torch.Tensor, v: torch.Tensor) -> None:
    """Allow disjoint allocations and disjoint columns of a shared slab."""
    first, second = sorted((k, v), key=torch.Tensor.data_ptr)
    stride = first.stride(0)
    distance = (second.data_ptr() - first.data_ptr()) // first.element_size()
    if distance >= (first.size(0) - 1) * stride + first[0].numel():
        return
    offset = distance % stride if stride else 0
    if (
        stride != second.stride(0)
        or offset < first[0].numel()
        or offset + second[0].numel() > stride
    ):
        raise ValueError("Overlapping HiSparse K/V buffers")


def _flat_layers(pool) -> tuple[HiSparseLayerLayout, ...]:
    from sglang.srt.mem_cache.device_pool_info import (
        KVBufferLayout,
        MHABufferInfo,
        MLABufferInfo,
    )
    from sglang.srt.mem_cache.hicache_storage import PoolName

    (kv,) = (p for p in pool.get_device_pool_infos() if p.pool_name == PoolName.KV)
    info = kv.buffer_info
    if not isinstance(info, (MLABufferInfo, MHABufferInfo)) or info.scales is not None:
        raise ValueError("Unsupported HiSparse KV buffers or external scales")
    info.validate(layer_ids=kv.layer_ids)
    buffers = info.buffers
    if isinstance(info, MLABufferInfo):
        if not isinstance(buffers, tuple) or set(info.layer_indices) != set(
            range(info.device_layer_num)
        ):
            raise ValueError("Expected a complete local MLA pool")
        return tuple(
            HiSparseLayerLayout(
                i, (_flat_segment(buf, 1, info.kv_cache_dim, info.page_size),)
            )
            for i, buf in sorted(zip(info.layer_indices, buffers))
        )

    def segments(buf, dim):
        if buffers.layout == KVBufferLayout.NHD:
            return (_flat_segment(buf, info.head_num, dim, info.page_size),)
        if (
            buffers.layout == KVBufferLayout.HND
            and buf.shape[1:] == (info.head_num, info.page_size, dim)
            and buf.size(0) > 0
            and buf.is_contiguous()
        ):
            # Heads occupy separate regions in a physical page.
            return buf.view(torch.uint8).unbind(1)
        raise ValueError("Unsupported HiSparse K/V geometry")

    layers = []
    for i, (k, v) in enumerate(zip(buffers.k, buffers.v)):
        keys = segments(k, info.head_dim)
        values = segments(v, info.v_head_dim)
        if keys[0].shape[:2] != values[0].shape[:2]:
            raise ValueError("Mismatched HiSparse K/V slots")
        _check_kv_ranges(k, v)
        layers.append(HiSparseLayerLayout(i, keys + values))
    return tuple(layers)


def describe_hisparse_pool(pool) -> tuple[HiSparseLayerLayout, ...]:
    """Describe get_hisparse_kvcache() once, in local physical layer order.

    The caller routes model layers to pool indices, including PP and hybrid
    remapping. Index, SWA and other resident pools have no storage rows here.
    """
    layers = (
        _paged_layers(pool)
        if hasattr(pool, "paged_buffer_info")
        else _flat_layers(pool)
    )
    if not layers or len({s.device for layer in layers for s in layer.segments}) != 1:
        raise ValueError("Expected a nonempty HiSparse pool on one device")
    return layers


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
        for slot in list(self._retiring):
            self.wait_for_slot(slot)

    def wait_for_slot(self, slot: int) -> None:
        """Wait only if the request pool has recycled a still-retiring slot."""
        if slot not in self._retiring:
            return
        lease, events = self._retiring[slot]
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
