"""Single-stream append of completed HiSparse rows to a page store."""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

import torch

from sglang.srt.mem_cache.hisparse.storage import (
    HiSparseLayerLayout,
    HiSparseStorageAllocator,
    StorageLease,
    StorageReservation,
    describe_hisparse_pool,
)

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.mem_cache.hisparse.runtime import MFlashKVConfig, MFlashKVRuntime


class HiSparseCapacityError(ValueError):
    """A request that could not fit even in an empty store."""


class HiSparseBackup:
    """Back up one physical slot sequence across the local HiSparse layers.

    The owner serializes access on the opening stream, including mapping
    changes and reads. Slot lists contain completed, already compressed rows.
    The host cursor tracks enqueued rows only. Consumers must wait for the
    stream and check success before using the device watermark or open group.
    """

    @classmethod
    def open_local(
        cls,
        config: MFlashKVConfig,
        pool,
        request_capacity: int,
        selection_width: int,
        compress_ratio: int,
    ) -> HiSparseBackup:
        """Open only after validating the layout and allocating the hot pool."""
        from sglang.srt.mem_cache.hisparse.runtime import MFlashKVRuntime

        if request_capacity <= 0 or selection_width <= 0:
            raise ValueError("Invalid HiSparse workspace dimensions")
        layers = describe_hisparse_pool(pool)
        if len(layers) != pool.layer_num or any(
            layer.compress_ratio != compress_ratio for layer in layers
        ):
            raise ValueError("Incompatible HiSparse Direct pool geometry")
        if sum(layer.required_blocks(1) for layer in layers) > config.block_count:
            raise ValueError("HiSparse storage cannot fit one row per layer")
        # One layer at a time. A partially filled group needs a separate
        # staging page per request after the contiguous SSD read prefix.
        capacity = request_capacity * max(
            selection_width * layer.required_blocks(1) + int(layer.row_bytes <= 2048)
            for layer in layers
        )
        runtime = MFlashKVRuntime(config, capacity)
        stream = torch.cuda.Stream(device=layers[0].segments[0].device)
        stream.wait_stream(torch.cuda.current_stream(stream.device))
        with torch.cuda.stream(stream):
            runtime.open()
            try:
                return cls(layers, runtime, request_capacity)
            except BaseException:
                runtime.close()
                raise

    def __init__(
        self,
        layouts: Sequence[HiSparseLayerLayout],
        runtime: MFlashKVRuntime,
        request_capacity: int,
    ) -> None:
        self.layers = tuple(layouts)
        self.runtime = runtime
        self.device = runtime.pages.device
        self._check_control_stream()
        if not self.layers:
            raise ValueError("Expected at least one HiSparse layer")
        self.compress_ratio = self.layers[0].compress_ratio
        if self.compress_ratio <= 0 or any(
            layer.pool_layer != i
            or layer.compress_ratio != self.compress_ratio
            or not layer.segments
            or any(segment.device != self.device for segment in layer.segments)
            for i, layer in enumerate(self.layers)
        ):
            raise ValueError(
                "Expected local HiSparse layers with a shared slot mapping"
            )
        if any(layer.required_blocks(1) > runtime.capacity for layer in self.layers):
            raise ValueError("Write workspace cannot hold a full HiSparse row")
        self.storage = HiSparseStorageAllocator(
            runtime.config.block_count,
            request_capacity=request_capacity,
            row_bytes=[layer.row_bytes for layer in self.layers],
            device=self.device,
        )
        self._limits: dict[StorageReservation, int] = {}
        self._queued: dict[StorageLease, int] = {}
        self._pending: dict[Req, StorageReservation] = {}
        self._bound: dict[Req, StorageLease] = {}
        self._generation = 0
        self.stream = (
            torch.cuda.current_stream(self.device)
            if self.device.type == "cuda"
            else None
        )
        self.staged = torch.zeros(
            request_capacity,
            dtype=torch.bool,
            device="cpu",
            pin_memory=self.stream is not None,
        )
        self._failed = False
        self.link_fault = runtime.count.new_zeros(1)
        self.tails = tuple(
            runtime.pages.new_empty((request_capacity, 4096))
            if layer.row_bytes <= 2048
            else None
            for layer in self.layers
        )
        self.success = torch.zeros(
            request_capacity, dtype=torch.bool, device=self.device
        )
        # Includes the HBM tail. The map separately tracks sealed SSD rows.
        self.ready_rows = runtime.blocks.new_zeros(request_capacity)
        # The slot and its live lease identify the request and generation.
        # Keep the first failing layer and a copy of its reusable IO report.
        self.errors = runtime.blocks.new_full((request_capacity, 9), -1)
        self._one = runtime.count.new_ones(1)

    def _check_control_stream(self) -> None:
        if self.device.type == "cuda":
            self.runtime.check_stream()
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("HiSparse backup must run outside graph capture")

    def reserve(self, max_tokens: int) -> StorageReservation | None:
        """Return None on transient pressure. Reject impossible requests early."""
        if type(max_tokens) is not int or not 0 < max_tokens < 2**63:
            raise ValueError("Invalid HiSparse token limit")
        rows = max_tokens // self.compress_ratio
        # The map requires a nonempty range even for a sub-compression prompt.
        counts = [layer.required_blocks(max(rows, 1)) for layer in self.layers]
        if sum(counts) > self.runtime.config.block_count:
            raise HiSparseCapacityError(
                "Request exceeds total HiSparse storage capacity"
            )
        ticket = self.storage.reserve(counts)
        if ticket is not None:
            self._limits[ticket] = rows
        return ticket

    def cancel(self, ticket: StorageReservation) -> bool:
        if not self.storage.cancel_reservation(ticket):
            return False
        del self._limits[ticket]
        return True

    def reserve_request(self, req: Req) -> bool:
        """Called once at admission. Resumed prefill chunks retain the ticket."""
        if self._failed:
            raise RuntimeError("HiSparse link failed, worker must exit")
        if req in self._pending or req in self._bound:
            raise RuntimeError("Duplicate HiSparse admission")
        if self.stream is not None:
            with torch.cuda.stream(self.stream):
                self.check_link_health()
                self.storage.reclaim_completed()
        else:
            self.check_link_health()
            self.storage.reclaim_completed()
        ticket = self.reserve(
            len(req.origin_input_ids) + req.sampling_params.max_new_tokens
        )
        if ticket is None:
            return False
        self._pending[req] = ticket
        return True

    def cancel_request(self, req: Req) -> None:
        ticket = self._pending.pop(req, None)
        if ticket is not None:
            self.cancel(ticket)

    def bind_request(self, req: Req) -> StorageLease:
        if req in self._bound:
            return self.request_lease(req)
        ticket = self._pending[req]
        self.storage.wait_for_slot(req.kv.req_pool_idx)
        self._generation += 1
        lease = self.bind(ticket, req.kv.req_pool_idx, self._generation)
        del self._pending[req]
        self._bound[req] = lease
        return lease

    def bound_lease(self, req: Req) -> StorageLease | None:
        if req not in self._bound:
            return None
        return self.request_lease(req)

    def request_lease(self, req: Req) -> StorageLease:
        lease = self._bound[req]
        if lease.req_pool_idx != req.kv.req_pool_idx:
            raise RuntimeError("HiSparse request slot changed while bound")
        return lease

    def stage_result(self, lease: StorageLease, expected_rows: int) -> None:
        """Queue the all-layer result before the staging completion event."""
        if self.queued_rows(lease) != expected_rows:
            raise ValueError("Incomplete HiSparse prefill")
        slot = lease.req_pool_idx
        ready = self.success[slot] & (self.ready_rows[slot] == expected_rows)
        self.staged[slot].copy_(ready, non_blocking=True)

    def record_link_fault(self, report: torch.Tensor) -> None:
        """Sticky device status, including during CUDA graph replay."""
        self.link_fault.bitwise_or_((report[6:7] != 0).to(self.link_fault.dtype))

    def check_link_health(self) -> None:
        """Called after the producer has joined the link stream."""
        if self.link_fault.item():
            self._failed = True
            raise RuntimeError("HiSparse link fault, worker must exit")

    def release_request(self, req: Req, events: Sequence[torch.cuda.Event]) -> None:
        """Revoke now and keep the range until the last access completes."""
        if req in self._bound:
            lease = self.request_lease(req)
            self.retire(lease, events)
            del self._bound[req]
        else:
            self.cancel_request(req)

    def bind(
        self, ticket: StorageReservation, slot: int, generation: int
    ) -> StorageLease:
        if ticket not in self._limits:
            raise ValueError("Unknown HiSparse reservation")
        self._check_control_stream()
        lease = self.storage.bind(
            ticket,
            slot,
            generation,
            row_limits=[max(self._limits[ticket], 1)] * len(self.layers),
        )
        self._queued[lease] = 0
        self.errors[slot].fill_(-1)
        self.ready_rows[slot].zero_()
        self.success[slot].fill_(True)
        return lease

    def retire(self, lease: StorageLease, events: Sequence[torch.cuda.Event]) -> bool:
        """Retain the slot, tail and storage until the last consumers finish."""
        self._check_control_stream()
        if not self.storage.retire(lease, events):
            return False
        self.success[lease.req_pool_idx].fill_(False)
        del self._queued[lease]
        del self._limits[lease.reservation]
        return True

    def queued_rows(self, lease: StorageLease) -> int:
        """Host-side append cursor. Never use this as evidence of completion."""
        if self._failed:
            raise RuntimeError("HiSparse backup failed, close the link")
        if lease not in self._queued:
            raise ValueError("Inactive HiSparse lease")
        return self._queued[lease]

    def append(self, lease: StorageLease, start: int, slots: torch.Tensor) -> None:
        """Append a contiguous prefix extension, ignoring already queued rows."""
        cursor = self.queued_rows(lease)
        if type(start) is not int or not 0 <= start <= cursor:
            raise ValueError("Gap in HiSparse backup")
        if (
            slots.ndim != 1
            or slots.dtype not in (torch.int32, torch.int64)
            or slots.device != self.device
        ):
            raise ValueError("Expected a device vector of HiSparse slot indices")
        end = start + slots.numel()
        if end > self._limits[lease.reservation]:
            raise ValueError("Backup exceeds reserved row limit")
        if end <= cursor:
            return
        self._check_control_stream()
        pending = slots[cursor - start :].contiguous()
        try:
            for layer in self.layers:
                self._append_layer(lease, layer, cursor, pending)
            slot = lease.req_pool_idx
            self.ready_rows[slot].masked_fill_(self.success[slot], end)
        except Exception:
            # A synchronous launch error can leave earlier layers in flight.
            self._failed = True
            self.success[lease.req_pool_idx].fill_(False)
            raise
        self._queued[lease] = end

    def _append_layer(
        self,
        lease: StorageLease,
        layer: HiSparseLayerLayout,
        start: int,
        slots: torch.Tensor,
    ) -> None:
        from sglang.kernels.ops.kvcache.hisparse_storage import (
            pack_hisparse_rows,
            publish_hisparse_rows,
        )

        rt = self.runtime
        index = layer.pool_layer
        run = lease.reservation.layers[index]
        slot = lease.req_pool_idx
        ok = self.success[slot : slot + 1]
        group = max(1, 4096 // layer.row_bytes)
        span = layer.required_blocks(1)
        window = rt.capacity // span * group
        tail = self.tails[index]
        while slots.numel():
            offset = start % group
            n = min(slots.numel(), window - offset)
            end = start + n
            sealed, remainder = divmod(offset + n, group)
            pages = sealed * span
            if offset:
                rt.pages[0].copy_(tail[slot])
            positions = torch.arange(offset, offset + n, device=self.device)
            packed = ok.clone()
            pack_hisparse_rows(
                layer.segments,
                rt.pages,
                slots[:n].view(1, -1),
                (positions // group * span).view(1, -1),
                ((positions % group) * layer.row_bytes).int().view(1, -1),
                rt.count.fill_(n),
                self._one,
                packed,
                row_bytes=layer.row_bytes,
            )
            if remainder:
                tail[slot].copy_(rt.pages[pages])
            accepted = packed
            report = None
            if pages:
                base = run.base_block + (start // group) * span
                torch.arange(base, base + pages, out=rt.blocks[:pages])
                rt.count.fill_(pages)
                enabled = rt.enabled.clone()
                rt.enabled.mul_(packed)
                rt.submit_write()
                report = rt.complete()
                self.record_link_fault(report)
                completed = (
                    packed
                    & (report[:1] == 1)
                    & (report[7:] == pages)
                    & (report[6:7] == 0)
                )
                accepted = torch.empty_like(ok)
                publish_hisparse_rows(
                    *self.storage.mapping.layer_args(index),
                    rt.blocks.new_full((1,), slot),
                    rt.blocks.new_full((1,), lease.generation),
                    self._one,
                    rt.blocks.new_full((1,), start - offset),
                    rt.blocks.new_full((1,), end - remainder),
                    completed,
                    accepted,
                )
                rt.enabled.copy_(enabled)
            failed = ok & ~accepted
            error = self.errors[slot]
            error[:1].masked_fill_(failed, index)
            if report is not None:
                torch.where(failed, report, error[1:], out=error[1:])
            ok.logical_and_(accepted)
            start = end
            slots = slots[n:]
