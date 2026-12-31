"""Single-layer, device-side HiSparse refill on the page store's owning stream."""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING, Sequence

import torch

if TYPE_CHECKING:
    from sglang.kernels.ops.kvcache.hisparse import HiSparseSwapPlan
    from sglang.srt.mem_cache.hisparse.backup import HiSparseBackup
    from sglang.srt.mem_cache.hisparse.storage import StorageLease


class HiSparseDecodeError(RuntimeError):
    """The forward cannot publish tokens after a failed Direct refill."""


class HiSparseDecode:
    """One reusable plan and one failure mask per serialized decode forward."""

    def __init__(self, output: torch.Tensor, hot_size: int):
        batch, width = output.shape
        self.output = output
        self.rows = output.new_empty(batch * width, dtype=torch.int64)
        self.dst = output.new_empty(batch * width)
        self.slots = output.new_empty(batch * width, dtype=torch.int16)
        self.counts = output.new_empty(batch)
        self.lru = output.new_empty((batch, hot_size), dtype=torch.int16)
        self.identities = self.rows.new_empty((2, batch))
        self.success = output.new_empty(batch, dtype=torch.bool)
        self.errors = self.rows.new_empty((batch, 9))
        self._pending = None
        self.batch_size = 0
        self.failures: tuple[tuple[int, str], ...] = ()

    def prepare(self, leases: Sequence[StorageLease]) -> None:
        """Snapshot identities before a request slot can be recycled."""
        if self.batch_size or self._pending is not None:
            raise RuntimeError("Overlapping HiSparse Direct decode batches")
        if not 0 < len(leases) <= self.output.size(0):
            raise ValueError("Invalid HiSparse Direct batch size")
        ids = [lease.req_pool_idx for lease in leases]
        if len(set(ids)) != len(ids) or not 0 <= min(ids) <= max(
            ids
        ) < self.output.size(0):
            raise ValueError("Invalid HiSparse Direct request slots")
        self._pending = (ids, [lease.generation for lease in leases])

    def cancel(self, lease: StorageLease) -> bool:
        """Invalidate an unlaunched batch containing the retired lease."""
        if self._pending is None:
            return False
        ids, generations = self._pending
        if (lease.req_pool_idx, lease.generation) not in zip(ids, generations):
            return False
        self._pending = None
        return True

    def prepare_capture(self, size: int) -> None:
        """Initialize dummy rows outside capture. No live lease is referenced."""
        if self._pending is not None or self.batch_size:
            raise RuntimeError("Cannot capture HiSparse Direct with a pending batch")
        if not 0 < size <= self.output.size(0):
            raise ValueError("Invalid HiSparse Direct capture size")
        self.identities.fill_(-1)
        self.success.zero_()
        self.errors.fill_(-1)

    @contextmanager
    def capture(self, size: int):
        """Expose static plan shapes during warmup/capture without host reads."""
        if self._pending is not None or self.batch_size:
            raise RuntimeError("Cannot capture HiSparse Direct with a pending batch")
        if not 0 < size <= self.output.size(0):
            raise ValueError("Invalid HiSparse Direct capture size")
        self.batch_size = size
        try:
            yield
        finally:
            self.batch_size = 0

    @contextmanager
    def forward(self, indices: torch.Tensor, *, allow_partial: bool = False):
        if self._pending is None or self.batch_size:
            raise RuntimeError("Missing HiSparse Direct decode identities")
        ids, generations = self._pending
        self._pending = None
        self.failures = ()
        n = len(ids)
        if indices.shape != (n,):
            raise ValueError("Unexpected HiSparse Direct decode batch")
        # A captured bucket may be larger than the current batch. Clear the
        # entire fixed-address workspace so padding cannot reuse an old lease.
        self.identities.fill_(-1)
        self.success.zero_()
        self.errors.fill_(-1)
        self.identities[:, :n].copy_(
            torch.tensor([ids, generations], dtype=torch.int64, device="cpu"),
            non_blocking=True,
        )
        self.success[:n].copy_(indices == self.identities[0, :n])
        # An identity mismatch cannot safely reach the planner: its cache
        # locations belong to a different batch than the attention inputs.
        if not self.success[:n].all().item():
            failed = (~self.success[:n]).nonzero()[0, 0].item()
            raise RuntimeError(
                f"HiSparse Direct batch mismatch for slot {ids[failed]}, "
                f"generation {generations[failed]}"
            )
        self.batch_size = n
        try:
            yield
            # Eager safety barrier before sampling. Never publish logits from
            # a failed refill, even if a later layer had only cache hits.
            if not self.success[:n].all().item():
                failed = (~self.success[:n]).nonzero().flatten().tolist()
                self.failures = tuple(
                    (
                        i,
                        f"HiSparse Direct failed for slot {ids[i]}, generation "
                        f"{generations[i]}, layer and IO report "
                        f"{self.errors[i].tolist()}",
                    )
                    for i in failed
                )
                if not allow_partial or len(failed) == n:
                    raise HiSparseDecodeError(self.failures[0][1])
        finally:
            self.batch_size = 0

    def plan(self, width: int) -> HiSparseSwapPlan:
        from sglang.kernels.ops.kvcache.hisparse import HiSparseSwapPlan

        n = self.batch_size
        if not n or not 0 < width <= self.output.size(1):
            raise ValueError("Invalid HiSparse Direct plan dimensions")
        # Flattened prefixes keep miss descriptors contiguous for variable
        # block selections. Only the final location table may be strided.
        return HiSparseSwapPlan(
            self.output[:n, :width],
            self.rows[: n * width].view(n, width),
            self.dst[: n * width].view(n, width),
            self.counts[:n],
            self.slots[: n * width].view(n, width),
            self.lru[:n],
        )


def _compact_blocks(blocks: torch.Tensor, span: int, runtime, capacity: int):
    """Group adjacent equal first blocks and retain one staging ID per row."""
    first = blocks >= 0
    first[:, 1:] &= blocks[:, 1:] != blocks[:, :-1]
    # Write representatives from the front and unused entries from the back.
    # This permutation avoids both conflicting writes and dynamic-size nonzero.
    flags = first.flatten()
    ranks = flags.cumsum(0)
    positions = torch.where(flags, ranks - 1, flags.numel() - (~flags).cumsum(0))
    compact = torch.empty_like(ranks).scatter_(0, positions, blocks.flatten())
    n = ranks[-1:] * span
    fits = n <= capacity
    runtime.count.copy_(torch.where(fits, n, 0))
    size = min(capacity // span, compact.numel())
    lanes = torch.arange(span, device=blocks.device)
    runtime.blocks[: size * span].view(size, span).copy_(compact[:size, None] + lanes)
    return ((ranks - 1) * span).view_as(blocks), fits


def refill_hisparse_rows(
    backup: HiSparseBackup,
    pool_layer: int,
    req_pool_indices: torch.Tensor,
    generations: torch.Tensor,
    num_real_reqs: torch.Tensor,
    plan: HiSparseSwapPlan,
    *,
    prior_success: torch.Tensor | None = None,
    errors: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return a per-request mask for deferred commit, without changing tags.

    Call with distinct live slots and the generations captured at admission.
    Reserve one staging page per batch entry for layouts with open groups.
    The runtime reports one status for the entire read. Never scatter partial
    results on overflow, a short completion or a link failure.
    """
    from sglang.kernels.ops.kvcache.hisparse_storage import (
        resolve_hisparse_rows,
        unpack_hisparse_rows,
    )

    rt = backup.runtime
    if backup.device.type == "cuda":
        rt.check_stream()
    mapping = backup.storage.mapping.layer_args(pool_layer)
    layer = backup.layers[pool_layer]
    tail = backup.tails[pool_layer]
    batch, width = plan.miss_rows.shape
    capacity = rt.capacity - (batch if tail is not None else 0)
    if not batch or not width or capacity < 0:
        raise ValueError("Invalid HiSparse read workspace")
    device = backup.device
    batch_ids = torch.arange(batch, device=device)
    real = batch_ids < num_real_reqs
    # Clamp only for safe gathers. The resolver checks the original slot IDs
    # and generations even for all-hit and tail-only requests.
    slots = req_pool_indices.long().clamp(0, backup.success.numel() - 1)
    entry = mapping[0][:, pool_layer].index_select(0, slots)
    published = entry[:, 4]
    ready = backup.ready_rows.index_select(0, slots)
    group = max(1, 4096 // layer.row_bytes)
    backed_up = backup.success.index_select(0, slots)
    valid = (
        backed_up
        & (ready >= 0)
        & (ready <= entry[:, 3])
        & (published == ready - ready % group)
        & (plan.miss_count >= 0)
        & (plan.miss_count <= width)
    )
    if prior_success is not None:
        valid &= prior_success
    active = real[:, None] & (
        torch.arange(width, device=device) < plan.miss_count[:, None]
    )
    rows, order = plan.miss_rows.masked_fill(
        ~active, torch.iinfo(torch.int64).max
    ).sort(1)
    valid &= (~active | ((rows >= 0) & (rows < ready[:, None]))).all(1)
    sealed = active & (rows < published[:, None])
    counts = sealed.sum(1, dtype=torch.int32)
    blocks = torch.empty_like(rows)
    offsets = torch.empty_like(rows, dtype=torch.int32)
    ok = torch.empty(batch, device=device, dtype=torch.bool)
    resolve_hisparse_rows(
        *mapping,
        req_pool_indices,
        generations,
        num_real_reqs,
        rows,
        counts,
        blocks,
        offsets,
        ok,
    )
    ok &= ~real | valid
    blocks.masked_fill_(~ok[:, None], -1)
    pages, fits = _compact_blocks(blocks, layer.required_blocks(1), rt, capacity)
    rt.submit_read()
    report = rt.complete()
    backup.record_link_fault(report)
    ok &= ~real | (
        (backup.link_fault == 0)
        & ((counts == 0) | (fits & (report[:1] == 1) & (report[7:] == rt.count)))
    )
    if tail is not None:
        # The suffix is outside the submitted prefix, including on replay.
        torch.index_select(tail, 0, slots, out=rt.pages[capacity:])
        pages = torch.where(sealed, pages, capacity + batch_ids[:, None])
        offsets = torch.where(sealed, offsets, ((rows % group) * layer.row_bytes).int())
    unpack_hisparse_rows(
        layer.segments,
        rt.pages,
        plan.miss_dst.gather(1, order),
        pages,
        offsets,
        plan.miss_count,
        num_real_reqs,
        ok,
        row_bytes=layer.row_bytes,
    )
    if errors is not None:
        failed = real & ~ok & (errors[:, 0] < 0)
        # Preserve an earlier write failure instead of reporting the empty
        # read that followed it. A stale generation cannot claim its successor's
        # error report.
        write_failed = failed & ~backed_up & (entry[:, 2] == generations)
        errors[:, 0].masked_fill_(failed, pool_layer)
        torch.where(failed[:, None], report, errors[:, 1:], out=errors[:, 1:])
        torch.where(
            write_failed[:, None],
            backup.errors.index_select(0, slots),
            errors,
            out=errors,
        )
    return ok
