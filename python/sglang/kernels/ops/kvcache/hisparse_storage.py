"""CUDA address translation and row transfers for HiSparse block storage."""

from __future__ import annotations

from typing import TYPE_CHECKING, Iterable

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _jit_storage_module(index_dtype: torch.dtype) -> Module:
    if index_dtype not in (torch.int32, torch.int64):
        raise ValueError("Expected int32 or int64 HiSparse indices")
    args = make_cpp_args(index_dtype)
    return load_jit(
        "hisparse_storage",
        *args,
        cuda_files=["kvcacheio/hisparse_storage.cuh"],
        cuda_wrappers=[
            ("resolve", f"hisparse_storage::resolve_rows<{args}>"),
            ("publish", f"hisparse_storage::publish_rows<{args}>"),
            ("pack", f"hisparse_storage::transfer_rows<{args}, true>"),
            ("unpack", f"hisparse_storage::transfer_rows<{args}, false>"),
        ],
    )


def _check_segment_ranges(
    segment: torch.Tensor, ranges: Iterable[tuple[int, int]]
) -> None:
    """Check contiguous buffers against a padded [page, slot, byte] view."""
    pages, slots, width = segment.shape
    page_stride, slot_stride, _ = segment.stride()
    base = segment.data_ptr()
    page_bytes = (slots - 1) * slot_stride + width
    limit = base + (pages - 1) * page_stride + page_bytes
    for begin, size in ranges:
        end = begin + size
        if end <= base or begin >= limit:
            continue
        # Find the first page and row ending after begin. A buffer that ends
        # before this row lies entirely in padding.
        page = (
            max(0, (begin - base - page_bytes) // page_stride + 1) if pages > 1 else 0
        )
        first = base + page * page_stride
        slot = max(0, (begin - first - width) // slot_stride + 1) if slots > 1 else 0
        if first + slot * slot_stride < end:
            raise ValueError("HiSparse KV segment and transfer buffers overlap")


def _check_unpack_pair(a: torch.Tensor, b: torch.Tensor) -> None:
    """Check two writable segments, including views into the same padded slab."""
    if a.data_ptr() > b.data_ptr():
        a, b = b, a
    pages, slots, width = a.shape
    end = a.data_ptr() + (pages - 1) * a.stride(0) + (slots - 1) * a.stride(1) + width
    base = b.data_ptr()
    if end <= base:
        return
    # With equal page strides every collision translates back to b's first
    # page. An earlier page of a ends before the corresponding page of b.
    step, stride, _ = b.stride()
    if step == a.stride(0):
        pages = 1
    size = b.size(2)
    if stride == size:
        slots, size = 1, slots * size
    _check_segment_ranges(
        a,
        (
            (base + p * step + s * stride, size)
            for p in range(pages)
            for s in range(slots)
        ),
    )


def _transfer_rows(
    segments: tuple[torch.Tensor, ...],
    pages: torch.Tensor,
    slots: torch.Tensor,
    page_ids: torch.Tensor,
    offsets: torch.Tensor,
    counts: torch.Tensor,
    num_real_reqs: torch.Tensor,
    success: torch.Tensor,
    *,
    row_bytes: int,
    pack: bool,
    initialize: bool,
) -> None:
    if not segments:
        raise ValueError("Expected HiSparse row segments")
    # Validate every segment before launching the first pair. The JIT binding
    # checks the contiguous descriptors against one another.
    buffers = (
        (pages, success)
        if pack
        else (pages, success, slots, page_ids, offsets, counts, num_real_reqs)
    )
    ranges = [(b.data_ptr(), b.nbytes) for b in buffers if b.numel()]
    total = 0
    for i, segment in enumerate(segments):
        if (
            segment.ndim != 3
            or segment.shape[:2] != segments[0].shape[:2]
            or segment.dtype != torch.uint8
            or segment.device != pages.device
            or min(segment.shape) <= 0
            or segment.stride(2) != 1
            or (segment.size(1) > 1 and segment.stride(1) < segment.size(2))
            or (
                segment.size(0) > 1
                and segment.stride(0)
                < (segment.size(1) - 1) * segment.stride(1) + segment.size(2)
            )
        ):
            raise ValueError("Invalid HiSparse row segment")
        _check_segment_ranges(segment, ranges)
        if not pack:
            for previous in segments[:i]:
                _check_unpack_pair(previous, segment)
        total += segment.size(2)
    if type(row_bytes) is not int or row_bytes != total:
        raise ValueError(
            f"HiSparse mapped row width {row_bytes} differs from {total} segment bytes"
        )
    module = _jit_storage_module(slots.dtype)
    transfer = module.pack if pack else module.unpack
    # MLA, split K/V and paged data + scales each need a single copy launch.
    start = 0
    for i in range(0, len(segments), 2):
        first = segments[i]
        second = segments[i + 1] if i + 1 < len(segments) else None
        transfer(
            first,
            second,
            pages,
            slots,
            page_ids,
            offsets,
            counts,
            num_real_reqs,
            success,
            row_bytes,
            start,
            initialize,
        )
        start += first.size(2) + (second.size(2) if second is not None else 0)


def pack_hisparse_rows(
    segments: tuple[torch.Tensor, ...],
    pages: torch.Tensor,
    slots: torch.Tensor,
    page_ids: torch.Tensor,
    offsets: torch.Tensor,
    counts: torch.Tensor,
    num_real_reqs: torch.Tensor,
    success: torch.Tensor,
    *,
    row_bytes: int,
    initialize: bool = True,
) -> None:
    """Pack physical slots into caller-owned uint8 staging pages [N, 4096].

    Pass the same row_bytes used by resolve_hisparse_rows for this layer.
    slots (int32/int64), staging page_ids (int64, not SSD block IDs) and byte
    offsets (int32) are [B, W]. Only counts[b] entries of real requests apply.
    success is the in/out per-request mask. Use distinct destination rows and
    disjoint groups across requests. Each new group must include offset zero,
    which clears its entire span before copying. Use initialize=False to patch
    existing pages without clearing siblings.
    """
    _transfer_rows(
        segments,
        pages,
        slots,
        page_ids,
        offsets,
        counts,
        num_real_reqs,
        success,
        row_bytes=row_bytes,
        pack=True,
        initialize=initialize,
    )


def unpack_hisparse_rows(
    segments: tuple[torch.Tensor, ...],
    pages: torch.Tensor,
    slots: torch.Tensor,
    page_ids: torch.Tensor,
    offsets: torch.Tensor,
    counts: torch.Tensor,
    num_real_reqs: torch.Tensor,
    success: torch.Tensor,
    *,
    row_bytes: int,
) -> None:
    """Scatter staged rows to distinct physical slots, allowing shared sources.

    Same descriptors as pack_hisparse_rows. Pass the combined mapping and I/O
    success mask. A failed request leaves all its destination slots untouched.
    """
    _transfer_rows(
        segments,
        pages,
        slots,
        page_ids,
        offsets,
        counts,
        num_real_reqs,
        success,
        row_bytes=row_bytes,
        pack=False,
        initialize=False,
    )


def resolve_hisparse_rows(
    table: torch.Tensor,
    pool_layer: int,
    row_bytes: int,
    capacity: int,
    req_pool_indices: torch.Tensor,
    generations: torch.Tensor,
    num_real_reqs: torch.Tensor,
    rows: torch.Tensor,
    counts: torch.Tensor,
    blocks: torch.Tensor,
    offsets: torch.Tensor,
    success: torch.Tensor,
    *,
    write: bool = False,
) -> None:
    """Map request-relative rows [B, W] to first blocks and byte offsets.

    Use separate contiguous outputs. Consume only successful prefixes of length
    counts[b]. Padding succeeds with no blocks. A failed row invalidates all
    outputs for its request. Large rows span ceil(row_bytes / 4096) blocks.
    """
    _jit_storage_module(req_pool_indices.dtype).resolve(
        table,
        pool_layer,
        row_bytes,
        capacity,
        req_pool_indices,
        generations,
        num_real_reqs,
        rows,
        counts,
        blocks,
        offsets,
        success,
        write,
    )


def publish_hisparse_rows(
    table: torch.Tensor,
    pool_layer: int,
    row_bytes: int,
    capacity: int,
    req_pool_indices: torch.Tensor,
    generations: torch.Tensor,
    num_real_reqs: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    completed: torch.Tensor,
    success: torch.Tensor,
) -> None:
    """Publish [starts, ends) only after every block of each write completed.

    Use distinct real slots and one writer per slot on the mapping stream.
    Derive the interval from the submitted rows. A successful empty I/O batch
    cannot confirm a nonempty interval. Keep completed and success disjoint.
    The final partial group is allowed only at the logical row limit.
    """
    _jit_storage_module(req_pool_indices.dtype).publish(
        table,
        pool_layer,
        row_bytes,
        capacity,
        req_pool_indices,
        generations,
        num_real_reqs,
        starts,
        ends,
        completed,
        success,
    )
