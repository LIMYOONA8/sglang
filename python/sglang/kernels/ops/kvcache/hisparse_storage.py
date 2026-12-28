"""CUDA address translation for HiSparse block storage."""

from __future__ import annotations

from typing import TYPE_CHECKING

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
        ],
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
