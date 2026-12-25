from __future__ import annotations

from typing import Protocol

import torch

from sglang.kernels.ops.kvcache.hisparse import (
    HiSparseSwapPlan,
    commit_hisparse_swap_in,
    plan_hisparse_swap_in,
)


class HiSparseRefillBackend(Protocol):
    """Stage logical rows, then publish them on the caller's current stream.

    A backend using side streams must join them before returning. The staging
    storage and plan are reused by the next layer. Neither operation may read
    device counts on the CPU or retain a reference to an in-flight plan.
    """

    def stage(
        self,
        *,
        pool_layer: int,
        req_pool_indices: torch.Tensor,
        generations: torch.Tensor,
        num_real_reqs: torch.Tensor,
        miss_rows: torch.Tensor,
        miss_count: torch.Tensor,
        success: torch.Tensor,
    ) -> None:
        """Read into private storage without touching live KV.

        Set success[i] only after validating the request slot, generation and
        all reads for real row i, including rows with zero misses. Leave padding
        untouched. Only miss_rows[i, :miss_count[i]] is defined.
        """
        ...

    def scatter(
        self,
        *,
        pool_layer: int,
        device_buffers: tuple[torch.Tensor, ...],
        miss_dst: torch.Tensor,
        miss_count: torch.Tensor,
    ) -> None:
        """Copy staged rows to the first miss_count[i] destinations per row.

        Counts are zero for the entire batch if any read failed. No fallible
        storage operations may remain at this point.
        """
        ...


class HiSparseRefill:
    """Single-stream workspace shared by successive single-step swap-ins."""

    def __init__(
        self,
        *,
        backend: HiSparseRefillBackend,
        output: torch.Tensor,
        device_buffer_tokens: torch.Tensor,
        device_buffer_locs: torch.Tensor,
        lru_slots: torch.Tensor,
        num_real_reqs: torch.Tensor,
        block_size: int,
    ) -> None:
        self._backend = backend
        self._output = output
        self._tokens = device_buffer_tokens
        self._locs = device_buffer_locs
        self._lru = lru_slots
        self._num_real_reqs = num_real_reqs
        self._block_size = block_size
        capacity, width = output.shape
        hot_buffer_size = lru_slots.size(2)
        self._rows = torch.arange(capacity, dtype=torch.int32, device=output.device)
        self._slot_generations = output.new_zeros(lru_slots.size(1), dtype=torch.int64)
        self._indices = output.new_empty(capacity, dtype=torch.int64)
        self._generations = output.new_empty(capacity, dtype=torch.int64)
        self._success = output.new_empty(capacity, dtype=torch.bool)
        self._batch_success = output.new_empty((), dtype=torch.bool)
        self._miss_rows = output.new_empty(capacity * width, dtype=torch.int64)
        self._miss_dst = output.new_empty(capacity * width)
        self._miss_count = output.new_empty(capacity)
        self._miss_slots = output.new_empty(capacity * width, dtype=torch.int16)
        self._next_lru = output.new_empty(
            (capacity, hot_buffer_size), dtype=torch.int16
        )

    def start_request(self, req_pool_idx: int) -> None:
        # The coordinator waits for the previous owner before recycling a slot.
        self._slot_generations[req_pool_idx].add_(1)

    def _plan_view(self, batch: int, width: int) -> HiSparseSwapPlan:
        if batch > self._output.size(0) or not 0 < width <= self._output.size(1):
            raise ValueError("HiSparse selection exceeds the refill workspace.")
        # Block selection may use less than the maximum width. The JIT kernel
        # accepts strided output locations but requires packed miss arrays.
        size = batch * width
        return HiSparseSwapPlan(
            top_k_device_locs=self._output[:batch, :width],
            miss_rows=self._miss_rows[:size].view(batch, width),
            miss_dst=self._miss_dst[:size].view(batch, width),
            miss_count=self._miss_count[:batch],
            miss_slots=self._miss_slots[:size].view(batch, width),
            next_lru=self._next_lru[:batch],
        )

    def _refill(
        self,
        *,
        plan: HiSparseSwapPlan,
        pool_layer: int,
        device_buffers: tuple[torch.Tensor, ...],
        req_pool_indices: torch.Tensor,
    ) -> torch.Tensor:
        batch = req_pool_indices.size(0)
        success = self._success[:batch]
        indices = self._indices[:batch]
        generations = self._generations[:batch]
        # Padding has no valid request index and must not veto a real batch.
        torch.ge(self._rows[:batch], self._num_real_reqs, out=success)
        indices.copy_(req_pool_indices).masked_fill_(success, 0)
        torch.index_select(self._slot_generations, 0, indices, out=generations)
        self._backend.stage(
            pool_layer=pool_layer,
            req_pool_indices=req_pool_indices,
            generations=generations,
            num_real_reqs=self._num_real_reqs,
            miss_rows=plan.miss_rows,
            miss_count=plan.miss_count,
            success=success,
        )
        # Gate both scatter and metadata publication before either can modify
        # the hot set. A failed sibling must not leave a partially updated batch.
        torch.all(success, dim=0, out=self._batch_success)
        success.copy_(self._batch_success)
        plan.miss_count.mul_(success)
        self._backend.scatter(
            pool_layer=pool_layer,
            device_buffers=device_buffers,
            miss_dst=plan.miss_dst,
            miss_count=plan.miss_count,
        )
        return success

    def swap_in(
        self,
        *,
        pool_layer: int,
        device_buffers: tuple[torch.Tensor, ...],
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        top_k: torch.Tensor,
        sparse_block_size: int = 1,
    ) -> torch.Tensor:
        if top_k.ndim != 2:
            raise ValueError("HiSparse refill requires single-step selection.")
        if not 0 <= pool_layer < self._tokens.size(0):
            raise IndexError(f"Invalid HiSparse pool layer {pool_layer}")
        plan = self._plan_view(
            req_pool_indices.size(0), top_k.size(1) * sparse_block_size
        )
        if req_pool_indices.size(0) == 0:
            return plan.top_k_device_locs
        tokens = self._tokens[pool_layer]
        lru = self._lru[pool_layer]
        plan_hisparse_swap_in(
            top_k=top_k,
            device_buffer_tokens=tokens,
            device_buffer_locs=self._locs[pool_layer],
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens,
            lru_slots=lru,
            num_real_reqs=self._num_real_reqs,
            plan=plan,
            sparse_block_size=sparse_block_size,
            block_size=self._block_size,
        )
        success = self._refill(
            plan=plan,
            pool_layer=pool_layer,
            device_buffers=device_buffers,
            req_pool_indices=req_pool_indices,
        )
        commit_hisparse_swap_in(
            plan=plan,
            req_pool_indices=req_pool_indices,
            num_real_reqs=self._num_real_reqs,
            success=success,
            device_buffer_tokens=tokens,
            lru_slots=lru,
        )
        # Attention accepts only locations. Fail closed on the same stream
        # until the caller can propagate recoverable storage errors.
        torch._assert_async(self._batch_success, "HiSparse KV refill failed")
        return plan.top_k_device_locs
