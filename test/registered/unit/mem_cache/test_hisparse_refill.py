"""Recycling one request slot must invalidate the whole refill before scatter."""

import sys

import pytest
import torch

from sglang.srt.mem_cache.hisparse import backend
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class _RowStore:
    def __init__(self):
        self.generations = torch.tensor([1, 0, 2])
        self.rows = torch.arange(2 * 3 * 8).view(2, 3, 8)

    def stage(
        self,
        *,
        pool_layer,
        req_pool_indices,
        generations,
        num_real_reqs,
        miss_rows,
        miss_count,
        success,
    ):
        self.staged = torch.empty_like(miss_rows)
        for i in range(int(num_real_reqs[0])):
            req = req_pool_indices[i]
            if generations[i] != self.generations[req]:
                continue
            n = miss_count[i]
            self.staged[i, :n] = self.rows[pool_layer, req, miss_rows[i, :n]]
            success[i] = True

    def scatter(self, *, pool_layer, device_buffers, miss_dst, miss_count):
        for i, n in enumerate(miss_count):
            device_buffers[0][miss_dst[i, :n]] = self.staged[i, :n]


def _plan_one_miss(
    *, plan, top_k, req_pool_indices, num_real_reqs, device_buffer_locs, **kwargs
):
    # Model the JIT boundary with a single victim per real request.
    n = int(num_real_reqs[0])
    plan.miss_count.zero_()
    plan.miss_count[:n] = 1
    plan.miss_rows[:n, 0] = top_k[:n, 0]
    plan.miss_dst[:n, 0] = device_buffer_locs[req_pool_indices[:n], 0]
    plan.top_k_device_locs.fill_(-1)
    plan.top_k_device_locs[:n, 0] = plan.miss_dst[:n, 0]


def _commit_one_miss(
    *, plan, success, req_pool_indices, num_real_reqs, device_buffer_tokens, **kwargs
):
    for i in range(int(num_real_reqs[0])):
        if success[i]:
            device_buffer_tokens[req_pool_indices[i], 0] = plan.miss_rows[i, 0]


def test_refill_rejects_stale_generation_before_overwriting_any_slot(monkeypatch):
    monkeypatch.setattr(backend, "plan_hisparse_swap_in", _plan_one_miss)
    monkeypatch.setattr(backend, "commit_hisparse_swap_in", _commit_one_miss)
    store = _RowStore()
    tokens = torch.full((2, 3, 5), -1, dtype=torch.int32)
    locs = torch.arange(30, dtype=torch.int32).view_as(tokens)
    kv = torch.full((30,), -1)
    real = torch.tensor([2], dtype=torch.int32)
    refill = backend.HiSparseRefill(
        backend=store,
        output=torch.empty((3, 4), dtype=torch.int32),
        device_buffer_tokens=tokens,
        device_buffer_locs=locs,
        lru_slots=torch.zeros((2, 3, 4), dtype=torch.int16),
        num_real_reqs=real,
        block_size=256,
    )
    refill.start_request(0)
    refill.start_request(2)
    refill.start_request(2)
    indices = torch.tensor([2, 0, -1], dtype=torch.int32)
    selection = torch.tensor([[4], [5], [-1]], dtype=torch.int32)

    def run():
        return refill.swap_in(
            pool_layer=1,
            device_buffers=(kv,),
            req_pool_indices=indices,
            seq_lens=torch.tensor([8, 8, 0]),
            top_k=selection,
        )

    assert run().tolist() == [[25], [15], [-1]]
    assert kv[[25, 15]].tolist() == [44, 29]
    assert tokens[1, :, 0].tolist() == [5, -1, 4]
    before = kv.clone(), tokens.clone()

    # The first row is still readable. The second now names a different owner.
    refill.start_request(2)
    indices[:2] = torch.tensor([0, 2])
    selection[:2] = 6
    with pytest.raises(RuntimeError, match="HiSparse KV refill failed"):
        run()
    assert torch.equal(kv, before[0])
    assert torch.equal(tokens, before[1])

    real.fill_(1)
    assert run().tolist() == [[15], [-1], [-1]]
    assert kv[[25, 15]].tolist() == [44, 30]
    assert tokens[1, :, 0].tolist() == [6, -1, 4]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
