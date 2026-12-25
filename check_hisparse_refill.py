"""Local CPU checks only. No CUDA kernels, real host pools or SSD access."""

import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

TOOLS = Path(__file__).resolve().parent
os.environ["CUDA_VISIBLE_DEVICES"] = ""
REPO = Path(os.environ.get("HISPARSE_REPO", TOOLS.parent / "sglang")).resolve()
sys.path.insert(0, str(REPO / "python"))
if sys.platform == "win32":
    sys.path.insert(1, str(TOOLS / ".deps"))
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(TOOLS / ".torch-cache"))
os.environ.setdefault("SGLANG_CACHE_DIR", str(TOOLS / ".sglang-cache"))

import pytest
import torch


def stub(name, **attrs):
    module = ModuleType(name)
    vars(module).update(attrs)
    sys.modules[name] = module


class Allocator:
    compress_ratio = 1

    def __init__(self):
        self.k = torch.full((2, 20), -1)
        self.v = self.k.clone()
        self.pool = SimpleNamespace(
            index_kpool=1,
            kv_cache_dim=1,
            page_size=1,
            layer_num=2,
            start_layer=10,
            end_layer=12,
            size=20,
            host_capacity_tokens=None,
            get_device_pool_infos=lambda: [SimpleNamespace(buffer_info=None)],
            translate_loc_from_full_to_compressed=lambda x: x,
            kv_buffer=self.k,
            layer_router=SimpleNamespace(read=self.read),
        )

    def read(self, layer):
        assert layer == 27
        return SimpleNamespace(
            route=SimpleNamespace(index=0),
            key=lambda: self.k[0],
            value=lambda: self.v[0],
        )

    def get_kvcache(self):
        return self.pool

    get_hisparse_kvcache = get_kvcache

    def configure_spec_scratch(self, *args, **kwargs):
        pass

    def alloc_device_buffer(self, indices, size):
        return indices[:size]


class Rows:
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
        n = int(num_real_reqs[0])
        assert generations[:n].tolist() == [1] * n
        assert miss_rows.is_contiguous()
        self.rows = miss_rows + 100 * pool_layer
        success[:n] = True

    def scatter(self, *, pool_layer, device_buffers, miss_dst, miss_count):
        for i, n in enumerate(miss_count):
            for j, buf in enumerate(device_buffers):
                buf[miss_dst[i, :n]] = self.rows[i, :n] + 1000 * j


def plan(
    *,
    top_k,
    sparse_block_size,
    req_pool_indices,
    num_real_reqs,
    device_buffer_locs,
    plan,
    **kwargs,
):
    n = int(num_real_reqs[0])
    b = sparse_block_size
    width = top_k.shape[1] * b
    for field in plan[1:]:
        assert field.is_contiguous()
    plan.miss_count.zero_()
    plan.miss_count[:n] = width
    plan.miss_rows[:n] = (top_k[:n, :, None] * b + torch.arange(b)).flatten(1)
    plan.miss_dst[:n] = device_buffer_locs[req_pool_indices[:n], :width]
    plan.top_k_device_locs.fill_(-1)
    plan.top_k_device_locs[:n] = plan.miss_dst[:n]


def commit(
    *, plan, req_pool_indices, num_real_reqs, success, device_buffer_tokens, **kwargs
):
    for i in range(int(num_real_reqs[0])):
        if success[i]:
            n = plan.miss_count[i]
            device_buffer_tokens[req_pool_indices[i], :n] = plan.miss_rows[i, :n]


def run_coordinator():
    from sglang.srt.mem_cache.hisparse import backend

    stub(
        "sglang.srt.configs.model_config",
        dsa_layer_skips_topk=None,
        dsa_shared_kv_providers=None,
        is_deepseek_dsa=None,
    )
    stub("sglang.srt.managers.req", Req=object)
    stub(
        "sglang.srt.managers.scheduler_components.request_list",
        IndexedReqList=lambda *a, **kw: [],
        ListKind=SimpleNamespace(HISPARSE_STAGING=0),
        ReqList=list,
        move=None,
    )
    stub(
        "sglang.srt.mem_cache.allocator.hisparse",
        HiSparseTokenToKVPoolAllocator=Allocator,
        DeepSeekV4HiSparseTokenToKVPoolAllocator=type("Compressed", (), {}),
    )
    stub(
        "sglang.srt.mem_cache.memory_pool",
        HybridLinearKVPool=type("Hybrid", (), {}),
        KVCache=object,
        MiniMaxSparseKVPool=type("Split", (), {}),
        ReqToTokenPool=object,
    )
    stub("sglang.srt.mem_cache.memory_pool_host", DeepSeekV4PagedHostPool=None)
    stub("sglang.srt.mem_cache.pool_host.mha", HiSparseMHATokenToKVPoolHost=None)
    stub(
        "sglang.srt.mem_cache.pool_host.mla",
        MLATokenToKVPoolHost=lambda **kw: SimpleNamespace(
            token_stride_size=8, kv_buffer=torch.zeros((2, 20))
        ),
    )
    from sglang.srt.managers import hisparse_coordinator as hc

    alloc = Allocator()
    kwargs = dict(
        req_to_token_pool=SimpleNamespace(
            req_to_token=torch.arange(30).view(3, 10), row_width=10
        ),
        token_to_kv_pool_allocator=alloc,
        top_k=4,
        device_buffer_size=4,
        device="cpu",
        tp_group=None,
    )
    with (
        patch.object(hc, "device_module", SimpleNamespace(Stream=object, Event=object)),
        patch.object(torch.distributed, "get_world_size", return_value=1),
    ):
        native = hc.HiSparseCoordinator(**kwargs)
        c = hc.HiSparseCoordinator(**kwargs, refill_backend=Rows())
        for extra in [
            dict(num_draft_tokens=2),
            dict(shared_index_layers=[False, True]),
        ]:
            with pytest.raises(ValueError):
                hc.HiSparseCoordinator(**kwargs, refill_backend=Rows(), **extra)
    assert native._refill is None
    for slot in [0, 1]:
        c.alloc_device_buffer(
            SimpleNamespace(kv=SimpleNamespace(req_pool_idx=slot, kv_allocated_len=8))
        )
    ids = torch.tensor([1, 0, -99])
    lengths = torch.tensor([9, 9, 0])
    topk = torch.tensor([[4, 6], [6, 4], [-1, -1]], dtype=torch.int32)
    with patch.object(
        hc,
        "load_cache_to_device_buffer_mla",
        lambda **kw: kw["top_k_device_locs"].fill_(37),
    ):
        assert native.swap_in_selected_pages(ids, lengths, topk, 11).eq(37).all()
    c.mem_pool_host = None
    c.req_to_host_pool = None
    c.num_real_reqs.fill_(2)
    with (
        patch.object(backend, "plan_hisparse_swap_in", plan),
        patch.object(backend, "commit_hisparse_swap_in", commit),
    ):
        result = c.swap_in_selected_pages(ids, lengths, topk, 11)
        assert result.tolist() == [[10, 11], [0, 1], [-1, -1]]
        assert alloc.k[1, [10, 11, 0, 1]].tolist() == [104, 106, 106, 104]
        assert c.req_device_buffer_tokens[1, 0, :2].tolist() == [6, 4]
        block = c.swap_in_selected_blocks(ids, lengths, topk // 2, 27, 2)
        assert block.data_ptr() == result.data_ptr()
        assert block.tolist() == [[10, 11, 12, 13], [0, 1, 2, 3], [-1] * 4]
        assert alloc.k[0, :4].tolist() == [6, 7, 4, 5]
        assert alloc.v[0, :4].tolist() == [1006, 1007, 1004, 1005]
        assert c.req_device_buffer_tokens[0, 1, :4].tolist() == [4, 5, 6, 7]
        assert alloc.v[1].eq(-1).all()
        with pytest.raises(ValueError):
            c.swap_in_selected_blocks(ids, lengths, topk, 27, 3)
        with pytest.raises(ValueError):
            c.swap_in_selected_pages(ids, lengths, topk[:, None], 11)
        c.num_real_reqs.zero_()
        assert c.swap_in_selected_pages(ids, lengths, topk, 11).eq(-1).all()
        empty = c.swap_in_selected_pages(ids[:0], lengths[:0], topk[:0], 11)
        assert empty.shape == (0, 2)
    print("Coordinator CPU smoke passed (stub pools, streams, planner and commit).")


if __name__ == "__main__":
    if sys.platform == "win32":
        for name in ("resource", "fcntl", "sglang.srt.utils.triton_utils"):
            stub(name)
    code = pytest.main(
        [
            "-p",
            "no:cacheprovider",
            "-q",
            str(REPO / "test/registered/unit/mem_cache/test_hisparse_refill.py"),
        ]
    )
    if code:
        raise SystemExit(code)
    run_coordinator()
