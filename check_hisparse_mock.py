"""CPU-only cross-check of the GPU test store. Replaces JIT and Triton locally."""

import importlib.util
import sys
from unittest.mock import patch

from check_hisparse_refill import REPO, stub
import torch


def scatter(dst, rows, src):
    selected = rows > 0
    assert rows[selected].unique().numel() == selected.sum()
    dst[rows[selected]] = src[selected]


def plan(
    *,
    top_k,
    sparse_block_size,
    req_pool_indices,
    num_real_reqs,
    plan,
    device_buffer_locs,
    device_buffer_tokens,
    lru_slots,
    seq_lens,
    **kwargs,
):
    plan.miss_count.zero_()
    plan.top_k_device_locs.fill_(-1)
    plan.miss_rows.fill_(-1000)
    plan.miss_dst.fill_(-1000)
    for i in range(int(num_real_reqs[0])):
        r = int(req_pool_indices[i])
        tags = device_buffer_tokens[r, :-1].tolist()
        lru = lru_slots[r].tolist()
        b = sparse_block_size
        rows = [v * b + j for v in top_k[i].tolist() for j in range(b)]
        touched = [s for s in lru if tags[s] in rows]
        available = [s for s in lru if s not in touched]
        victims = []
        for j, row in enumerate(rows):
            if row == int(seq_lens[i]) - 1:
                slot = len(tags)
            elif row in tags:
                slot = tags.index(row)
            else:
                slot = available.pop(0)
                k = len(victims)
                plan.miss_rows[i, k] = row
                plan.miss_slots[i, k] = slot
                plan.miss_dst[i, k] = device_buffer_locs[r, slot]
                victims.append(slot)
            plan.top_k_device_locs[i, j] = device_buffer_locs[r, slot]
        plan.miss_count[i] = len(victims)
        plan.next_lru[i] = torch.tensor(available + victims + touched)


def commit(
    *, plan, req_pool_indices, num_real_reqs, success, device_buffer_tokens, lru_slots
):
    for i in range(int(num_real_reqs[0])):
        if not success[i]:
            continue
        r = int(req_pool_indices[i])
        for j in range(int(plan.miss_count[i])):
            device_buffer_tokens[r, plan.miss_slots[i, j]] = plan.miss_rows[i, j]
        lru_slots[r].copy_(plan.next_lru[i])


def copy_row(dst, src, d, s, paged):
    if not paged:
        dst[d].copy_(src[s])
        return
    dp, di = divmod(d, 64)
    sp, si = divmod(s, 64)
    for base, size in ((0, 576), (64 * 576, 8)):
        dst[dp, base + di * size : base + (di + 1) * size].copy_(
            src[sp, base + si * size : base + (si + 1) * size]
        )


def check_layout(case):
    for layer in [1, 0]:
        snapshot = [buf.clone() for buf in case.buffers]
        for req, destinations in enumerate(((8, 6), (63, 64))):
            for logical, d in zip((4, 5), destinations):
                s = int(case.host_locs[req, logical])
                for buf, host in zip(snapshot, case.host):
                    copy_row(buf[layer], host[layer], d, s, case.layout == "paged")
        assert case.run(layer).tolist() == [[4, 3, 63, 64], [9, 7, 8, 6], [-1] * 4]
        assert case.tokens[layer].tolist() == [[0, 1, 4, 5, -1]] * 2
        assert case.lru[layer].tolist() == [[2, 3, 0, 1]] * 2
        for actual, expected in zip(case.buffers, snapshot):
            assert torch.equal(actual, expected)
    case.real.fill_(1)
    case.ids[:2] = torch.tensor([0, 1])
    case.store.readable.zero_()
    assert case.run(0).tolist() == [[9, 7, 8, 6], [-1] * 4, [-1] * 4]
    case.real.zero_()
    assert case.run(0).eq(-1).all()
    for actual, expected in zip(case.buffers, snapshot):
        assert torch.equal(actual, expected)
    if case.layout == "paged":
        case.store.readable.fill_(True)
        case.real.fill_(1)
        case.top_k[0, 2] = 6
        assert case.run(0).tolist() == [[9, 7, 8, 6], [-1] * 4, [-1] * 4]
        copy_row(snapshot[0][0], case.host[0][0], 8, int(case.host_locs[0, 6]), True)
        assert torch.equal(case.buffers[0], snapshot[0])


def main():
    if sys.platform == "win32":
        for name in ("resource", "fcntl", "sglang.srt.utils.triton_utils"):
            stub(name)
    stub("sglang.kernels.ops.kvcache.copy_pages", scatter_rows=scatter)
    from sglang.srt.mem_cache.hisparse import backend

    path = REPO / "test/registered/mem_cache/test_hisparse_refill_gpu.py"
    spec = importlib.util.spec_from_file_location("hisparse_gpu_test", path)
    tests = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tests)
    build = tests._Case
    with (
        patch.object(backend, "plan_hisparse_swap_in", plan),
        patch.object(backend, "commit_hisparse_swap_in", commit),
        patch.object(tests, "_Case", lambda layout: build(layout, device="cpu")),
    ):
        for layout in ("linear", "split", "paged"):
            check_layout(tests._Case(layout))
            print(f"CPU byte oracle passed: {layout}")
        for fault in ("read", "generation"):
            tests.test_failed_refill_preserves_both_requests_and_previous_layer(fault)
            print(f"CPU rollback check passed: {fault}")

        scatter_staged = tests._TensorStore.scatter

        def overwrite_on_failure(store, **kwargs):
            if kwargs["pool_layer"] == 1:
                # Simulate a backend publishing one staged sibling despite failure.
                kwargs["miss_count"][0] = 1
            scatter_staged(store, **kwargs)

        with patch.object(tests._TensorStore, "scatter", overwrite_on_failure):
            try:
                tests.test_failed_refill_preserves_both_requests_and_previous_layer(
                    "read"
                )
            except AssertionError:
                print("Negative control passed: detected illegal sibling overwrite")
            else:
                raise AssertionError("Fault test failed to detect a corrupt sibling")


if __name__ == "__main__":
    main()
