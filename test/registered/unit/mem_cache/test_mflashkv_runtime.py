"""CPU-only tests of the optional MFlashKV link lifecycle."""

import errno
import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.srt.mem_cache.hisparse import runtime
from sglang.srt.mem_cache.hisparse.runtime import MFlashKVConfig, MFlashKVRuntime
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def test_storage_selection_is_explicit_and_preserves_attention_options():
    assert MFlashKVConfig.from_storage({}) is None
    assert MFlashKVConfig.from_storage({"storage": {"backend": "host"}}) is None
    storage = dict(
        backend="mflashkv", source_dir="src", qid=1, first_block=0, block_count=4
    )
    extra = {"storage": storage.copy(), "backend": "flashattention"}
    config = MFlashKVConfig.from_storage(extra)
    assert config.block_count == 4 and config.first_block == 0
    assert extra == {"storage": storage, "backend": "flashattention"}
    for invalid in (
        None,
        {},
        {"backend": "mflashkv"},
        {"backend": "host", "qid": 1},
        dict(storage, backend="unknown"),
        dict(storage, block_count="4"),
        dict(storage, first_block=True),
        dict(storage, block_counts=4),
    ):
        with pytest.raises(ValueError):
            MFlashKVConfig.from_storage({"storage": invalid})
    for key in ("ssd", "refill_backend"):
        with pytest.raises(ValueError, match="Conflicting"):
            MFlashKVConfig.from_storage({"storage": storage, key: {}})


def test_local_range_must_be_explicit_and_fit_signed_block_ids():
    # A zero length would give the native link the rest of the namespace.
    limit = 2**63
    spec = dict(source_dir="src", qid=1, first_block=limit - 2)
    config = MFlashKVConfig(**spec, block_count=2)
    assert config.first_block + config.block_count - 1 == limit - 1
    for count in (0, -1, True, 1.5, 3):
        with pytest.raises(ValueError):
            MFlashKVConfig(**spec, block_count=count)


@pytest.fixture
def link(monkeypatch):
    native = Mock()
    for op in (native.open_link, native.submit, native.finish, native.close_link):
        op.return_value = 0
    monkeypatch.setitem(
        sys.modules,
        "sglang.kernels.ops.kvcache.mflashkv",
        SimpleNamespace(load_mflashkv_module=lambda _: native),
    )
    monkeypatch.setattr(runtime, "sys", SimpleNamespace(platform="linux"))
    stream = Mock(device=torch.device("cpu"))
    monkeypatch.setattr(torch.version, "cuda", "12.9")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: stream)
    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: stream)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "device", nullcontext)
    monkeypatch.setattr(torch.cuda, "stream", nullcontext)
    config = MFlashKVConfig(source_dir="src", qid=1, first_block=2, block_count=4)
    return MFlashKVRuntime(config, capacity=3), native


def test_local_workspace_and_startup_cleanup(link, monkeypatch):
    from sglang.srt.mem_cache.hisparse import backup
    from sglang.srt.mem_cache.hisparse.storage import HiSparseLayerLayout

    rt, native = link
    pool = SimpleNamespace(layer_num=2)
    layers = tuple(
        HiSparseLayerLayout(i, (torch.empty((1, 8, w), dtype=torch.uint8),))
        for i, w in enumerate((584, 4097))
    )
    monkeypatch.setattr(backup, "describe_hisparse_pool", lambda _: layers)
    open_local = backup.HiSparseBackup.open_local
    with pytest.raises(ValueError, match="geometry"):
        open_local(rt.config, pool, 2, 4, 4)
    native.open_link.assert_not_called()
    session = open_local(rt.config, pool, 2, 4, 1)
    assert session.runtime.capacity == 16
    assert session.tails[0].shape == (2, 4096) and session.tails[1] is None
    session.runtime.close()
    native.close_link.assert_called_once()
    with pytest.raises(ValueError):
        open_local(rt.config, pool, 2, 0, 1)
    assert native.open_link.call_count == 1
    monkeypatch.setattr(
        backup, "HiSparseStorageAllocator", Mock(side_effect=MemoryError)
    )
    with pytest.raises(MemoryError):
        open_local(rt.config, pool, 2, 4, 1)
    assert native.close_link.call_count == 2


def test_submission_order_and_close_retry(link, monkeypatch):
    rt, native = link
    with pytest.raises(RuntimeError, match="not ready"):
        rt.submit_read()
    rt.open()
    assert rt.pages.shape == (3, 4096)
    with pytest.raises(RuntimeError, match="No outstanding"):
        rt.complete()
    rt.submit_write()
    assert native.submit.call_args.args[1] is True
    with pytest.raises(RuntimeError, match="not ready"):
        rt.submit_read()
    with monkeypatch.context() as patch:
        patch.setattr(torch.cuda, "current_stream", object)
        with pytest.raises(RuntimeError, match="opening CUDA stream"):
            rt.complete()
    assert rt.complete().shape == (8,)
    rt.submit_read()
    assert native.submit.call_args.args[1] is False
    native.close_link.side_effect = [-errno.EBUSY, 0]
    with pytest.raises(OSError):
        rt.close()
    assert native.finish.call_count == 2
    assert rt.pages.shape == (3, 4096)
    rt.close()
    rt.close()
    assert native.close_link.call_count == 2
    with pytest.raises(RuntimeError, match="reopened"):
        rt.open()


def test_capture_rejects_open_and_close(link, monkeypatch):
    rt, native = link
    with monkeypatch.context() as patch:
        patch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        with pytest.raises(RuntimeError, match="capture"):
            rt.open()
    rt.open()
    with monkeypatch.context() as patch:
        patch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        with pytest.raises(RuntimeError, match="capture"):
            rt.close()
    native.close_link.assert_not_called()
    rt.close()


@pytest.mark.parametrize("submit,finish", [(None, 1), (1, None), (1, 2), (1, 1)])
def test_submission_capture_boundary(link, monkeypatch, submit, finish):
    rt, native = link
    rt.open()
    capture = submit
    monkeypatch.setattr(
        torch.cuda, "is_current_stream_capturing", lambda: capture is not None
    )
    native.capture_id.side_effect = lambda _: capture
    rt.submit_read()
    capture = finish
    if submit == finish:
        rt.complete()
        native.finish.assert_called_once()
    else:
        with pytest.raises(RuntimeError, match="capture"):
            rt.complete()
        native.finish.assert_not_called()
    capture = None
    rt.close()
    # Close can finish an eager submission after capture ends, but cannot
    # execute the finish half of an abandoned graph.
    assert native.finish.call_count == int(submit is None or submit == finish)
    native.close_link.assert_called_once()


@pytest.mark.parametrize("operation", ["open_link", "submit", "finish"])
def test_link_error_requires_cleanup(link, operation):
    rt, native = link
    getattr(native, operation).return_value = -errno.EIO
    with pytest.raises(OSError) as exc:
        rt.open()
        rt.submit_read()
        rt.complete()
    assert exc.value.errno == errno.EIO
    with pytest.raises(RuntimeError, match="not ready"):
        rt.submit_read()
    rt.close()
    native.close_link.assert_called_once()


def test_owner_death_is_terminal(link):
    rt, native = link
    rt.open()
    native.close_link.return_value = -errno.EOWNERDEAD
    for _ in range(2):
        with pytest.raises(RuntimeError, match="worker must exit"):
            rt.close()
    native.close_link.assert_called_once()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
