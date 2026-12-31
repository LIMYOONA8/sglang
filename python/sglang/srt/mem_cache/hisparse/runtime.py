from __future__ import annotations

import errno
import os
import sys
from enum import Enum, auto

import msgspec
import torch


class MFlashKVConfig(
    msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True
):
    """One exclusive local queue and an explicit range of 4 KiB blocks."""

    source_dir: str
    first_block: int
    block_count: int
    qid: int
    index: int = 0
    target_device: str = "/dev/mflashkv_target"
    timeout_ns: int = 5_000_000_000

    @classmethod
    def from_storage(cls, extra: dict) -> MFlashKVConfig | None:
        """Parse only the storage namespace. The attention backend is separate."""
        if "storage" not in extra:
            return None
        storage = extra["storage"]
        if not isinstance(storage, dict):
            raise ValueError("HiSparse storage must be an object")
        if storage == {"backend": "host"}:
            return None
        options = storage.copy()
        if options.pop("backend", None) != "mflashkv":
            raise ValueError("Expected HiSparse storage backend host or mflashkv")
        if "ssd" in extra or "refill_backend" in extra:
            raise ValueError("Conflicting HiSparse storage backends")
        return msgspec.convert(options, type=cls, strict=True)

    def __post_init__(self) -> None:
        if (
            not self.source_dir
            or not self.target_device
            or "\x00" in self.target_device
        ):
            raise ValueError("MFlashKV requires a source directory and target device")
        fields = (
            self.first_block,
            self.block_count,
            self.qid,
            self.index,
            self.timeout_ns,
        )
        if any(type(value) is not int for value in fields):
            raise ValueError("MFlashKV range, queue and timeout must be integers")
        if self.first_block < 0 or not 0 < self.block_count < 2**63:
            raise ValueError("Invalid MFlashKV block range")
        if self.first_block + self.block_count > 2**63:
            raise ValueError("MFlashKV block range exceeds signed 64-bit addressing")
        if not 0 < self.timeout_ns < 2**63:
            raise ValueError("Invalid MFlashKV timeout")
        if not 0 <= self.index < 8 or not 1 <= self.qid <= 160:
            raise ValueError("Invalid MFlashKV target index or queue ID")


class _State(Enum):
    NEW = auto()
    READY = auto()
    SUBMITTED = auto()
    FAILED = auto()
    EXIT_REQUIRED = auto()
    CLOSED = auto()


class MFlashKVRuntime:
    """Single-owner Local HBM link. Call open and close outside graph capture.

    Fill blocks[:count] with relative block IDs and pages[:count] for writes.
    Leave enabled at 1 or clear it on device to suppress a failed operation.
    Queue submit, complete and all consumers on the opening stream. Do not
    mutate the workspace between submit and complete. Capture both in the same
    graph or neither. Discard incomplete captures without replay and retire all
    graphs before close. The Local transport uses GPU addresses with lkey 0.
    """

    def __init__(self, config: MFlashKVConfig, capacity: int) -> None:
        if type(capacity) is not int or not 0 < capacity < 2**31:
            raise ValueError("Invalid MFlashKV batch capacity")
        self.config = config
        self.capacity = capacity
        self._state = _State.NEW

    def _check(self, operation: str, rc: int) -> None:
        if rc == -errno.EOWNERDEAD:
            self._state = _State.EXIT_REQUIRED
            raise RuntimeError(f"MFlashKV {operation} failed, worker must exit")
        if rc:
            raise OSError(-rc, f"MFlashKV {operation} failed: {os.strerror(-rc)}")

    def open(self) -> None:
        if self._state != _State.NEW:
            raise RuntimeError("MFlashKV runtime cannot be reopened")
        if (
            sys.platform != "linux"
            or not torch.version.cuda
            or not torch.cuda.is_available()
        ):
            raise RuntimeError("MFlashKV Local requires Linux and CUDA")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Open MFlashKV before graph capture")

        from sglang.kernels.ops.kvcache.mflashkv import load_mflashkv_module

        spec = self.config
        self._module = load_mflashkv_module(spec.source_dir)
        self._stream = torch.cuda.current_stream()
        device = self._stream.device
        n = self.capacity
        self.blocks = torch.empty(n, dtype=torch.int64, device=device)
        self.count = torch.zeros(1, dtype=torch.int32, device=device)
        self.enabled = torch.ones_like(self.count)
        self.pages = torch.empty((n, 4096), dtype=torch.uint8, device=device)
        # Native IoRequest, IoStatus, IoBatch. The binding checks size and alignment.
        self._requests = self.pages.new_empty((n, 24))
        self._results = self.pages.new_empty((n, 64))
        self._batch = self.pages.new_empty(40)
        self._issued = torch.empty_like(self.count)
        self._report = self.blocks.new_empty(8)
        self._link = self._module.make_link()
        self._state = _State.FAILED
        try:
            rc = self._module.open_link(
                self._link,
                device.index,
                spec.target_device,
                spec.index,
                spec.qid,
                spec.first_block,
                spec.block_count,
                spec.timeout_ns,
            )
            self._check("open", rc)
        except BaseException:
            if self._state != _State.EXIT_REQUIRED:
                self.close()
            raise
        self._state = _State.READY

    def check_stream(self) -> None:
        """Check ownership before sharing staging buffers with a caller."""
        if torch.cuda.current_stream() != self._stream:
            raise RuntimeError("MFlashKV requires the opening CUDA stream")

    def _capture_id(self) -> int | None:
        if torch.cuda.is_current_stream_capturing():
            return self._module.capture_id(self._link)
        return None

    def _submit(self, *, write: bool) -> None:
        if self._state != _State.READY:
            raise RuntimeError("MFlashKV link is not ready for submission")
        self.check_stream()
        self._submission_capture = self._capture_id()
        self._state = _State.FAILED
        rc = self._module.submit(
            self._link,
            write,
            self.blocks,
            self.count,
            self.enabled,
            self.pages,
            self._requests,
            self._results,
            self._batch,
            self._issued,
            self._report,
        )
        self._check("submit", rc)
        self._state = _State.SUBMITTED

    def submit_read(self) -> None:
        self._submit(write=False)

    def submit_write(self) -> None:
        self._submit(write=True)

    def complete(self) -> torch.Tensor:
        """Enqueue completion and return the device report until the next submit.

        Fields are success, first failing index, relative block, IoCode, NVMe
        SCT, SC, link fault and accepted count (-1 for a rejected batch).
        Only success == 1 permits publishing writes or consuming read pages.
        """
        if self._state != _State.SUBMITTED:
            raise RuntimeError("No outstanding MFlashKV submission")
        self.check_stream()
        if self._submission_capture != self._capture_id():
            raise RuntimeError("MFlashKV submit and complete must share a CUDA capture")
        self._state = _State.FAILED
        rc = self._module.finish(self._link, self._batch, self._report)
        self._check("finish", rc)
        self._state = _State.READY
        return self._report

    def close(self) -> None:
        if self._state in (_State.NEW, _State.CLOSED):
            self._state = _State.CLOSED
            return
        if self._state == _State.EXIT_REQUIRED:
            raise RuntimeError("MFlashKV worker must exit")
        with torch.cuda.device(self._stream.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Cannot close MFlashKV during graph capture")
            # An abandoned capture never initialized the device batch. Only
            # eager submissions have outstanding work to finish here.
            if self._state == _State.SUBMITTED and self._submission_capture is None:
                with torch.cuda.stream(self._stream):
                    self.complete()
            # close_link synchronizes before releasing mappings. On failure
            # keep both the link and all device buffers alive for a retry.
            self._state = _State.FAILED
            self._check("close", self._module.close_link(self._link))
        self._state = _State.CLOSED
        del self.blocks, self.count, self.enabled, self.pages
        del self._requests, self._results, self._batch, self._issued, self._report
        del self._link
