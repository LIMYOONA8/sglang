"""Set MFLASHKV_SOURCE_DIR to a trusted checkout to test CUDA Local JIT."""

import errno
import os
import sys

import pytest
import torch

from sglang.srt.mem_cache.hisparse.runtime import MFlashKVConfig, MFlashKVRuntime


def test_local_jit_rejects_non_target():
    source = os.getenv("MFLASHKV_SOURCE_DIR")
    if (
        not source
        or sys.platform != "linux"
        or not torch.version.cuda
        or not torch.cuda.is_available()
    ):
        pytest.skip("Requires MFLASHKV_SOURCE_DIR and Linux CUDA")
    config = MFlashKVConfig(
        source_dir=source,
        qid=1,
        first_block=0,
        block_count=1,
        target_device="/dev/null",
    )
    runtime = MFlashKVRuntime(config, capacity=1)
    try:
        with pytest.raises(OSError) as exc:
            runtime.open()
        assert exc.value.errno == errno.ENOTTY
    finally:
        runtime.close()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
