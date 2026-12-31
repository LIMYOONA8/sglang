#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="${HISPARSE_REPO:-$here/../sglang}"
python_bin="${PYTHON:-}"
if [[ -z "$python_bin" ]]; then
    python_bin="$(command -v python || command -v python3 || true)"
fi
if [[ -z "$python_bin" ]] || ! command -v "$python_bin" >/dev/null 2>&1; then
    echo "Python not found. Activate the CUDA Python environment or set PYTHON=/path/to/python." >&2
    exit 2
fi
mode="${1:-gpu}"
case "$mode" in cpu|gpu) ;; *) echo "Usage: $0 [cpu|gpu]" >&2; exit 2 ;; esac
repo="$(cd "$repo" && pwd)"
expected=c4266641d0f9b05ba0df8134898899da8275cfdc
test "$(git -C "$repo" rev-parse 'HEAD^{tree}')" = "$expected" || {
    echo "Wrong PR3 source tree. Fetch feat/hisparse-direct-backend." >&2; exit 1;
}
test -z "$(git -C "$repo" status --porcelain --untracked-files=no)" || {
    echo "Tracked source has local modifications." >&2; exit 1;
}
out="$here/results/pr3-$mode-$(date +%Y%m%d-%H%M%S)-$$"
mkdir -p "$out"
deps="$("$python_bin" -c 'import sys; print(sys.platform + "-" + sys.implementation.cache_tag)')"
export PYTHONPATH="$repo/python:$here/.deps/$deps:$here/.deps${PYTHONPATH:+:$PYTHONPATH}"
export SGLANG_JIT_CACHE_DIR="$here/.jit/pr3-${expected:0:12}"
export PYTHONDONTWRITEBYTECODE=1
if [[ "$mode" == cpu ]]; then
    export CUDA_VISIBLE_DEVICES=""
else
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
fi
cd "$repo"
{
    git rev-parse HEAD 'HEAD^{tree}'
    echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
    "$python_bin" -B - "$mode" "$repo" <<'PY'
import pathlib
import sys
import torch
import sglang
import meteorjson

assert pathlib.Path(sglang.__file__).resolve().is_relative_to(pathlib.Path(sys.argv[2]) / "python")
print("SGLang:", sglang.__file__)
print("Torch:", torch.__version__, "CUDA:", torch.version.cuda)
if sys.argv[1] == "gpu":
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1, "Expose one idle GPU"
    print(torch.cuda.get_device_properties(0))
PY
    if command -v nvidia-smi >/dev/null && [[ "$mode" == gpu ]]; then nvidia-smi; fi
} 2>&1 | tee "$out/environment.log"
tests=(
    test/registered/unit/mem_cache/test_hisparse_storage.py
    test/registered/unit/mem_cache/test_mflashkv_runtime.py
    test/registered/unit/mem_cache/test_hisparse_pp_layer_ids.py
    test/registered/unit/managers/test_batch_result_processor_hidden_states.py
)
if [[ "$mode" == gpu ]]; then
    tests+=(
        test/registered/kernels/ops/kvcache/test_hisparse.py
        test/registered/kernels/ops/kvcache/test_hisparse_storage_kernel.py
        test/registered/unit/managers/test_hisparse_unit.py
    )
fi
"$python_bin" -B -m pytest -ra -p no:cacheprovider --junitxml="$out/tests.xml" "${tests[@]}" 2>&1 | tee "$out/tests.log"
echo "PASS $out"
