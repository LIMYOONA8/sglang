#!/usr/bin/env bash
set -eu
exec python -B "$(dirname "$0")/run_pr1_gpu.py" "$@"
