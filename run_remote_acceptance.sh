#!/usr/bin/env bash
# Run from the inference host with the sibling source checkouts and Docker image.
set -euo pipefail
umask 077
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(dirname "$here")"
S2_HOST="${S2_HOST:?set SSH destination for the exclusive storage host}"
S2_ROOT="${S2_ROOT:?set storage host workspace path}"
IMAGE="${IMAGE:-hisparse-doca:3.4}"
GPU="${GPU:-0}"
HCA="${HCA:-mlx5_bond_0}"
GID="${GID:-3}"
SSD_BDF="${SSD_BDF:?set approved NVMe controller PCI address}"
SSD_SERIAL="${SSD_SERIAL:?set approved NVMe controller serial}"
FIRST_BLOCK="${FIRST_BLOCK:?set approved test start in units of 4 KiB}"
[[ "$FIRST_BLOCK" =~ ^[0-9]+$ && "${CONFIRM_RANGE:-}" == "$FIRST_BLOCK:513" ]] || {
    echo "Confirm the disposable 513-block range with CONFIRM_RANGE=$FIRST_BLOCK:513" >&2; exit 2;
}
[[ "$S2_ROOT" =~ ^/[a-zA-Z0-9_./-]+$ && "$HCA" =~ ^[a-zA-Z0-9_]+$ && "$GID" =~ ^[0-9]+$ && "$SSD_BDF" =~ ^[0-9a-fA-F:.]+$ && "$SSD_SERIAL" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
expected=c4266641d0f9b05ba0df8134898899da8275cfdc
test "$(git -C "$root/sglang" rev-parse 'HEAD^{tree}')" = "$expected"
test "$(git -C "$root/MFlashKV" rev-parse 'HEAD^{tree}')" = d722bebda6b4af2637964f0f3395e4ac21b2d0b8
test -z "$(git -C "$root/MFlashKV" status --porcelain --untracked-files=no)"
docker image inspect "$IMAGE" >/dev/null
test -d /dev/infiniband
stamp="$(date +%Y%m%d-%H%M%S)-$$"
out="$here/results/remote-$stamp"
remote_dir="$S2_ROOT/remote-batch-$stamp"
container_out="/workspace/hisparse-tools/results/remote-$stamp"
mkdir -p "$out/write" "$out/read"
echo "Results: $out"
docker_opts=(--rm --gpus "device=$GPU" --network host --device=/dev/infiniband
    --ulimit memlock=-1:-1 --cap-add IPC_LOCK --cap-add SYS_ADMIN --cap-add SYS_RAWIO
    -v "$root:/workspace" -w /workspace)

if [[ "${RUN_PR3:-1}" == 1 ]]; then
    docker run "${docker_opts[@]}" "$IMAGE" bash hisparse-tools/run_pr3_validation.sh gpu 2>&1 | tee "$out/pr3-gpu.log"
fi
docker run "${docker_opts[@]}" "$IMAGE" bash -c '
    set -e
    make -C MFlashKV -j cuda ARCH=sm_90 DEPTH=256
    g++ -std=c++17 -O2 -Wall -Wextra -DMFLASHKV_IO_DEPTH=256 \
        -I MFlashKV/include -I MFlashKV/examples/cuda -I /usr/local/cuda/include \
        hisparse-tools/probe_remote_batch.cc MFlashKV/build/cuda/sm_90/d256/libmflashkv_cuda.a \
        -L/usr/local/cuda/lib64 -L/usr/local/cuda/lib64/stubs -Wl,-rpath,/usr/local/cuda/lib64 \
        -L/opt/mellanox/doca/lib/x86_64-linux-gnu -Wl,-rpath,/opt/mellanox/doca/lib/x86_64-linux-gnu \
        -lcuda -ldoca_verbs -ldoca_common -libverbs -lmlx5 -lcudart -o "$1/probe_remote_batch"
' _ "$container_out" 2>&1 | tee "$out/build.log"

# One SSH connection enables password authentication without storing credentials.
ssh_dir="$(mktemp -d)"
socket="$ssh_dir/control"
container_name=""
cleanup() {
    if [[ -n "$container_name" ]]; then docker stop "$container_name" >/dev/null 2>&1 || true; fi
    ssh -S "$socket" -O exit "$S2_HOST" >/dev/null 2>&1 || true
    rmdir "$ssh_dir" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT TERM
ssh -M -S "$socket" -o ControlPersist=10m -fN "$S2_HOST"
remote() { ssh -S "$socket" "$S2_HOST" "$@"; }
copy_from() { scp -o "ControlPath=$socket" "$S2_HOST:$1" "$2"; }
copy_to() { scp -o "ControlPath=$socket" "$1" "$S2_HOST:$2"; }

# Only reset the explicitly identified already-exclusive test controller.
# This script deliberately refuses a disk still bound to its native driver.
remote bash -s -- "$S2_ROOT" "$remote_dir" "$SSD_BDF" "$SSD_SERIAL" "$HCA" "$GID" <<'REMOTE' 2>&1 | tee "$out/target-prepare.log"
set -euo pipefail
umask 077
root=$1 run=$2 bdf=$3 serial=$4 hca=$5 gid=$6
cd "$root/MFlashKV"
test "$(git rev-parse 'HEAD^{tree}')" = d722bebda6b4af2637964f0f3395e4ac21b2d0b8
test -z "$(git status --porcelain --untracked-files=no)"
test -e "target/mflashkv_target.ko"
test -e "/sys/bus/pci/devices/$bdf"
test ! -L "/sys/bus/pci/devices/$bdf/driver"
test "$(cat "/sys/bus/pci/devices/$bdf/driver_override")" = mflashkv_target
if [[ -d /sys/module/mflashkv_target ]]; then
    test "$(cat /sys/module/mflashkv_target/parameters/bdfs)" = "$bdf"
    test "$(cat /sys/module/mflashkv_target/parameters/serials)" = "$serial"
    target/target_ctl stop 0
    rmmod mflashkv_target
fi
insmod target/mflashkv_target.ko bdfs="$bdf" serials="$serial" hca="$hca" gid_index="$gid" queue_count=2 queue_depth=256
mkdir -p "$run/write" "$run/read"
target/target_ctl prepare 0 1 "$run/write/target.bin"
target/target_ctl prepare 0 2 "$run/read/target.bin"
REMOTE

for mode in write read; do
    qid=1
    [[ "$mode" == write ]] || qid=2
    copy_from "$remote_dir/$mode/target.bin" "$out/$mode/target.bin"
    fifo="$out/$mode/ack"
    mkfifo "$fifo"
    exec 9<>"$fifo"
    container_name="hisparse-remote-$stamp-$mode"
    log="$out/$mode.log"
    docker run -i --name "$container_name" "${docker_opts[@]}" "$IMAGE" \
        "$container_out/probe_remote_batch" "$mode" "$container_out/$mode" 0 "$HCA" "$GID" \
        "$FIRST_BLOCK" "$CONFIRM_RANGE" <"$fifo" >"$log" 2>&1 &
    pid=$!
    ready=0
    for ((attempt=0; attempt<90; attempt++)); do
        if grep -q 'Connect the new peer' "$log" 2>/dev/null; then ready=1; break; fi
        if ! kill -0 "$pid" 2>/dev/null; then break; fi
        sleep 1
    done
    if [[ "$ready" != 1 ]]; then cat "$log"; echo "Initiator did not prepare" >&2; exit 1; fi
    copy_to "$out/$mode/peer.bin" "$remote_dir/$mode/peer.bin"
    remote "$S2_ROOT/MFlashKV/target/target_ctl" connect 0 "$qid" "$remote_dir/$mode/peer.bin" | tee "$out/$mode-connect.log"
    grep -q 'state=2.*registered_mrs=5.*setup_wrs=5' "$out/$mode-connect.log"
    printf '\n' >&9
    if ! wait "$pid"; then cat "$log"; exit 1; fi
    exec 9>&-
    container_name=""
    cat "$log"
    grep -q "PASS $mode all 20 batch cases" "$log"
done

# Leave the controller offline and ready for an explicitly authorized next test.
remote bash -s -- "$S2_ROOT" <<'REMOTE' 2>&1 | tee "$out/target-stop.log"
set -e
cd "$1/MFlashKV"
target/target_ctl stop 0
rmmod mflashkv_target
REMOTE
echo "PASS native Remote batch acceptance: $out"
echo "PR3 Remote model service integration is pending. The SSD remains unbound."
