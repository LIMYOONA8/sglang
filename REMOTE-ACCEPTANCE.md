# Remote hardware acceptance

Run `run_remote_acceptance.sh` on the inference **host**, not inside Docker. The inference host needs the sibling `sglang`, `hisparse-tools` and pinned `MFlashKV` repositories, Docker image with CUDA, PyTorch, DOCA 3.4 development libraries and RDMA userspace libraries, and SSH access to the storage host. The storage host needs the compiled pinned MFlashKV verbs target. Use a trusted dedicated test environment.

The script runs the PR3 registered GPU suite, builds the native remote batch probe, checks the already-unbound NVMe controller identity, resets only that exclusive target, and opens two fresh RoCE queues. It writes and reads a confirmed range of 513 blocks with eager and CUDA Graph execution. Each mode exercises counts 0, 1, 254, 255, 256, 257, 510, 511, 513 and 1, including multiple queue waves. Read results verify payload bytes and untouched pages; every replay checks status and cumulative SSD submission counts. The script uses SSH for endpoint exchange and only acknowledges the initiator after the target reports a successful connection. On successful completion it stops and unloads the target, leaving the controller unbound for the next test. On failure it stops its own initiator and retains target state for investigation.

```bash
S2_HOST=root@storage-host \
S2_ROOT=/path/to/workspace \
SSD_BDF=0000:00:00.0 SSD_SERIAL=approved_serial \
FIRST_BLOCK=4096 CONFIRM_RANGE=4096:513 \
GPU=0 HCA=mlx5_bond_0 GID=3 IMAGE=hisparse-doca:3.4 \
bash hisparse-tools/run_remote_acceptance.sh
```

Replace the example host, path, BDF and serial with the verified exclusive controller. The command overwrites 513 4 KiB blocks starting at FIRST_BLOCK. Reserve that range for this test, and ensure no other initiators use the target. If the controller is still attached to the native NVMe driver, the script stops before takeover. It does not unbind an online device or alter network configuration. To skip the already-completed PR3 registered suites, set `RUN_PR3=0`.

Results are private under `hisparse-tools/results/remote-*`. The endpoint files contain access keys and should not be attached to public reports; share the logs and JUnit XML only. This is native MFlashKV remote hardware acceptance plus current PR3 GPU suites. PR3 currently implements Local transport; the Remote service and model-level correctness/performance tests require further integration.
