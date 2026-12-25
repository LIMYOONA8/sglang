# HiSparse PR 1 offline checks for H20

This branch contains development tools only. Clone the two branches side by side in a fresh directory using an existing SGLang development environment. No MFlashKV, storage device, model weights or GPU access is required.

~~~bash
repo=https://github.com/LIMYOONA8/sglang.git
git clone --depth 1 -b feat/hisparse-logical-miss-plan "$repo" sglang
git clone --depth 1 -b tools/hisparse-pr1-no-gpu "$repo" hisparse-tools
CUDA_VISIBLE_DEVICES='' nice -n 10 python -B hisparse-tools/verify_pr1.py all
~~~

The runner checks the PR 1 revision (18179a09) and uses private temporary build directories. It sets MAX_JOBS and common CPU thread limits to one. It never calls a compiled GPU kernel or starts a service. For device isolation use a CUDA development container without GPU device passthrough. CPU, RAM and disk I/O are still used.

- **cpu** runs the registered CPU refill test, a coordinator smoke test and a byte comparison for linear, split and paged layouts. The stand-ins replace the CUDA planner, commit and Triton scatter. The rollback checks include a deliberately corrupted sibling as a negative control.
- **pp** runs the registered CPU layer routing tests using the real SGLang Python dependencies.
- **nvrtc** compiles ten device specializations for both sm_90 and sm_90a using extracted sources and small helper declarations. Requires Python, Git and libnvrtc with matching builtins. For another toolkit location set CUDA_HOME. This check alone does not require PyTorch.
- **nvcc** uses SGLang's JIT wrapper generation and Ninja build to compile and link ten sm_90a variants, then inspects the TVM-FFI exports using nm. It stops before module loading. Requires Linux, a compatible CUDA toolkit and host C++20 compiler, Ninja, binutils, apache-tvm-ffi and SGLang dependencies.
- **all** runs the four checks above. The separate **plan** option checks the wrapper build descriptions with simulated include and link options, without compiling them.

Pass individual checks in place of all to narrow the run. To run from a different directory layout set HISPARSE_REPO to an absolute path to the clean PR 1 checkout. A successful offline run does not cover CUDA execution, real Host copies, stream ordering, graph replay, device assertions or performance.
