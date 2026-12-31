# HiSparse PR1 一键验证

在已有 Linux SGLang CUDA 开发环境中运行。需要 Python 3.12、CUDA 版 PyTorch、Triton、匹配的 SGLang JIT 依赖、pytest、Git、tar、C++20 编译器、NVRTC、nvcc、nm 和 Ninja。容器允许锁页内存。默认只用当前可见的第 0 张卡，使用合成 KV，不访问裸盘，不需要模型权重或 MFlashKV 源码。

已有内网两个仓库时，在宿主机共同父目录更新一次。源码仓库即使检出 PR2 也无需切换分支。已有的单分支浅克隆需要显式获取 PR1 修复提交及基线。

~~~bash
git -C sglang fetch --depth 4 origin feat/hisparse-kernel-plan
# 使用 --with-pr2 时一并获取包含 PR1 最终修复的存储分支
git -C sglang fetch --depth 8 origin feat/hisparse-storage-mflashkv
git -C hisparse-tools pull --ff-only origin tools/hisparse-pr1-gpu
~~~

在容器挂载的共同父目录运行一条命令。现有 Python 环境需能导入 meteorjson 等依赖。

~~~bash
python3 -B hisparse-tools/validate_pr1.py --install-missing
~~~

脚本只读取已固定的 Git 提交，先核对完整目录树。原始历史 ee08a3c5 → aeca3248 对应内网 864c73d2 → 12353394。工具与源码放在同级目录。两个历史都存在时可加 --internal 指定内网。

| 选项 | 用途 |
|---|---|
| 默认 | 无卡检查、单卡完整正确性、六轮配对性能与报告 |
| --install-missing | 先检查 meteorjson 版本与导入，仅在缺失或不兼容时用当前解释器的 pip 安装 meteorjson>=3.13.0,<4 的二进制包到工具目录 .deps 下。使用容器配置的 pip 源，无需 sudo。后续运行可复用 |
| --offline | 只做无卡检查，Windows 开发机用本地 Zig 和 .deps，跳过 Linux NVCC 链接 |
| --smoke | 完整正确性与缩小的单轮性能矩阵 |
| --recheck | 完整正确性与 B=64 定向复测，AB/BA 交替 10 轮，每轮预热 200 次、采样 1000 次 |
| --recheck-all-hit | B=32、H=4096、K=2048、0% miss、512 B、1024 线程，仅测 Host Eager 和 Graph，同样 10 轮，输出逐轮结果和分位数 |
| --with-pr2 | 额外测试同步后的 PR2（本地 34cc978c 或内网 1875bc6b），含 PR1 最终修复，运行 28 项 CPU 和 18 项 GPU 存储测试 |
| --gpus 0,1 | 对当前可见的两张空闲卡串行执行 |
| --strict-style | 缺少任一格式工具时失败。默认缺少工具会标为 SKIP，已安装工具报错均停止 |
| --dry-run | 只核验版本和打印任务计划 |

脚本不修改当前检出、安装依赖或调整 GPU 时钟。非零退出码表示验证中断，具体查看本轮日志。无卡结果不能代替 GPU 执行。原 run_pr1_gpu.py 保留为底层性能入口。

刚完成全量验证且源码未变时，可用 python3 -B hisparse-tools/run_pr1_gpu.py --pr1-only --gpus 0 --recheck-all-hit 跳过无卡检查。保留完整 PR1 CUDA 正确性与两项定向计时。输出在 results/时间目录。

## 执行范围

- git archive 提取源码快照，隔离缓存。检查差异、Ruff、isort、clang-format、codespell，运行验证工具自测，再从候选源码提取设备函数和区间校验，做正反向串行 CPU 模拟。NVRTC 为 sm_89 和 sm_90a 各编译 10 项。Linux 下另用 NVCC 链接 sm_90a 封装并核对导出符号。
- 每卡 PR1 预期 43 项通过，含 9 个必过逻辑用例。另有 8 项 ROCm 专用测试跳过。可选 PR2 CPU 28 项和每卡 PR2 CUDA 18 项，包括 Plan → Mock → Commit 回放与故障注入。pytest 失败或通过数不符时停止。
- 正式模式每卡每轮 40 组配对。原生 12 组配置各测 swap 和 copy，沿用原脚本 5 次预热与 5 次调用均值。swap 含元数据复位。增强 Host 采用 8 组代表参数，各跑 eager 和 CUDA Graph。584 B 按 C4 分页寻址。每次先复位再开始计时，最后检查槽位与每个请求首尾 miss 的字节。
- 每卡每轮另测 32 组 PR1 独有的 Plan 和 Commit。Commit 使用预生成计划，所有请求成功。两者只测元数据，不搬运 KV。表内行宽用于标识配套输入。
- 正式运行 6 轮，增强测试预热 50 次、采样 200 次。冒烟为 1 轮、3 次预热、10 次采样和缩减矩阵。两卡串行，同卡相邻比较两个版本，按轮次和卡号交替先后。首次运行需等待 JIT 编译。

## 结果解读

查看 results/validation-时间 下的 report.md 和 validation.log。gpu/summary.csv 汇总分位数、AB/BA 配对变化和变慢轮数。gpu/run.json 记录参数与版本，gpu/samples.jsonl 保存原始时间和设备信息，XML 记录正确性测试。有 nvidia-smi 时 gpu/devices.log 记录每个计时子进程启动前的设备状态。重新汇总可用 python3 hisparse-tools/compare_pr1.py 结果目录/gpu。

每张卡、每组参数、每一轮分别计算 100 × (PR1 中位耗时 / 基线中位耗时 − 1)，最终取各轮变化中位数。正数表示变慢。CSV 同时列出每轮变化的最小值和最大值。增强项的 P50/P95/P99 汇总同卡同配置全部事件样本，原生项只记录各轮均值的中位数。GB/s 为根据构造的 miss 数估算的有效载荷带宽。短算子的 CUDA Event 间隔可能含 CPU 提交等待。

建议将超过 1%、3%、5% 的变化分别标记为 inspect、investigate、flag，作为复测优先级。冒烟或不足三轮统一标记 recheck。阈值由本工具选定，不能据此断言上游验收通过。优先复测两卡同方向且跨轮稳定的变化。真实服务吞吐、H20 上的性能和 SSD 读写需要分别验证。
