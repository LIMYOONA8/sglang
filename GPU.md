# 双 RTX 4090 验证 HiSparse

在 Linux 下使用已有的 SGLang CUDA 开发环境。需要可用的 NVIDIA 驱动、CUDA 版 PyTorch、Triton、SGLang 对应版本的 JIT 编译依赖、pytest、Git 和 tar。确保两张卡空闲、容器允许锁页内存。测试使用合成 KV，不访问裸盘，不需要模型权重和 MFlashKV 源码。

将 run_pr1_gpu.sh、run_pr1_gpu.py、benchmark_pr1.py、compare_pr1.py 放在 sglang 同级的 hisparse-tools 目录。从共同父目录执行。已有仓库包含下述提交时可跳过 clone。

~~~bash
git clone --branch feat/hisparse-storage-mflashkv --single-branch --depth 6 https://github.com/LIMYOONA8/sglang.git sglang
bash hisparse-tools/run_pr1_gpu.sh --gpus 0,1 --dry-run
bash hisparse-tools/run_pr1_gpu.sh --gpus 0,1 --smoke
bash hisparse-tools/run_pr1_gpu.sh --gpus 0,1
~~~

已有浅仓库缺少提交时可执行 git -C sglang fetch --depth 6 origin feat/hisparse-storage-mflashkv。若分支有新提交，请相应增加 depth。可用 --repo 指定其他路径。索引相对于当前 CUDA_VISIBLE_DEVICES。只测 PR1 可加 --pr1-only。--dry-run 只展示计划。

## 执行范围

- 通过 git archive 提取 ee08a3c5、d79dc6d6、420625cc 的 python 和 test 快照到工具目录下的临时目录，按提交隔离 JIT 缓存。工作分支保持不变。
- 每卡 PR1 需要 38 项通过，含 4 个逻辑规划用例。另有 8 项 ROCm 专用测试跳过。默认额外跑一次 PR2 CPU 24 项和每卡 PR2 CUDA 17 项，包括 Mock 与故障注入。pytest 失败或通过数不符时停止。冒烟保留全部正确性用例。
- 正式模式每卡每轮 40 组配对。原生 12 组配置各测 swap 和 copy，沿用原脚本 5 次预热与 5 次调用均值。swap 含元数据复位。增强 Host 采用 8 组代表参数，各跑 eager 和 CUDA Graph。584 B 按 C4 分页寻址。每次先复位再开始计时，最后检查槽位与每个请求首尾 miss 的字节。
- 每卡每轮另测 32 组 PR1 独有的 Plan 和 Commit。Commit 使用预生成计划，所有请求成功。两者只测元数据，不搬运 KV。表内行宽用于标识配套输入。
- 默认 --rounds 5 --warmup 50 --samples 200。后两项仅影响增强测试。冒烟为 1 轮、3 次预热、10 次采样和缩减矩阵。两卡串行，同卡相邻比较两个版本，按轮次和卡号交替先后。首次运行需等待 JIT 编译。

## 结果解读

查看 results 下本次时间目录的 report.md 和 summary.csv。run.json 记录参数与版本，samples.jsonl 保存原始时间和设备信息，XML 记录正确性测试。有 nvidia-smi 时 devices.log 记录每个计时子进程启动前的设备状态。重新汇总可用 python hisparse-tools/compare_pr1.py 结果目录。

每张卡、每组参数、每一轮分别计算 100 × (PR1 中位耗时 / 基线中位耗时 − 1)，最终取各轮变化中位数。正数表示变慢。CSV 同时列出每轮变化的最小值和最大值。增强项的 P50/P95/P99 汇总同卡同配置全部事件样本，原生项只记录各轮均值的中位数。GB/s 为根据构造的 miss 数估算的有效载荷带宽。短算子的 CUDA Event 间隔可能含 CPU 提交等待。

建议将超过 1%、3%、5% 的变化分别标记为 inspect、investigate、flag，作为复测优先级。冒烟或不足三轮统一标记 recheck。阈值由本工具选定，不能据此断言上游验收通过。优先复测两卡同方向且跨轮稳定的变化。真实服务吞吐、H20 上的性能和 SSD 读写需要分别验证。
