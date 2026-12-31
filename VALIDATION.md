# HiSparse Direct 验证归档 · 2026-12-29

本表为当前验收入口。旧 TODO 中的 d79dc6d6、ab912b99、临时设备断言和旧 refill 原型仅供追溯，不计入本轮。PR1、PR2 的通过记录仅覆盖对应文件树。PR3 已推送 GitHub 4ffee295 / GitLab 38b20b2e，文件树 c4266641；待实机验证，不能用 PR2 的报告替代。具体步骤见 [H20 验证手册](PR3-H20.md)。结果目录是用户提供的容器路径，未假定原始文件已复制到本机。

## 已有证据

| 范围 | 版本和环境 | 已完成 | 证据 |
|---|---|---|---|
| PR1 | GitHub aeca3248 / GitLab 12353394，4090，Torch 2.11 cu130 | 43 通过、8 个平台跳过，新增 9 项全过。全仓 hooks 通过。B32 全命中复测 Eager +2.120%、Graph +1.942%，参数对照未复现原差值，未确认原因 | [完整记录](PR1-RTX4090-validation.md)、validation-20261228-101919-795243、args-20261228-160749-412191 |
| PR1 离线 | 早期 H20 环境，无 GPU 执行 | CPU、PP、NVRTC sm90/90a、NVCC 链接及导出 | 不能替代 H20 运行与性能数据 |
| PR2 | GitHub 34cc978c / GitLab 1875bc6b，树 e2e8b0e2 | CPU 28、4090 GPU Mock 18、真实 CUDA 捕获配模拟链路 7、Local JIT 及 /dev/null 拒绝 1。共 54 项，无实盘 | [验收记录](PR2-review-sync.md)、capture-20261229-030737-091050、local-20261229-032756-868428 |
| PR3 | feat/hisparse-direct-backend，本地 T09-C Full Decode Graph 初版 | CPU 37 项、单线程存储模拟、替代 Plan/Commit 和流的调度模拟、ModelRunner 初始化及整批/混合失败结果处理模拟 | [开发记录](PR3.md)、check_pr3_backup.py。无 GPU 与 NVMe 结论 |
| PR3 审查 | 同一工作区 | R1 多 KV Head 校验绕过、R2 sticky fault 后继续提交和准入、R3 全命中请求被短读连带拒绝均已本地复现。R4 显存预算缺失按源码公式估算 | [源码审查](PR3-review.md)、review_pr3.py、pr3-source-review.log |
| PR3 R1–R4 修复 | 2026-12-31 本地工作区 | 38 CPU 通过，R1/R2/R3 反例转为通过回归，R4 固定预算单测通过；真实 GPU 和完整 sizing 启动待测 | [修复记录](PR3-review.md)、pr3-review-fixed.log |

## RTX 4090 单卡即可，无需空盘

| 编号 | 工作 | 验收条件 |
|---|---|---|
| A1 | PR3 重跑 PR1 test_hisparse.py 及 PR2 存储测试 | 新增逻辑用例无跳过，Host 标签、位置、LRU、字节与 Graph 一致。按用例名核对平台跳过 |
| A2 | T07 写入 5 项、staging 及 PP 层映射 | 增量与跨窗口、压缩行、尾组封存、失败不发布、FIFO、取消、重用槽等待最后事件 |
| A3 | T08 读取 6 项 | 512/584/1152/4097 B、Token/Block、跨流、换代、越界、短读、容量超限、失败不改热槽和元数据，全命中零读 |
| A4 | T09 配置及生命周期 | 缺省 Host 回归、拒绝非法组合、test_direct_init_omits_host_history、test_hisparse_partial_decode_retires_only_failed_row、test_direct_decode_graph_replays_padded_batches_and_failures。核对零读捕获、变批、重排、padding、短读、故障恢复、真实双流及关闭 |
| A5 | PR1 Host 与 PR3 Mock 性能 | 独占空闲 GPU，交替 AB/BA、P50/P95/P99，分拆 Plan、去重、Unpack、Commit、事件等待和显存峰值。异常再 profiling。不能由 Mock 推算 SSD 时延 |
| A6 | 工具、格式与可选 JIT | CPU 回归、改动文件 pre-commit、Linux 全仓 hooks、记录 CI 耗时。probe_pr2_capture.py 和 probe_pr2_local.py 固定 PR2，后者需源码，无需 SSD |

PR3 同步到 GitLab 并在 Linux 拉取对应分支后，可在容器执行下列无盘回归。只针对当前 checkout。先确认 git status 和源码路径，沿用已有 GPU 镜像与依赖。日志、XML 保存在同级工具目录。

~~~bash
cd /workspace
set -eo pipefail
export CUDA_VISIBLE_DEVICES=0 PYTHONPATH="/workspace/sglang/python${PYTHONPATH:+:$PYTHONPATH}"
out="/workspace/hisparse-tools/results/pr3-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$out"
cd sglang
git rev-parse HEAD 'HEAD^{tree}' | tee "$out/version.txt"
git status --short | tee -a "$out/version.txt"
/usr/local/bin/python -B -m pytest -ra -p no:cacheprovider --junitxml="$out/tests.xml" \
  test/registered/unit/mem_cache/test_hisparse_*.py \
  test/registered/unit/mem_cache/test_mflashkv_runtime.py \
  test/registered/kernels/ops/kvcache/test_hisparse*.py \
  test/registered/unit/managers/test_hisparse_*.py \
  test/registered/unit/managers/test_batch_result_processor_hidden_states.py 2>&1 | tee "$out/tests.log"
~~~

## H20 目标机验收

| 编号 | 需要的环境 | 待验收 |
|---|---|---|
| H1 | H20 空闲显存，无 SSD | 重跑 A1–A5，核对 sm90 实际 JIT、Host 基线、显存与并发上限。H20 忙时仅离线编译 |
| H2 | H20 + 已初始化 Exclusive HBM target | [先 QUERY](PR2-HARDWARE.md)，确认 GPU UUID、NSID、LBA、队深、QID、专用范围、helper 状态。QUERY 不证明可以覆盖数据 |
| H3 | H20 + 独占 SSD 与明确可销毁块范围 | 按硬件手册验证 PR2 读写、守卫块、跨 wave、空批、非默认流、Graph 变长、四种行布局、资源回收和 events.jsonl。单独记录超时与恢复，模拟错误不能替代 |
| H4 | H20 + 专用盘 + PR3 服务 | T09 后验证真实 Prefill → Decode → Attention → 采样，取消、抢占、容量不足、代次复用、单 QID 排序、失败不输出、关闭重启。每次重新使用已领取的 Exclusive QID 前按运维流程重置 target |
| H5 | H20 + 专用盘 + 可部署模型 | 同权重、请求、采样参数和种子对照 Host。按可用布局分别测，记录 token、logits 误差、长上下文、并发、吞吐、TTFT、ITL、TPOT、P95/P99、HBM、CPU、PCIe、IOPS、读放大和资源净变化。命中率 0/25/50/75/90/100%，至少三轮 |

H2–H5 由目标硬件条件决定。4090 的无盘验证不包含实际 HBM target。禁止在业务盘、未授权范围上运行写测试。AMD/HIP 另需 ROCm 机器，两种 NVIDIA 卡均不能验收。每项归档保留提交、树、工具版本、设备、环境、命令、跳过原因、原始日志和结论。

## 对照设计稿 §9 的验收索引

下列编号是验收目标。上面的 pytest 命令覆盖已有注册单测，不能替代尚未实现的场景、基准或真实推理。

| 设计编号 | 4090 / CPU | H20 补验 |
|---|---|---|
| UT01–02 | A2/A4 分配、边界、代次、异常回滚 | H3 非零 first_block 仅加一次 |
| UT03–04 | A1/A3 布局、保护字节、短序列、最新行、重复选择、Host 逐步对照 | H1/H3 同布局实测 |
| UT05–06 | A3 全命中、唯一页、多目标 | H3/H4 双向实盘、零批、跨 wave |
| UT07 | A2/A3 组长 G−1、G、G+1，压缩边界与首次 Decode 跳过 | H4 连续跨组，每组只成功写一次 |
| UT08–09 | A2/A4 预留后失败、热池不足、盘满、在途取消和快速复用 | H4 资源计数回到基线 |
| UT10 | A3/A4 单页失败、多页部分成功、NotCompleted、超时与迟到报告模拟 | H3/H4 受控故障恢复、不发布错误 token、不死等 |
| UT11–12 | A3/A4/A5 Graph 热身、padding、重排、交错、同逻辑行隔离和 trace | H4/H5 捕获与预热不发实盘命令，无逐 miss 回 CPU 或新增逐层主机同步 |
| UT13–14 | A1/A6 原生投机、共享索引、无驱动依赖、非法配置。非 CUDA 缺省路径另用 CPU 环境 | H1/H4 原生模型回归，PD 只验证原生 Host 及 Direct 拒绝 |

H5 先建立 Host 自重复误差，至少一个长输入超过热集并实测有 SSD Reads。结合 pinned 分配统计、RSS 曲线、GPU trace 和 HBM 槽类型核对无 Host 历史中转。对照容量内 HBM、Host、Direct，禁止用 SkipIO 作为精度基准。可行性矩阵先跑输入 4K/16K/32K、输出 128/512、并发 1/4；再扩展至输入 64K/128K、输出 1024、并发 8/16/32/64、热集 2K/4K/8K/16K。Graph 开关分开记录，未支持和超出资源的组合说明原因。H3 持续性能另测顺序和随机读写、队深边界及温度，硬件脚本默认样本只作冒烟。
