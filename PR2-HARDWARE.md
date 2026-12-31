# HiSparse PR2 · MFlashKV Local 真机验收

在 Linux CUDA 开发容器中使用已经初始化的 Exclusive HBM 目标。需要能访问 /dev/mflashkv_target、目标所属 GPU 和 HBM helper 的 CUDA IPC 环境。脚本不安装驱动、不绑定磁盘、不启动或停止 target。先确认目标索引对应的 SSD、NSID 1、可用 QID 和专用范围。QUERY 只能检查几何及 GPU 归属，无法判断介质上是否有业务数据。

## 获取版本

在已有内网工作区的宿主机父目录执行。两个仓库的 origin 都应指向内网 chengwenlin/sglang。新环境先将该项目的 feat/hisparse-storage-mflashkv 和 tools/hisparse-pr1-gpu 分别浅克隆到 sglang 和 hisparse-tools。

~~~bash
git -C sglang fetch --depth=8 origin feat/hisparse-storage-mflashkv
git -C hisparse-tools pull --ff-only origin tools/hisparse-pr1-gpu
git -C hisparse-tools fetch --depth=1 origin refs/heads/tools/mflashkv-dd5f953:refs/remotes/origin/tools/mflashkv-dd5f953
~~~

工具核对 PR2 1875bc6b 及镜像 14f83c7d 的文件树，再导出到临时目录。需要 Git、tar、cc、CUDA 版 PyTorch 及与 Local JIT 测试相同的 SGLang 依赖。新机器建议先运行 probe_pr2_local.py 确认编译环境。

## 预检

在容器中按已分配的参数设置 GPU、INDEX、QID。GPU 可使用 nvidia-smi 显示的 GPU UUID。容器已过滤设备时使用容器内的编号。

~~~bash
cd /workspace
set -o pipefail
export CUDA_VISIBLE_DEVICES="${GPU:?set GPU}"
probe=(/usr/local/bin/python -B hisparse-tools/probe_pr2_nvme.py --index "${INDEX:?set INDEX}" --qid "${QID:?set QID}")
"${probe[@]}" --mode query
~~~

只发 MFLASHKV_LOCAL_QUERY，不领取 QID，也不读写 NVMe 数据。返回队列深度、4 KiB 容量、LBA 字节数和 HBM 所属 GPU。PASS 仅表示当前模式成功。没有目标设备时应停止。

## 在同一个 shell 选择一种 IO 模式

**read 和 write 都会领取 Exclusive QID。** 已领取的 QID 在关闭后也不能直接复用。不要直接用相同 QID 连跑两个命令。write 内置只读验证。每次运行前设置 FIRST 和 COUNT，单位均为 4096 字节块，FIRST 相对命名空间起点，COUNT 包含两个守卫块。支持 4 至 2051 块。跨 wave 写入要求 COUNT 至少等于 depth + 2。若专用空间充足，可用 depth + 3 覆盖边界两侧。

只读模式只执行读操作和计时。越界负例由生产 prepare_batch 在设备端拦截。检查空批、重复读取一致性、Graph 变长回放和跨 wave 读取。

~~~bash
"${probe[@]}" --mode read --first-block "${FIRST:?}" --block-count "${COUNT:?}"
~~~

**write 会永久覆盖 [FIRST + 1, FIRST + COUNT - 2]，不恢复原数据。** 仅限已明确划给本次测试的独占空间。首尾守卫块位于专用区内。手工输入与分配记录一致的四个十进制数，以冒号分隔。脚本会校验确认值，但不能验证空间所有权。

~~~bash
read -r -p '确认专用区 INDEX:QID:FIRST:COUNT > ' CONFIRM
"${probe[@]}" --mode write --first-block "${FIRST:?}" --block-count "${COUNT:?}" --confirm-overwrite "${CONFIRM:?}"
~~~

写入模式先验收只读，再验证随机顺序写入、独立 GPU 参考数据、Graph 读写、656 B、384+128 B、576+8 B 和 6144+2048 B 四种行布局、相邻数据和守卫页。全程使用非默认流。报告检查成功位、首错、状态码、故障位和接受数。失败停止后续测试，尝试同步、释放图和关闭链路。故障后保留日志，按目标运维流程检查队列和设备，禁止自动重试写入。

## 报告

每次运行生成 results/nvme-*/events.jsonl。确认末行 PASS 和 mode，IO 模式还应有 closed。timing 记录连续块操作的 CUDA Event 原始微秒、P50/P95/P99、逻辑 4 KiB IOPS 和十进制 GB/s。每组预热一次，默认 20 个样本，仅作冒烟，P99 等于样本最大值。可用 --samples 100 增加采样，写模式会相应增加介质写入。计时包含提交和完成，排除数据准备及读回校验。结果仅适用于当前批量和单队列，不能代替模型吞吐或持续满盘压测。

不主动制造设备超时或撤销运行中的 DMA。CPU 负例仅检查错误报告处理。真实超时恢复、物理链路流量、端到端推理另行验证。
