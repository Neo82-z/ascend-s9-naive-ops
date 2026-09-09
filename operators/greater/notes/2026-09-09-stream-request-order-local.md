# Greater 请求顺序实验：本地实现与 B4 验证入口

当前状态：两条独立候选已经本地实现；尚未用 CANN 编译，尚无 NPU 正确性、
性能或最终 ZIP。用户要求直接用真实 B4 验证，不用 B1 作为性能裁决。

## 基线与问题

分支 `codex/greater-stream-geometry-20260909` 从 `bc0c666` 隔离。
实际核对 `e143ce9..bc0c666` 的 Greater 源码差异：只有上一轮结论文档，
Host、Device 和原构建配置一致。此次没有修改 Host、tiling 结构、已有计算链、
资源分配函数或其他算子。

唯一控制为 e143 原 ZIP，已在本地重新计算 SHA256：

```text
ZIP 18b81ce64c1c818f202e6ad1813aa49f8c8fb40dc0a1f6a46955c781beb95a7d
RUN 2d71bd5aa9bd0ef4c3b31419ed48324c71a6d82823e5e3663a9b4237031941b0
```

不要把候选开关全关后重新构建的包称作黄金 A。

第一性原理的出发点是请求量与服务效率分开计算：

- FP32 dense 对 N 个输出，当前路径向 GM 请求两组各 4N 字节输入、N 字节输出。
- INT32 reused SELF 的完整 period，若 P 行、每行 R 个元素，changing 为 4PR，
  output 为 PR，reused row 为 4R 字节。忽略核边界拆分时，平均约 `5 + 4/P`
  字节/输出元素。
- 上面是逻辑 GM 请求账本，不是测得的 HBM 事务量；L2 命中、分配和回写会影响后者。
- 原输入已经是 dense 语义，任意 INT32/FP32 必须精确比较。不能凭数据分布假设
  去量化、跳读、改稀疏输出，或把必要工作挪到官方计时之外。

已确认的两次 OJ 突破保留逻辑字节量，却改变一次性输入的 L2 allocation 角色。
本轮固定这些角色，检验同时进入搬运系统的请求分布是否还影响服务效率。
不假定任何未知的 L2 slice 地址哈希，也不把逻辑 block index 当作物理核编号。

## 为什么不重复已有方向

已读过的相同 cache-role 实验包括：whole panel、final store、destructive
`12+12+6 -> 22+8`、period20 两批到一批、static reverse。它们修改了指令或
引擎 active 指标，但 B4 Task 没有稳定改善。
依据是 `notes/case2-200us-roadmap.md` 的 2026-09-04 记录。

早期 512B window/phased quotient 的失败针对另一种搬运图；它是负面先验，
不是这次 key10 multi-batch 旋转的设备结果。本轮也没有 scalar delay、等待错峰、
新 queue depth 或全局 UB padding。

仅置换核编号，在各核同步推进的模型下保留同时访问的地址集合。本轮实际改变
每核下一笔请求，因而可以改变这个集合；能否提高 B4 带宽仍是待证假设。

## 候选 K：INT32 key10 的完整 batch 起点轮换

开关：`ASCEND_S9_GREATER_KEY10_BATCH_PHASE=ON`，默认 OFF。

入口是 `ProcessPipelinedReusedInnerRunTilesWithLocal`，只有 exact INT32
reused SELF policy 才检查 `CanUseKey10BatchPhase`。进一步要求：

1. 单 segment，`segmentOffset=0`，`validLength=tileElements=runElements`；
2. 当前 chunk 是完整 period，不改变核边界上的残缺 period；
3. 至少两个完整 batch；
4. 行宽为 64 个 INT32 的倍数，向量 row stride 不超过 255 个 32B block；
5. 输出起点 32B 对齐。

例如 P=30、batchRows=6 时：

```text
逻辑核 0：0..5   6..11  12..17 18..23 24..29
逻辑核 1：6..11 12..17  18..23 24..29  0..5
逻辑核 2：12..17 18..23 24..29  0..5   6..11
```

P=30、batchRows=12 时，只轮换两个完整 batch：

```text
逻辑核 0：0..11  12..23  24..29
逻辑核 1：12..23  0..11  24..29
```

尾批固定最后。`Key10BatchPhase` 在 period 入口计算一次余数，循环中通过加法
和回绕判断推进。prefetch 的逻辑行地址与当前被计算/写出的逻辑行分别保存，
避免预取推进后把当前输出写到下一批位置。

保持不变：changing 的双 slot、reused row 生命周期、单输出 slot 与 extrema
alias、二维 MTE2/MTE3、每批的精确 Max/EQ 计算、prefetch-before-compute 顺序。
显式 UB 分配增量为 0；新增的是 scalar 调度状态。编译后的寄存器、spill、
UB 报告和具体代码生成仍待 B4 编译确认。

该候选不要求隐藏 Case2 有额外广播复用轴；但若实际属于一个完整 batch 加尾批、
materialized 或其他不满足门槛的路径，候选会回退。当前不能宣称覆盖隐藏 Case2。

## 候选 F：FP32 dense 的输入发出顺序

开关：`ASCEND_S9_GREATER_FP32_DENSE_INPUT_ORDER=ON`，默认 OFF。

仅 FP32、BASIC metadata、DENSE_TILES、CONTIGUOUS，且达到原 bypass 门槛
1,048,576 元素时生效：

```text
偶数逻辑核：Load SELF -> Load OTHER -> Compare SELF > OTHER -> Store
奇数逻辑核：Load OTHER -> Load SELF -> Compare SELF > OTHER -> Store
```

核的选择在 tile 循环外。UB 分配顺序、每个输入所属 slot、EnQue/DeQue 顺序、
比较参数和输出地址不变。尾 tile 继续按实际长度搬运。两路输入仍 DISABLE，
输出仍 NORMAL，tile4096。

这是地址流发出顺序实验，不是交换 Greater 的左右操作数。如果硬件很快把两笔
请求充分并行展开，或者系统不受该顺序约束，这个实验可以完全没有收益。

## 本地验证与边界

`test_stream_request_order.py` 从实际 kernel 文件抽取六段 C++ 调度/搬运代码，
用 C++17、AddressSanitizer、UndefinedBehaviorSanitizer 运行。
测试替身模拟 queue 与数据搬运，不模拟 CANN 指令或 L2。

- cursor 覆盖 batch=1/2/6/7/8/12/22/31、51 种逻辑 core index、整批/尾批/回绕，
  以及超过 32 位的 row 计数。
- 校验 40 核同时首地址集合确实变化，并覆盖不同 phase 数量。
- 实际 executor 覆盖 R=64/1024/1536/1792/1856/1920/1984，batch=1/6/8/12，
  不同步长、非零 GM base、INT32_MIN/MAX、相等和超出 FP32 精确整数范围的值。
- 检查逐元素只写一次、输出 guard 不变、输入精确末端不越界、输入最多两 slot、
  输出最多一 slot、load/store 对应同一逻辑 batch。
- FP32 检查两笔搬运顺序及原语义，含 ±0、±∞、NaN 和 1/31/32/4095/4096/
  4097/8192/12513 元素尾部。
- CMake 实际配置测试：两个独立候选可配置，同时开启/错误 bypass/错误 tile/
  不兼容架构会被拒绝。B4 recipe 明确锁定黄金选项。
- 另外运行 53 项现有 INT32 比较、INNER_RUN、cache-role、key10 和 profiling
  协议检查，全部通过。`doctor.sh`、metadata build、shell syntax 和 diff 检查通过。

这些不等于 NPU correctness pass。特别是 CPU 的比较替身只检验地址和左右语义，
不是重新验证 CANN Max/EQ/Select/Cast。独立实验代码保留原生产函数，避免为公共
重构改变其他 specialization；最终对象是否逐字一致仍以 B4 产物为准。

## B4 执行步骤

本地源码用 Git bundle 上传。服务器不依赖 GitHub。先确认物理 SoC、CANN8.5、
空闲 device、磁盘、运行中任务；同一设备串行执行 A/B。

构建入口（只构建两个 B，脚本强制 expected SoC=Ascend910B4）：

```bash
bash scripts/build-greater-request-order.sh key10 --print
bash scripts/build-greater-request-order.sh fp32 --print
bash scripts/build-greater-request-order.sh key10
bash scripts/build-greater-request-order.sh fp32
```

脚本固定 e143 全部已审计开关；`0 8 ON ON ON` 保留原 core cap、MTE3 batching、
double buffer、materialized/cross-scalar 配置。编译时每次只启用一个新开关。
`build-identity.txt`、CMakeCache 与最终 package 信息均记录新开关。

先跑完整设备正确性，再补目标几何，不只测旧 1024 proxy：

| 角色 | SELF | OTHER | dtype |
|---|---|---|---|
| 已知长 direct | (1280,1,1024) | (1280,30,1024) | INT32 |
| 宽行 | (800,1,1536) | (800,30,1536) | INT32 |
| 宽行 | (720,1,1856) | (720,30,1856) | INT32 |
| 宽行 | (640,1,1920) | (640,30,1920) | INT32 |
| 宽行 | (640,1,1984) | (640,30,1984) | INT32 |
| period 变化 | (640,1,1920) | (640,32,1920) | INT32 |
| 核边界残缺 | (641,1,1920) | (641,30,1920) | INT32 |
| 方向负控制 | (1280,30,1024) | (1280,1,1024) | INT32 |
| full-period 负控制 | (80,1,256) | (80,30,256) | INT32 |
| materialized 负控制 | (80,1,3000) | (80,30,3000) | INT32 |
| 长 dense | (16384,1024) | (16384,1024) | FP32 |
| 中等 dense | (2024,3000) | (2024,3000) | FP32 |
| bypass 门槛 | (1048576,) | (1048576,) | FP32 |
| 小尺寸负控制 | (4097,) | (4097,) | FP32 |

宽度/period 只是探索几何；不是已恢复的隐藏 shape。必须保存真实 tiling key、
tileElements、batchRows、blockDim 与候选覆盖比例，不能拿 Python 其他路径的
资源模型结果替代实际 Host 计划。

正式性能协议：使用官方原 C++ wrapper 的 30 对 Mul→Greater，丢前 10 轮，
按原规则聚合后 20 次 Greater Task；保留所有原始 CSV。用 application profiling，
不额外插入自定义 Mul、不改 wrapper、不用 kernel replay 或 event/wall time
代替 Task。旧 `profile-greater-case2.sh` 默认 `--replay-mode=kernel`，不能直接
当本轮裁决入口。可复用已审计的 official-application driver 思路，但应在 B4
确认实际 wrapper 来源和时间线确实满足 30 Mul / 30 Greater。

A 为原 e143 安装；K/F 各在独立新进程和安装目录测试。记录输入/输出及 Mul
工作张量的实际地址，检查原 wrapper 生命周期内是否稳定复用，不预设 allocator
每轮返回同一地址；独立 A/B 进程的地址不能假称完全相同。若地址分配变化能解释
差异，需增加配对样本。
至少执行 ABBA 与 BAAB，先测同包 A/A 噪声。不要同进程换库。

记录 Task、各 AIV MTE2/MTE3/Vector、核心耗时分布、L2/Memory 数据。
不同 counter 集合单独采样，不把它们的 Task 混在一个比较里。active time
缩短不等于关键路径缩短；只有超出 A/A 噪声、反序稳定且负控制正常的收益
才支持候选。若编译器没有保留预期请求顺序，先处理 codegen 证据。

## 打包与身份门槛

K 只允许 INT32 对象改变；F 只允许 FP32 对象改变。黄金对象 SHA：

```text
FP16  4c3d5dac0e2b2d5374d21abd7144c6658ce5919e2d61f2863e85f0f3e5c9173c
FP32  5f5420f2b125aed0fb4117bc1074c641e446419f53531f0ff4113b4a623cf4a0
BF16  99b65a88265b901e387acd291ef9bf2646f7ca410ef996a71430990661b1a9c8
INT8  cdc80ef70d7c1a882fc90dbb9f7c2ac54cfaeebcb19d51def0e0725ca8be0a11
INT32 4ea115e313bdec62ba0265d36772ccc0b3350a90159430b461630af2600e2c1f
```

Host、opapi、opproto、注册/安装结构也要与 e143 对账；新 flag 在生成配置中的
差异需明确记录。库映射路径要检查实际加载结果，不能只检查磁盘预期文件。
未建立设备对象选择身份时，明确该项仍不完整。

通过 B4 筛选后，以同一套选项调用现有官方打包流程：

```bash
bash scripts/build-greater-request-order.sh key10 --package --case-dir "$case_dir" --commit HEAD --destination "$output_dir"
# 若 F 胜出，将 key10 换为 fp32。不要同时开启两个候选。
```

打包重建后，还必须对最终 RUN 的对象做相同审计并复验性能，不能用中间 B 的
结果替代最终包。若再次同时退回 Case2≈415、Case5≈198 的旧水平，优先调查
实际安装/加载与缓存选项，不能把它直接归因于这次请求顺序。

本轮不承诺两条候选能达到 500us 总分。若都只移动子计数器或落在噪声内，关闭
这两个明确假设，不继续无边界枚举相似错序，也不宣称已经触及硬件绝对上限。
