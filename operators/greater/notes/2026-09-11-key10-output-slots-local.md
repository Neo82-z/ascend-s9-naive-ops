# Case2 独立输出槽：本地实现与 B4 交接

后续已完成 B4：44组准确性通过，16次双顺序计时中两条候选均回退，不推荐提交 OJ。见[完整 B4 结果](2026-09-11-key10-output-slots-b4.md)。下文保留本地准备阶段的计划与状态。

分支：`codex/greater-key10-output-slots-20260911`。直接从已交付 OWNER 的构建提交 `fb08d2f` 开始，不叠加暂停中的 period-lookahead/FP32 改写。

状态：本地实现、资源检查、异步 CPU 模型通过；尚未连接 B4，尚未取得本轮 CANN 编译、设备正确性或性能证据。这里的模型不是 Ascend simulator，不据此宣称提速。

## 问题与改变

OWNER 的 U8 输出复用已消费的 INT32 输入槽，因此同槽下一次 MTE2 必须等待上一批 MTE3。预取另一槽并不能解除这个依赖。新实现保留两个输入槽，增加一个完整 panel 的输出槽：

- 输入槽：`MTE2 → Vector 消费 → V_MTE2 释放 → 下一次 MTE2`。
- 输出槽：`Vector 生成完整 panel → MTE3 一次写回 → MTE3_V 释放 → 下一次 Vector 写入`。
- 输入释放不再等待输出完成；输出本身仍受保护，不允许写回期间覆盖。
- 每 panel 仍只有一次 changing DMA 和一次输出 DMA。计算 microtile 不拆成小块 GM 写回。
- 下一 period 的索引仍复用输入槽0；独立输出不会读该索引区，因此不再要求为索引生成排空 MTE3。别名控制仍保留这条保护。
- 未加入跨 period 预取、额外队列深度、block 重排或跨 launch 状态。

一个输出槽仍可能令下一批 Vector 等待 MTE3。新布局允许提前重填输入，并不保证三条流水完全重叠。是否只是转移等待、是否加剧读写竞争，由 B4 决定。“写比读一定昂贵很多”不是本实现的硬件前提。

## 四份构建

选项：`ASCEND_S9_GREATER_KEY10_OUTPUT_SLOTS`。默认 OFF。

| 名称 | 选项 | 目的 |
| --- | --- | --- |
| off | OFF | 同提交原 OWNER；要求五种 dtype object 与已交付 OWNER 原 RUN 完全相同 |
| split4096 | SPLIT4096 | 计算块维持4096，加独立输出，按 UB 缩小 panel；这是允许 DMA 几何变化的对照 |
| split-fit | SPLIT_FIT | 主候选：保持 OWNER panel，选择能容纳独立输出的最大3072/2048/1024计算块 |
| alias-fit | ALIAS_FIT | 与 split-fit 同准入、同计算块、同显式分配、同 DMA 几何，但输出仍写回输入槽 |

ALIAS_FIT 保留输出 arena 并执行相同初始化。它用于区分计算块变化与所有权解耦；最终仍需确认编译后的分配/codegen，不能假定两对象只差一个事件。

所有模式仅在原 INT32 key10 OWNER 准入成立后考虑新布局。资源不合适则执行原 OWNER，后续 packed/generic 回退原样保留。Host 源码、tiling ABI、核分工不变。changing OTHER 保持 DISABLE，reused SELF 与 output 保持原 NORMAL 角色。FP32 及其他 dtype 不添加新路径。

## UB 账本

令 R 为有效行宽，G=8/gcd(R,8)，S=G×R，M 为计算块：

```text
raw       = align8(R)                个 int32
index     = align64(S)               个 int32，暂借 input0
template  = align64(S+M)             个 int32
capacity  = align64(panelRows×R)     个 int32 / 个输出字节
input0    = max(capacity,index)      个 int32
input1    = capacity                个 int32
scratch   = M                       个 int32，Select half 复用同区
mask      = align32(M/8)             字节
zero      = 256                      字节
output    = capacity                 字节

UB = 4raw + 4template + 4input0 + 4capacity
   + 4M + align32(M/8) + 256 + capacity
```

显式上限继续使用 OWNER 的184 KiB，最终必须由目标 CANN 编译和 B4 执行确认。未把显式账本称为 compiler 峰值 UB 报告。

SPLIT4096 解 `4max(C,I)+5C <= 剩余预算`，对 C 向下取64对齐，再取完整行。不能低于原 Host batchRows，否则回退。SPLIT_FIT 固定原 panelRows，按资源选择 M，完全不按隐藏 shape 身份分派。

P96 本地 Host 计划与执行模型核对：

| 代理 | OWNER panel | split4096：M / panel / 批数 / KiB | split-fit：M / panel / 批数 / KiB |
| --- | ---: | --- | --- |
| R1000 / G1 | 18 | 4096 / 16 / 6 / 181.28 | 2048 / 18 / 6 / 183.03 |
| R996 / G2 | 17 | 4096 / 15 / 7 / 176.28 | 2048 / 17 / 6 / 177.47 |
| R998 / G4 | 16 | 4096 / 14 / 7 / 175.59 | 2048 / 16 / 6 / 176.78 |
| R999 / G8 | 14 | 4096 / 13 / 8 / 182.09 | 3072 / 14 / 7 / 182.97 |

R998 若固定3072并保持16行，仍超预算，因此主候选选择2048。R999选择3072即可。短行 R97 的合法 key10 布局覆盖1024计算块。

注意：表内批数指完整 period。核边界截断按实际 iterator 处理，CPU 测试另计其 DMA 次数；不是假定每核都完整持有一个 period。上述 shape 是代理，并非恢复出的隐藏 Case2。

## 本地验证

`test_output_slots.py` 执行实际 kernel header、实际 Host lowering 和 period iterator：

- 三个非 OFF 变体，各9类输入 ×4种异步调度 × eager/deferred，共216次执行；覆盖G1/2/4/8、1024/2048/3072/4096计算块、短行、尾批、多核 period 截断、外层广播映射、INT32极值/相邻整数/全大于/全相等。
- ASan/UBSan 开启。模型检查32B地址、每次 GM/UB 边界、事件生命周期、精确输出、输入未修改、输出 guard、精确 GM 字节数和整 panel DMA 数量。
- 对32～2112范围的非整64行宽检查资源规划；另查低预算、index 占主导的小 period、溢出/非法布局和回退。
- 明确观测第三批输入在首批输出退休前实际执行的调度：split4096累计1016次，split-fit累计824次，alias-fit为0。计数属于 CPU 调度证据，不是 NPU overlap 或性能数字。
- 分别删除输入释放保护、输出覆盖保护，异步模型均拒绝。故障只存在临时 CPU 测试文本，不进入构建或提交包。
- OFF 的预处理 token 与 fb08d2f 一致；原 OWNER kernel/planner、Host 与 tiling header 逐字节不变。设备 object 身份尚待 B4 检查。
- doctor、metadata configure/build、四份 CMake 配方通过；不允许与物理重复探针混用。

本地报告使用 `GREATER_OUTPUT_SLOTS_CPU_REPORT` 环境变量保存，未将生成日志/二进制提交 Git。

## B4 验证与原包控制

仅 profile 两个情况：R998/G4、R999/G8，每种情况各一条已用代理。输入范围与 layout correctness 另做11类 ×4版本=44组准确性，避免把正确性边界扩成性能大矩阵。

构建时安装并核验两份原包，不重新编译替代：

- e143 原 ZIP：`18b81ce64c1c818f202e6ad1813aa49f8c8fb40dc0a1f6a46955c781beb95a7d`。
- OWNER 原 ZIP：`923064fef316ddcd047e0d448609d22d07fe0f8d64de9290ff97f0c3d15fe163`，构建 fb08d2f，用户最新 OJ 为557.76us。

OFF 必须与 OWNER 原包五种 object 相同，否则停止，不能静默换控制。候选只能改变 INT32 object，Host/API/proto 以及其他 dtype 不变。

每个代理顺序：

```text
OFF → split4096 → alias-fit → split-fit
    → split-fit → alias-fit → split4096 → OFF
```

共16个 profile application，每个原样官方30对 Mul→Greater，丢弃前10次 Greater，取后20次中位数，保存两次独立 application 和流水计数。不能把 pipeline busy time相加或用 Task-MTE2 当作可回收时间。

主要比较：split-fit/alias-fit 判断解耦效果；split-fit/OFF 判断总收益；split4096/OFF 包含 panel/批数变化，不能单归因于独立输出。若没有超过控制漂移的稳定收益，就不把它当成 OJ 优化成功。

脚本入口：

- `prepare-greater-output-slots.py`：本地生成离线 Git bundle、原包和已验证环境/bridge 源码，不联网。
- `run-greater-output-slots-b4.py`：在 B4 新目录克隆 bundle、构建四份、构建原 bridge、验证；不会自动发 OJ 或生成 ZIP。
- `validate-greater-output-slots.py`：默认 dry-run，显式 `--run` 才访问设备。
- `package-greater-output-slots.py --variant split-fit`（或 split4096）：仅在完整同提交 B4 记录通过后调用官方 zip_op.sh；不允许把 alias-fit 控制误当候选发布。

本轮不启动 SSH，也不恢复此前暂停的远端测试。后续上机先确认设备和旧任务状态，再使用新工作目录。
