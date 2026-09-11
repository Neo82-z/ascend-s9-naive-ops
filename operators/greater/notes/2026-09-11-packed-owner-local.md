# Packed owner：三项联动候选，本地准备

后续状态：CANN/B4 验证和打包已完成，见 [B4 实测结论](2026-09-11-packed-owner-b4.md)。以下保留当时的本地设计与验证记录。

准备时状态：本地实现、CPU 语义与异步事件模型检查完成；当时尚未经过 CANN 编译、B4 执行或 OJ。基线为 `928930e`，其中实际已测 packed 实现来自 `a37d286`。本轮按用户要求合并开发，不拆三个优化开关。

## 基准与目标

上轮同一 ZIP 的正常 OJ：`3.81 / 297.53 / 46.41 / 76.63 / 136.81`，总计 `561.19 us`。500 us 仍差 61.19 us；如果其他 case 不变，Case2 需降至 236.34 us。本轮没有这样的实测收益承诺。

两个原包保留各自身份，均直接安装原 RUN：

| 用途 | ZIP SHA256 |
| --- | --- |
| 原始 e143 黄金控制，核对缓存配置和非目标对象 | `18b81ce64c1c818f202e6ad1813aa49f8c8fb40dc0a1f6a46955c781beb95a7d` |
| 上轮 packed 原包，本轮增量性能控制 | `e5c61b2cd8bb8b1b8d2f94a211c58ff9a4af4a7cd6f43358b29446ab3704b204` |

不能以重新编译出的“等价”源码包替代其中任何一个原包。上轮 B4 R998/R999 的改善已与 OJ Case2 的改善方向对应，但新候选在代理上变快仍不保证 OJ 同幅变快。

## 合并实现

### 1. 已消费输入槽兼任输出

两个 changing INT32 槽原来各占 `4*C` 字节，另有 `C` 字节输出槽。现在计算结果以 uint8 写入当前输入槽的前部，取消独立输出槽。两个输入槽分别成为两个在途输出槽。

计算仍为精确 signed INT32 `Max → EQ → Select → Cast`。没有 INT32 转 float 比较，没有就地 Max，没有改写 GM 输入。

处理从 `done` 开始的计算块时，INT32 读取区间是字节地址 `[4*done, 4*(done+n))`。等 Max/EQ 读完，Cast 写 `[done, done+align64(n))`。非尾块有 `n=M=4096`，写入末端不超过下一未读块起点 `4*(done+M)`；尾块之后没有待处理输入。跨类型 scratch 复用和读取到写入之间有明确 Vector barrier。

槽的完整生命周期：

```
MTE2 装入 INT32
  → MTE2_V
Vector 比较、压成 uint8
  → V_MTE3（每槽一个事件）
MTE3 写回精确 valid 字节
  → MTE3_MTE2（每槽一个事件）
允许 MTE2 重填该槽
```

period 切换还需要独立的 `MTE3_V`：下一轮 Gather 索引会写入 changing[0]，仅等待 MTE3_MTE2 不能保护 Vector 写入。这个等待位于 period 边界，正常批次之间不增加统一输出槽的 `MTE3_V` 等待。

事件由 TPipe 分配。MTE2_V 使用 3 个、MTE3_MTE2 使用 2 个、V_MTE3 使用 2 个、V_MTE2 和 MTE3_V 各 1 个。CPU 模型检查配对、事件覆盖、死锁及清理。真实设备事件行为和 codegen 仍待 B4 验证。

### 2. 计算块 2048 → 4096

释放输出空间后，一起增大 extrema/half 共用 scratch。模板仍通过 `span=lcm(R,8)` 保证每个连续 Max 的 reused 起点 32B 对齐，计算块起点保证 uint8 输出起点对齐。没有恢复受 255-block repeat stride 限制的旧 superrow 实现。

### 3. 小输入模板及规划精简

旧模板对 `align64(span+2048)` 个元素生成索引再 Gather。新模板先只生成 `align64(span)` 个索引，Gather 一个长度为 span 的周期，再用 INT32 Adds(0) 从已完成前缀扩展到 `align64(span+4096)`。

扩展每步复制 `min(filled, remaining)`，源和目的不相交，起点均 32B 对齐；依赖前一次扩展的读取有 Vector barrier。没有额外 GM 往返，也没有永久保存一份索引表。Gather 索引仍临时借用 changing[0]。

运行时规划同步调整：

- 用 R 的低三位直接求 group=1/2/4/8；
- UB 容量使用分段闭式公式，取消递减试行数；
- reciprocal 使用充分条件 `scale >= R*indexElements`，其中 scale 为 2 的幂，`m=ceil(scale/R)`；乘积先做 signed INT32 上界检查。

因为对 `0<=i<indexElements`，误差 `0<=i*m/scale-i/R<1/R`，商不会跨越下一个整数，故 floor 精确。没有按隐藏 shape 常量建立特例。

## UB 台账和静态工作量

令 `M=4096`，`F=align64(span+M)`，`I=align64(span)`，`C=align64(panelRows*R)`，`I0=max(C,I)`。显式分配为：

```
4*align8(R) + 4*F + 4*I0 + 4*C
  + 4*M + align32(M/8) + 256
```

上限沿用 184 KiB（188416 字节）。这是源代码显式 UB 台账，不是 compiler peak UB report。若 B4 编译有隐式临时区问题，以编译器/设备结果为准。

实际 Host 在已有两个性能代理上仍生成 key10、40 AIV、T1024、P96、旧 B12；kernel 内部物理 panel 由新规划器决定。

| 完整 P96 period 的静态工作量 | 上轮 R998 | 本轮 R998 | 上轮 R999 | 本轮 R999 |
| --- | ---: | ---: | ---: | ---: |
| group | 4 | 4 | 8 | 8 |
| compute 元素/块 | 2048 | 4096 | 2048 | 4096 |
| panelRows | 16 | 16 | 15 | 14 |
| 传输批次 | 6 | 6 | 7 | 7 |
| 计算块数 | 48 | 24 | 51 | 27 |
| 索引计算元素/次模板准备 | 6080 | 4032 | 10048 | 8000 |
| Gather 元素/次 | 6080 | 3992 | 10048 | 7992 |
| 模板总元素 | 6080 | 8128 | 10048 | 12096 |
| 显式 UB 字节 | 181024 | 181664 | 188256 | 181664 |

本轮另外两类实际 Host 几何：R1000/group1，18 行、186016 字节；R996/group2，17 行、181408 字节。

表中计算块数不是向量元素工作量减半，也不是 Task 减半。新增模板扩展、scratch 增大、显式 barrier 及 MTE3→MTE2 的释放约束都有代价。R999 单批行数减少了一行，但 P96 的批次数保持 7。核心待验证问题就是计算准备/调度节省能否覆盖这些代价。

## 适用范围与回退

只在原 key10 INT32、SELF 单行复用、OTHER 行连续、`32<=R<T`、原 Host 为多批 period 等结构条件下尝试新规划。不满足预算或条件则回到原 packed 路径，再由原 packed 自行回退。Host 实现、tiling ABI、缓存角色、核 ownership 均保留。

唯一新增开关：`ASCEND_S9_GREATER_KEY10_PACKED_OWNER`，默认 OFF，ON 要求原 `PACKED_PANEL=ON`。三项行为作为同一个候选打开。CMake 禁止与原诊断重复、其他不兼容实验设置混用。

CPU 预处理检查确认：OWNER=OFF、PACKED_PANEL=ON 的 kernel token 序列与 a37d286 相同；两个开关都 OFF 仍与原控制相同。旧 packed planner/kernel 文件未修改。真正对象是否逐字节相同由 B4 builder 检查、记录；即使 OFF 的 INT32 object 发生 codegen 差异，也保留同提交 OFF 实测，不能跳过对照。

## 本地验证

本地环境：AppleClang，C++17，AddressSanitizer + UndefinedBehaviorSanitizer。这里运行的是实际 Host lowering、实际 iterator 和实际新 kernel 配合 CPU API 模型，不是 CANN 模拟器。

- 新候选 4 个 unittest 通过；包含 64 组执行，覆盖 group1/2/4/8、core 切断 period、双外层广播、尾批、随机全域 INT32、全大于、全相等。
- 异步模型把 WaitFlag 放到消费流水队列，使用 Vector 优先、MTE3 优先、两种随机调度以及 eager/deferred 发射，避免同步 mock 把依赖错误掩盖。
- 两个仅存在于临时 CPU 文件的错误版本分别删除槽回填依赖和 period 索引依赖；二者均被模型拒绝。这些不是 OJ 探针，也不会进入生产源码。
- 扫描 2008 个可接纳行宽，检查 reciprocal、循环模板、地址对齐、压缩写入与未读输入不相交；用穷举台账核对闭式容量。另查 7 行宽 × 5 个 period × 4 个预算的容量边界。
- 原 packed 3 个 unittest、16 组执行仍通过。
- `doctor.sh`、metadata 配置与构建、Python 脚本语法、构建/验证 dry-run 通过。

CPU mock 没有模拟真实指令延迟、Vector 内部访存冲突、Cache/L2、自动同步插入和隐式 UB 分配，不能用于速度估计。

## B4 一轮流程

`packed-owner-round.json` 仅有 `off` 和 `owner` 两个构建：OFF 是上轮 packed 开启、新开关关闭；OWNER 一次打开三项。两者均从同一个干净提交构建。

性能只测原 R998/group4 和 R999/group8 两个代理，每个按：

```
上轮原 ZIP → 同提交 OFF → OWNER → OWNER → OFF → 上轮原 ZIP
```

共 12 个 profile application；两个构建各 10 个必要准确性控制。沿用未经修改的官方 30 对 Mul→Greater bridge，Greater 前 10 次预热，后 20 次统计中位数，同时核对真实 key、40 AIV、加载 object 和 API 路径。原 e143 用于非 INT32 对象身份检查，不另加性能矩阵。

需要关注：Task 双顺序是否改善、OFF 与原包的差异、MTE2/MTE3 变化及控制漂移。已有代理比随意猜 shape 更有证据，但 OJ 仍是最终裁决。暂不增加新 OJ 探针；如果合并候选没有净收益，先从这轮 profiler 证据判断原因。

本地离线准备命令（提交后执行；不联网）：

```bash
python3 scripts/prepare-greater-packed-owner.py \
  --previous-delivery /Users/neo/Downloads/greater-packed-panel-b4-20260910 \
  --output /Users/neo/Downloads/greater-packed-owner-b4-ready-20260911/payload
```

上传 payload 后在 B4：

```bash
bash /cache/greater-packed-owner-payload-20260911/run-b4.sh \
  /cache/greater-packed-owner-20260911
```

验证完成并审阅结果后，用同一提交的脚本打包：

```bash
python3 /cache/greater-packed-owner-20260911/greater-source/scripts/package-greater-packed-owner.py \
  --build-root /cache/greater-packed-owner-20260911/greater-build \
  --measurements /cache/greater-packed-owner-20260911/measurements \
  --output /cache/greater-packed-owner-20260911/release
```

打包脚本要求完整准确性、运行时选择及性能证据，核对 source/RUN/build manifest，再调用官方结构的 zip_op.sh 并逐项检查 ZIP 内源码和 RUN 哈希。脚本不会提交 OJ。当前本地交付是源代码与离线脚本，不是可提交 ZIP。

## API 核对

- [CANN 8.5 Adds](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/850alpha002/API/ascendcopapi/atlasascendc_api_07_0054.html)：A2 的 INT32 count 接口；本实现仅使用不重叠的 UB 源/目的区间。
- [CANN 8.5 Gather](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/850alpha002/API/ascendcopapi/atlasascendc_api_07_0092.html)：沿用 INT32 + uint32 字节偏移的 Gather 路径。

文档支持接口设计；目标 CANN 8.5/B4 的编译和执行仍是下一步，不能用文档或本地 mock 代替。
