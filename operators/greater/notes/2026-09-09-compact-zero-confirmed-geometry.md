# Greater：按新探针约束压缩 UB 零源并扩批

本地实现与检查已完成，等待用户重新开启 B4。没有执行本轮 CANN 编译、NPU 正确性或性能测试，没有新的 OJ RUN/ZIP。

独立分支 `codex/greater-key10-compact-zero-20260909`，从 `cc47fcd` 的当前黄金配置工作树出发。移植 `38c2150` 的 compact-zero 思路与已实现的 repeat-Select helper，没有带入旧 PANEL executor、raw Max、跨 outer 所有权或减核实验。

## 依据及改动范围

K5 阳性与 b6 阴性支持显著 Case2 INT32 key10 工作满足 `batchRows >= 7`、`periodRows > 4 * batchRows`。这不是精确 shape，也不说明一定连续或只有五批。此次两个性能代理各满足这一约束；不再用三批的 R1024/P30 作为主要裁决。

`ASCEND_S9_GREATER_KEY10_CURRENT_ZERO` 默认 OFF：

| 模式 | INT32 key10 的 half 零源 | Host batch |
|---|---|---|
| OFF | 原来的整批 `2BT` 字节 | 黄金计划 |
| FIXED | 256B，128 个 half 反复读取 | 黄金计划 |
| REBATCH | 与 FIXED 完全相同 | 在释放的 UB 内扩大 |

固定零源仅在 exact INT32 key10 的 CompareCompute 实例启用，包括其 full-period 和 materialized fallback；其他 key/dtype 保留原实例行为。REBATCH 只对最终路由已经确定的 key10、多批、单 segment、direct-strided 合法几何扩批。Host 在所有原始路由/cross-outer promotion 完成后应用，保持 key、tile、blockDim、行所有权、输入输出 stride 不变，且 `oldB <= newB < periodRows`。

准入支持 `changingRowStep >= runElements`，保留原来的 2D source gap；这不宣称已从 OJ 恢复 stride，也不把有间隔的 GM 区域折成连续搬运。当前普通 dense Host 代理生成的 changingRowStep 恰好等于 runElements。

缓存角色固定：changing input DISABLE，reused input/output NORMAL；FP32 原黄金双输入 bypass、tile4096 和原分核保持。CMake 禁止同时开启减核、phase、input-order、其他 architecture、跨 outer 分组和诊断重复。

## UB 及指令语义

当前 key10 的 extrema、half 结果、uint8 输出本来已经共用 output queue，此次没有重复申领这项节省。对可扩批的 direct 路径，令 T 为每行 UB 元素数、B 为 batchRows：

```
reused input                  4T
changing input ping-pong      8BT
extrema/half/output alias     4BT
predicate mask                Align32(ceil(BT / 8))
immutable half zero           256
Host conservative reserve      32
```

新 Host 预算 `4T + 12BT + Align32(ceil(BT/8)) + 288`，上限 `min(184KiB, platform UB - helper reserve)`。保留原 Host 的 32B 余量；真实 key10 allocator 不分配这块 scalar-one buffer。物理 192KiB 中仍为 CANN helper 留出 8KiB。

Select 使用 mode1 的显式 repeat 接口、src0 repeat stride=0，每轮消费独立的128bit predicate；没有复用那个曾越界的 count-mode 短零源写法。按254轮切段保持 mask 起点32B对齐。奇数完整 repeat 后遇到短尾时，回退一轮，从对齐 mask 发两轮相同 lane mask；第一轮只同值重写已完成元素，第二轮写有效尾部。

参考：[CANN 8.5 Select](https://www.hiascend.com/document/detail/en/canncommercial/850/API/ascendcopapi/atlasascendc_api_07_0070.html)。CPU 模型无法验证真实 CANN 的 CMPMASK 状态或自动同步，B4 正确性仍是必要条件。

压缩的是存储容量及初始化范围，不是每个输出元素的 zero-source UB 读取量。GM 输入输出字节不减少，单行长度也不改变；收益假设是更大的 batch 减少搬运命令与整批计算链的发出次数。

## 实际 Host 与迭代器结果（CPU）

平台参数40 AIV、192KiB；outer均800。

| 代理 | OFF/FIXED B | REBATCH B | 完整 period 批数 | 全部核 batch 次数 | 新 Host UB预算 |
|---|---:|---:|---:|---:|---:|
| R1792/P30 | 7 | 8 | 5→4 | 4000→3200 | 181280B |
| R1024/P49 | 12 | 14 | 5→4 | 4000→3200 | 178208B |

这里的 batch 次数是实际 Device 行迭代器加原 mainloop 边界的 CPU 计数，并非 NPU 动态 MTE 指令计数。20%的批次数下降不能直接换算为20%的 Task 收益。

本地检查包含：

- OFF 的 Host/Device 预处理 token 与原控制一致；FIXED/REBATCH 的 Device token 相同，OFF/FIXED 的 Host token 相同。真实 object 身份仍待 CANN 构建。
- C++14 严格编译实际 Host；带 ASan/UBSan 执行真实 Host/Device 迭代器。64组 shape/dtype 计划×三模式，只允许batch及其派生资源/调用数改变。额外覆盖1/3/48核及较小UB。
- 每个遍历 chunk 连续覆盖输出；每行首尾输入地址与独立 ND decode 比较，保证扩大 batch 后无重复输出、漏写或 GM 越界。
- 31个direct tile宽度、949组实际 InitBuffer 分配与资源账一致，含上限加一行拒绝。
- 1697组长度/掩码组合检查 Select 真值、32B 对齐、零源界限、尾部保护区及254/255/256 repeat边界。
- 原架构/缓存角色、物理探针、分核负控与新构建身份检查；doctor与metadata通过。

## B4执行与判读

配方：`operators/greater/tests/compact-zero-round.json`。

1. 从本地 bundle 上传构建；不依赖 GitHub。唯一黄金是原 e143 ZIP，SHA256 `18b81ce64c1c818f202e6ad1813aa49f8c8fb40dc0a1f6a46955c781beb95a7d`，直接安装原 RUN，不重编译 A。
2. 同提交独立构建 OFF/FIXED/REBATCH。要求 OFF 全部设备对象与原包一致；ON 只允许 INT32 object 改变；FIXED/REBATCH 全部设备对象相同；OFF/FIXED Host 库相同；API/proto 三版相同。违反即停，不能掩盖为零开销。
3. 每版10个精度组合：两个目标代理、FP32控制、核切分/尾批、UB padded row、key11、真实key10 materialized fallback、短行尾部、key10 full-period、mixed-broadcast负控。全真、全假、随机与INT32极值分配到这些组合，避免另起大压力矩阵。
4. 只对两个目标代理做初轮性能，各自按 `原包→OFF→FIXED→REBATCH→REBATCH→FIXED→OFF→原包`，合计16个新进程应用。原始官方wrapper每应用30对Mul→Greater，丢前10次Greater，取后20次Task中位数。
5. DEBUG精度日志核对每个case真实key和选中object；正常性能运行降低日志等级。加载后解析官方wrapper缓存的API指针，不改wrapper调用路径。
6. FIXED用于分离压缩零源自身的代价；FIXED→REBATCH才是扩大batch的效果。只有相对原包及OFF稳定改善、另一代理不明显退的候选才晋级；以至少一个代理8%改善作为初步筛选门槛，仍需逐顺序审查和FP32控制复核。若两个代理都无稳定收益，停止该路线。
7. 本地真实B4通过后再从实测的同一RUN打包，用户提交OJ。不得把代理8%等同于隐藏Case2改善8%。本轮不追加OJ诊断探针。

构建（CANN8.5/B4环境，干净提交）：

```bash
python3 scripts/build-physical-probes.py --operator greater \
  --recipe operators/greater/tests/compact-zero-round.json \
  --output-root /path/to/new-builds --golden-zip /path/to/golden-greater.zip --build
```

验证入口默认仅打印计划，带 `--run` 才操作NPU：

```bash
python3 scripts/validate-greater-compact-zero.py \
  --build-root /path/to/new-builds --extension-dir /path/to/original-bridge \
  --wrapper-identity /path/to/original-bridge/identity.json \
  --output-root /path/to/new-measurements --run
```

该入口不会自动生成或提交OJ ZIP。源代码、RUN、所有库、实际加载身份及原始CSV一并留证；不重新执行旧原型的144次参数扫描。
