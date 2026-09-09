# Greater 请求顺序候选：B4 实测收尾

本轮保留 **e143 原 ZIP**。K（INT32 key10 batch phase）和 F（FP32 dense
输入发出顺序）在各自代表案例上，都没有显示足以晋级 OJ 的稳定收益。
两条候选仍是默认 OFF 的独立实验，没有合并开启，没有改动其他算子。

## 构建与环境

- 分支：`codex/greater-stream-geometry-20260909`。
- B4 实际构建提交：`54cae7481eb0ffd45b5f3a781e15dff92f51efa3`。
  kernel 来自 `b9858c8`；`54cae74` 补同提交 OFF 及聚焦验证计划。
- 实测日期：2026-09-09，Asia/Shanghai。
- 物理设备：`Ascend910B4`，npu-smi NPU 6 / chip 0；容器内 torch device 0。
- CANN 8.5.0，torch 2.5.1，torch_npu 2.5.1.post1；GCC 10.3。
- 本地上传 Git bundle 和黄金 ZIP，在隔离目录构建；没有依赖服务器访问 GitHub。
- 三次构建均使用 `build-greater-request-order.sh` 对应的 off/key10/fp32 配方，
  固定黄金缓存角色、tile 和 pipeline 选项。三个安装目录互相独立。
- 测量使用同一 NPU 串行运行。结束时设备健康 OK、AICore 0%、无运行进程。

e143 控制没有重编译，直接从原 ZIP 中取 RUN 安装：

```text
ZIP 18b81ce64c1c818f202e6ad1813aa49f8c8fb40dc0a1f6a46955c781beb95a7d
RUN 2d71bd5aa9bd0ef4c3b31419ed48324c71a6d82823e5e3663a9b4237031941b0
```

## 实际性能结果

每类案例的执行顺序均为 `e143 → OFF → ON → ON → OFF → e143`。
每个位置为独立新进程，调用一次原官方 C++ wrapper，执行 30 对 Mul→Greater。
每次通过原始 CSV 核对恰好 60 个算子、逐对交替，丢弃前 10 次 Greater，
取后 20 次 Greater 的 Task 中位数。使用 application profiling，没有 kernel
replay，没有另插 Mul，没有用 wall/event time 替代官方 Task。

以下单次值保留 4 位小数；“均值”是两次应用中位数的均值，供 A/B 汇总使用，
不是把两次调用的所有样本混在一起重新计算官方分数。

### K：INT32 key10 direct multi-batch

SELF `(1280,1,1024)`，OTHER `(1280,30,1024)`，输出 39,321,600 个 bool。

| 包 | 第一次 Task µs | 第二次 Task µs | 两次均值 µs |
|---|---:|---:|---:|
| 原 e143 | 276.6555 | 276.0855 | 276.3705 |
| 同提交 OFF | 275.4955 | 275.6050 | 275.5503 |
| K-ON | 275.5455 | 274.3950 | 274.9703 |

K 比 OFF 平均少 **0.5800 µs，0.2105%**；比原 e143 少 1.4003 µs，0.5067%。
K 自身两次相差 1.1505 µs，大于它对 OFF 的平均差；单次后 20 样本的 MAD 为
0.730/0.410 µs。第一次 K 与相邻 OFF 基本相同，第二次略快，不能称为稳定收益。

独立运行时诊断确认 key10、blockDim=40，选择的是 K 安装目录中的 INT32 `.o`。
按已审计 Host 源码及 184 KiB 预算推导：run/tile=1024，periodRows=30，
batchRows=12，每个 period 是 12+12+6；每核 960 行，即 32 个完整 period。
这是**源码推导的 batch 几何**，没有动态读回 tiling struct 或逐 batch 地址轨迹。
K 在该几何中轮转两个完整 batch，尾 6 行固定最后。

该案例只裁决这个已知代理。本轮没有恢复隐藏 Case2 的真实 shape，也没有实测
较宽行、约五 batch 的 regime，因此不能把持平外推到所有 key10 几何。
但本轮没有出现晋级信号，按事先计划不扩展 materialized 回退损耗案例。

### F：FP32 dense 输入发出顺序

SELF/OTHER 均为 `(16384,1024)`，输出 16,777,216 个 bool。

| 包 | 第一次 Task µs | 第二次 Task µs | 两次均值 µs |
|---|---:|---:|---:|
| 原 e143 | 211.4440 | 211.9840 | 211.7140 |
| 同提交 OFF | 214.4445 | 211.8240 | 213.1343 |
| F-ON | 210.7545 | 214.4850 | 212.6198 |

F 比 OFF 平均少 **0.5145 µs，0.2414%**，却比原 e143 **慢 0.9058 µs，0.4278%**。
F 自身两次相差 3.7305 µs，OFF 自身相差 2.6205 µs；只引用 F 的第一次结果
会产生虚假乐观结论。单次测量内部 MAD 约 0.6–0.95 µs，也不能替代进程间对照。

独立运行时诊断确认 key0、blockDim=40，选择 F 安装目录中的 FP32 `.o`。
tile=4096 来自固定配方及 Host 源码。没有发现可用于替换 e143 的收益。

## 对象与加载身份

| 构建 | 与原 e143 相同的设备对象 | 改变的设备对象 |
|---|---|---|
| OFF | 五个全部逐字相同 | 无 |
| K | FP16、FP32、BF16、INT8 | INT32 |
| F | FP16、BF16、INT8、INT32 | FP32 |

```text
K INT32 17526a85a014081acc876494ba0d2aa964f120258bfed53981ee53256c0d2f32
F FP32  846ebfb4999dbd66d89404c9ded078d6c5eb6e1782370ce6b12dd8ddbce5aa2c
```

OFF/K/F 的 Host、opapi、opproto 共享库彼此相同，但与原 e143 的对应库有二进制
差异；生成的注册/安装文件也有差异。没有把这些差异直接假定为零影响，因此
保留了 OFF 独立测量。完整逐文件 SHA 和差异清单位于 `audit-*.json`。

原 wrapper 六个源文件保持原样，在当前 B4 重新构建同一 extension，全部测量
共用该 extension，并在每次运行前重新核对来源 SHA。没有改计时循环。

首个 e143 应用被旧加载审计拦下：进程同时映射了系统 vendor 和私有 vendor 的
`libcust_opapi.so`。这不是输出错误，也不能仅凭两份映射推断调用了错误 API。
该次没有纳入结果。修正方式是在全部计算结束后，通过 `RTLD_NOLOAD` 获取已加载
wrapper，调用其导出的原 `GetOpApiFuncAddr`（复用原静态缓存 handle），然后用
`dladdr` 核对 `aclnnGreaterGetWorkspaceSize` 和 `aclnnGreater` 的实际函数归属。
不预加载替代 API，不修改原 wrapper，不在计时窗口中做审计。

12 次有效应用均通过这两个函数的私有包绑定检查、安装目录内容不变检查，以及
最终完整输出的 `torch.equal(torch.gt(...))`。INT32 输入使用完整 signed INT32
取值范围的确定性随机数；FP32 使用确定性正态随机数。这是代表案例正确性，
**不是完整 dtype/广播/边界 correctness matrix**。

另有 K、F 各一次非计时 DEBUG 诊断，记录 runtime 选择的具体 binary 路径及
launch tiling key。它们与上述 12 次正常 profiling 分开；DEBUG Task 不参与比较。
诊断确认候选二进制选择，未直接抓取每条 MTE2/MTE3 的实际发出序列。

每类案例的 6 次正常应用中，已记录的两个输入及最后输出的虚拟地址恰好一致。
这不证明物理 HBM 页一致，也不证明全部 30 轮输出使用同一地址。Mul 工作张量
地址未在正常计时应用中捕获；原 wrapper 每轮重新创建输出，不能预设 allocator
生命周期。这一轮不把进程间波动武断归因于某个缓存 slice 或物理地址。

## 取舍与实际完成范围

- 完成 OFF、K、F 三次 B4 CANN 构建，两个代表案例共 12 次正式应用对照。
- 完成原黄金包身份、三份候选对象范围、实际 API 绑定和候选运行时选包检查。
- K/F 均未晋级，未再扫更多 shape、未追加 metric 矩阵、未运行完整 finalist
  正确性，也未生成推荐 OJ 提交的新 ZIP。
- `.run` 仍作为 **B4 实验构建产物**归档。它们不是已通过完整提交验收的成品。
- K 的影响包含运行时门禁、scalar/codegen、MTE2 和 MTE3 整套 batch 轮转。
  持平不意味着 L2/UB 不重要，也不证明物理带宽已到绝对上限。
- F 仅交换奇数逻辑核两路输入的发出先后；这次实现没有建立稳定性能收益。
- 继续使用 e143 原 ZIP。后续若有新的、能区分几何的证据，再重开针对性实验；
  本轮不靠更多相似排列追逐亚微秒差异。

## 本地证据入口

目录：`/Users/neo/Downloads/greater-stream-request-order-b4-20260909/`。

- `greater-request-order-b4-evidence-20260909.tar.gz`：原始 profile、运行时诊断、
  三份安装树及实验 RUN、官方 wrapper 来源/extension、构建配方和日志、源码
  bundle/54cae74 archive、原 e143 ZIP。
- `raw/summary.json`：汇总值与有效/无效应用清单。
- `raw/results.jsonl`、`raw/measurements/*/`：所有 30 个 Greater 原始 Task、
  median/MAD、CSV、实际绑定与输入地址。
- `raw/diagnostics/{key10-key10,fp32-fp32}/`：选包、key、blockDim 诊断，明确非计时。
- `raw/audit-{off,key10,fp32}.json`：对象及共享库差异。
- `raw/evidence-files-sha256.json`：1346 个文件逐项 SHA；已在本地解包复核全部通过。
- `README.md`：简短结论和实验 RUN 入口。

归档 SHA256：

```text
65968eb0c3cf12cc5c33ace37ff8787bf6c75669ba0f452854b7d18bae1702e5
```

服务器保留独立目录 `/cache/greater-stream-request-order-20260909`，未覆盖系统
vendor 或其他开发目录；磁盘充足，没有清理用户数据。
