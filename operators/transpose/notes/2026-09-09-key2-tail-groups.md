# Transpose 主线：key2 尾行写回与安全分组合并

## 状态

2026-09-09 已完成 B4 构建、144 项正确性检查、分层性能对照与 ZIP 打包。
源码开关仍默认关闭，发布 RUN 显式开启 tail store 和 coalesced groups。
跨矩阵分组代理相对原提交包约快 48.57%；普通尾行未显示收益。
同日用户回报 OJ 五项均 Pass：总耗时 3736.290→2114.424 µs（-43.41%），
Case5 2674.050→1030.592 µs（-61.46%）；Case2 +9.158 µs，需单独复核。
详见 [B4 实测与发布结果](2026-09-09-key2-b4-release.md)。下文保留原设计及验证计划。

基线源码为 `cdb69c7363eb27e8a3f3c0106a067b674fd35b50`，开启 `ASCEND_S9_TRANSPOSE_GENERAL_RECTANGLES=ON`，对应已提交 ZIP SHA256 `5b0e17c5f2d4911c12582c66de8f9ecf2075e77195143bf364f3962100e5f7a1`。
优化前 OJ：8.24 / 40.99 / 595.31 / 417.70 / 2674.05 μs，总计 3736.29 μs。历史 route census 将 Case5 定位为 key2；Case5 的 dtype、矩阵尺寸和尾部形态仍未知。

本轮集中改 key2。Case3 使用的 key4 矩形计算和写回分支保持原算法，继续开启已有 general rectangles。

## 第一项：二维 DMA 处理未对齐尾行

旧 `CopyOutput` 检查 `(roundHigh - highLength) % dataBlockElements == 0`。不满足时，逐个输出行调用一次 DataCopyPad。

UB→GM 的 DataCopyPad 会先按 32B 向上取整消费源块；显式 srcStride 计算从这个物理边界之后开始。新公式是：

```text
consumed = AlignUp(highLength * sizeof(T), 32)
srcStrideBlocks = (roundHigh * sizeof(T) - consumed) / 32
```

例如 FP32 尾行只有 1 个元素，5HD 给它 16 个元素的 UB 行距：硬件先消费一个 32B 源块，再跳过一个 32B 源块，下一行恰好从 64B 开始。原实现却因为逻辑空隙 60B 不整除 32 而退化成逐行命令。

开启 `ASCEND_S9_TRANSPOSE_KEY2_BATCHED_TAIL_STORE=ON` 后，合法的整个低轴组只需一条二维 MTE3 命令。GM 逻辑写入字节、行距、尾部和所有权均不变；目的地址间隔超过 UINT32 的情况仍逐行处理。`Rectangle=true` 的 key4 不受该开关影响。

这减少的是软件提交的 DMA 命令数，不应直接等同于底层总线事务同比减少，也不能直接外推 Task 收益。

依据：[CANN 官方非对齐数据搬运说明](https://www.hiascend.com/developer/techArticles/20250627-1)，其中 UB→GM 示例明确区分补齐后的源步进与 GM 的逻辑有效长度。

## 第二项：合并跨矩阵边界的安全输出组

当多个矩阵的边界不落在 32B 边界上，现有 key2 使用 flat output-row ownership，最小组为 `q = 32 / gcd(32, matrixRows * sizeof(T))`。旧实现同时把这个最小安全组当成每个任务的全部工作量。

新 `ASCEND_S9_TRANSPOSE_KEY2_COALESCE_OUTPUT_GROUPS=ON` 仅改变这类分支：按原 94KiB 槽容量、1024 最大高轴 tile，以及每 AIV 四个任务的均衡目标，将若干个 q 合并。分组边界仍是 32B 对齐的；一个任务跨矩阵时沿用原有分段和地址计算。

- UB 仍为输入 94KiB + 输出 94KiB + 地址表 1KiB，共 189KiB；无额外张量。
- DMA tile 仍受原容量限制。5HD 多 repeat 的输入行距还按所安装 CANN API 的 srcRepStride 字段类型上界限制，避免分组加宽导致字段截断。
- 只扩大同一任务拥有的连续输出组，矩阵边界仍分段处理。
- 新 tiling 字段 `matrixFlatGroupRows` 放在结构末尾；Host/Device 必须一起重新构建，不能混用旧 tiling SO 和新 kernel。
- 模型检查覆盖基线与候选，两者实际使用核数相同。

例如 FP16 `[2,257,131071]` 的最小安全组是 16 行；按 UB 容量可合并到 176 行。完整段的输入连续块可从 32B 扩大到 352B。该例只是物理计划示例，不是隐藏 Case5 的 shape，也不是实测带宽。

如果 Case5 是单个大矩阵，这个分组合并分支不会命中；第一项尾行写回仍可能适用。如果它没有相关尾部，两项都可能没有收益。不能仅凭 key2 标签提前判定命中。

## 本地验证

- `test_pitched_store_device_model.py`：直接抽取实际 Device `CopyOutput` 函数，按 CANN 的源补齐规则执行字节级 DMA 模型。基线/候选各 1344 组，检查有效字节、无重复写、UB 边界、超大 GM 间隔和命令数。包括 key4 控制。
- `test_coalesced_matrix_groups.py`：抽取实际 Host 分组函数和 Device flat ownership 循环。每个开关配置、每种 8/16-bit repeat 字段模型各 180 组，检查完整 permutation、无遗漏/重复、跨核 32B 块互斥、核数和 UB 上限。
- Transpose 全部 `test_*.py`：9 项测试方法通过。
- CMake metadata 配置和构建通过。

以上不模拟实际 TransDataTo5HD 运算，也不替代 CANN 编译、NPU 内存检查及 bit-exact 验证。

## 实机验证顺序

1. 使用同一份候选源码分别构建 control（两开关 OFF）、tail（仅 tail ON）、combined（两开关 ON）；三者均 GENERAL_RECTANGLES=ON。若要最终 OJ 对照，再核对原已提交包。
2. 每个独立安装目录运行基础矩阵、扩大覆盖、特殊位模式，以及 `check_matrix_tail_device.py --large`（60 个 dtype/shape 组合）。
3. 官方桥接维持 30 次 Mul→Transpose；计时取后 20 次目标 Task 的中位数，ABBA 两种顺序分别记录原始 CSV。
4. 至少比较：FP16 `[4097,8192]`、FP16 `[257,131072]`、FP16 `[2,257,131071]`、INT8 `[2,257,65535]`。控制为对齐 `[4096,8192]` 和 key4 `[64,257,128] / [2,1,0]`。
5. 只保留正确、双顺序有稳定收益且控制没有明显回退的组合。没有实机结果前不打包成生产候选，不预报 Case5 微秒数。

## 构建与检查入口

使用 CANN 8.5.0、ascend910b，三个变体使用独立 build/安装目录：

```text
共同设置: ASCEND_S9_OPERATOR=transpose
          ASCEND_COMPUTE_UNIT=ascend910b
          ASCEND_S9_TRANSPOSE_GENERAL_RECTANGLES=ON

变体        KEY2_BATCHED_TAIL_STORE    KEY2_COALESCE_OUTPUT_GROUPS
control     OFF                       OFF
tail        ON                        OFF
combined    ON                        ON
```

表内两个开关均带完整前缀 `ASCEND_S9_TRANSPOSE_`。`binary`/`package` 构建、私有目录安装后，使用各自私有 OPP 环境启动新进程：

```bash
python3 operators/transpose/tests/check_matrix_tail_device.py --large \
  --extension-dir "$TRANSPOSE_BRIDGE_DIR" \
  --opapi "$TRANSPOSE_VENDOR_DIR/op_api/lib/libcust_opapi.so"
```

桥接需接受 `(input, permutation, output_shape)`；计时沿用 `scripts/profile-transpose-application.py`。仅指定 `--opapi` 不能代替对应私有 OPP 的环境配置。
