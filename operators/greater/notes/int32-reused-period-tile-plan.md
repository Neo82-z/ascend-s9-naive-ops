# INT32 reused-contiguous period-tile 设计

## 已知问题与设计边界

官方黑盒探针已经把高耗时 Case2 收敛为：

```text
INT32 -> key 9 -> reused-self
      selfRowStep == 0
      otherMode == CONTIGUOUS
      otherRowStep != 0
```

对称的 reused-other 布局属于同一个合法 layout class，也必须由同一套模板
覆盖。新路径按广播状态、dtype、stride 和 UB 预算选择，不识别任何具体 shape。

第一轮只改变数据流：

- 保持当前 `ComputeExactInt32Vector` 的实现和调用次数不变；
- 保持 blockDim、`tileLength`、segment 划分和 core/period 分工不变；
- 把变化输入的逐行 MTE2 合并为多行二维 MTE2；
- 把逐行 VECOUT 生命周期和 MTE3 合并为多行批量写回；
- 所有 queue depth 保持 1，不做预取，不引入 double buffer。

因此第一轮若产生收益，可以归因于 transaction、queue lifecycle 和行循环
粒度；不能归因于 INT32 比较算法或流水重叠。

## key9 内的单 buffer 批处理

第一轮不增加 tiling key。Host 继续选择 key9，只通过
`innerRunBatchRowCount=2` 表示严格门禁已经通过；默认值 1 保持原 row
executor。Device 在已经存在的 reused-self/reused-other 对称路由内选择同一个
`ProcessSingleBufferedReusedInnerRunRows<ReusedSide>` 模板。

现有 key 10/11 仍是 FP16/FP32 的双 buffer period tile；INT32 key9 的三个
queue depth 都为 1，但变化输入和输出的单个 slot 各容纳两行。queue depth 和
一个 slot 的行数是两个独立概念。

## Host 选择契约

候选必须同时满足：

- dtype 为 INT32；
- self/other 的 inner-run mode 都是 CONTIGUOUS；
- 恰好一侧 `periodRowStep == 0`，另一侧 `periodRowStep != 0`；
- `changingRowStep >= innerRunLength`，相邻行不重叠；
- `(changingRowStep - innerRunLength) * sizeof(int32_t)` 可由二维
  `DataCopyPad` 的 `srcStride` 表示；
- 对多 segment，`innerRunLength - validLength` 可由 UB→GM
  `DataCopyPad` 的字节级 `dstStride` 表示；
- period 和每核稳定工作量至少容纳 2 行；
- 在当前 `tileLength` 不变的前提下，固定 `batchRows=2` 通过 UB 预算。

第一轮不为了启用 batch 主动缩小 `tileLength`，也不搜索 4/8 行。缩小 tile
会增加 segment 数和 exact compare 调用次数，破坏单变量归因；batch 2 不合法
时保留 key9 的单行 executor。

令 `L=tileLength`、`B=batchRows`，INT32 single-buffer period 的已知 UB 预算为：

```text
reused input queue        = 4L
changing input queue      = 4BL
output queue              = B * AlignUp(L, 32)
common compare buffers    = 4L + AlignUp(CeilDiv(L, 8), 32)
exact INT32 buffers       = 18L + 3 * AlignUp(CeilDiv(L, 8), 32)
```

总量必须不超过当前已验证的 `128 KiB` fast-path 上限，并由 CANN compiler UB
report 再做最终门禁。这里的 `L` 以元素计；output 为一字节 bool。

## Device mainloop

一个 work 仍是 `InnerRunTileWork`：它不跨 core range、period 或 segment。
single-buffer executor 只把 work 内相邻逻辑行组成 batch：

```text
load reused row once

for each batch in tile.rowCount:
    2D MTE2 changing rows -> one VECIN slot
    EnQue / DeQue once
    Alloc one B-row VECOUT slot
    for each row in batch:
        existing ComputeExactInt32Vector once
    Free changing slot once
    EnQue output once
    2D MTE3 B rows -> compact GM output

free reused row
```

尾 batch 使用实际 `currentRows`。二维 MTE2 每个 block 只读取
`validLength * sizeof(int32_t)`，UB-only padding 和 row pitch 不能导致 GM 越界；
二维 MTE3 每行只写 `validLength` 个 bool，并用 `runLength`
作为 GM 行距，因而多 segment 不会紧密覆盖下一行。batch=1 尾部也走
相同生命周期。

## 正确性与回退矩阵

Host model 和真机 matrix 至少覆盖：

- reused-self / reused-other 对称布局；
- FP16、FP32、BF16、INT8 保持原 key，不进入新 Policy；
- INT32 full batch 2/4/8 与 1/3/5/7 行尾 batch；
- period 起点、终点和 core range 边界；
- `rowStep == runLength` 与带 gap 的 `rowStep > runLength`；
- 单 segment、多 segment、32B 非对齐 valid tail；
- INT32_MIN、INT32_MAX、异号、同号和相等值；
- 两侧都复用、两侧都变化、scalar mode、UB 不足和 stride 不可表达时回退 key 9；
- 每个输出元素恰好写一次，任何 batch 都不跨 period 或 core。

`innerRunBatchRowCount=1` 必须继续保留原 key9 fallback。候选通过五 dtype CANN
compile probe 与完整 correctness matrix 后才能 profile。

## A/B 与保留条件

第一轮 A/B 只比较 feature OFF/ON：

- 两个 INT32 reused-contiguous 对称 probe，各独立 profile 5 次取中位数；
- Host model 必须验证候选写入 batch 2、基线保留 batch 1；两者 tiling key 都是 9；
- 两个方向 Task Duration 都下降；
- INT32 Vector/exact-compute 调用次数不变，Vector active time 不应出现结构性增加；
- MTE2、MTE3、Scalar/queue 相关开销应与 transaction 数减少方向一致；
- INT32 per-row key9、FP16 key10/11 和短 tensor control 回退不超过 5%；
- 正反序运行都满足以上条件才保留。

本轮不采 instruction trace。只有 Task 明确下降且 stage 证据符合设计时，才对
保留候选采一份最小 trace，避免再次让 simulator trace 占满磁盘。

第二轮才单独修改 `ComputeExactInt32Vector`。数据流和计算不可在同一个提交中
同时改变。
