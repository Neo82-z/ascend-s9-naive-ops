# Greater

目标语义：

```text
y = x1 > x2
```

首个 v0 的验收顺序：

1. 根据官方 S9 case 确认输入 dtype、shape/broadcast 与特殊值语义。
2. 写 host 侧 shape 推导和可解释的 tiling。
3. 写 `TPipe`/`TQue` 的 GM → UB → Vector → GM naive kernel。
4. 覆盖 `NaN`、`+Inf`、`-Inf`、相等值、尾块和非对齐长度。
5. 在 910B 上构建、安装、跑官方 accuracy。
6. 记录第一份 benchmark，之后再改 buffer、tile 或同步。

当前 correctness baseline：

- FP16 / FP32。
- PyTorch 风格的右对齐广播，最多 8 维。
- 单 AI Core、单 buffer。
- `TPipe` / `TQue` 管理 MTE2 → Vector → MTE3 依赖。
- 逻辑尾块只访问有效 GM 字节，Vector 计算长度在 UB 内对齐到 256B。
- 空 Tensor 在 kernel 分配 UB 或访问 GM 之前直接返回。

当前广播实现分为四层：

1. 同形状继续走已有的连续搬运快路径。
2. 任一输入只有一个元素时，在 UB 中 `Duplicate`，另一输入连续搬运。
3. `[M,N]` 与 `[N]` 一类连续后缀广播按周期分段 DMA 到 UB。
4. 其余广播用 host 生成的 output shape 与零步长 stride，在 kernel 中逐元素
   映射输入偏移，作为通用 correctness fallback。

第 4 层有整数除法、取模和 scalar GM 访问，目标是先覆盖未知 OJ case，并不是
最终性能实现。确认隐藏 shape 后，应优先把 `[M,N]` 与 `[N]`、连续维展开等模式
替换为 DMA + Vector 广播专用路径。BF16、INT32、INT8、多核和双缓冲仍待加入。
不兼容的 shape、超过 8 维的输入以及尚未支持的 dtype 会由 host tiling 明确拒绝。

源码约定：

```text
op_host/greater.cpp
op_host/greater_tiling.h
op_kernel/greater.cpp
```

当前 CMake 会对这些文件缺失给出明确错误。

在 910B 上安装本次构建的自定义算子，并让官方 Greater case 的
`custom_ops_lib` 可导入后，先运行正确性矩阵：

```bash
./scripts/test-greater-matrix.sh \
  --case-dir /path/to/case_910b/Greater \
  --quick

./scripts/test-greater-matrix.sh \
  --case-dir /path/to/case_910b/Greater
```

矩阵覆盖 FP16/FP32、空 Tensor、标量/行/列/跨 rank 广播、32B/256B
边界、单 tile、多 tile、逻辑尾块以及 NaN/±Inf。它只验证正确性；性能仍以
官方 runner 为准。
