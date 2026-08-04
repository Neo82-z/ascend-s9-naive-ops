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
- `self` 与 `other` 同形状。
- 单 AI Core、单 buffer。
- `TPipe` / `TQue` 管理 MTE2 → Vector → MTE3 依赖。
- 逻辑尾块只访问有效 GM 字节，Vector 计算长度在 UB 内对齐到 256B。

广播、BF16、INT32、INT8、多核和双缓冲将在基线通过后逐项加入。当前
host tiling 会拒绝尚未实现的广播与 dtype，不允许静默产生错误结果。

源码约定：

```text
op_host/greater.cpp
op_host/greater_tiling.h
op_kernel/greater.cpp
```

当前 CMake 会对这些文件缺失给出明确错误。
