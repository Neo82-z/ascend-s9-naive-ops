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

源码约定：

```text
op_host/greater.cpp
op_host/greater_tiling.h
op_kernel/greater.cpp
```

这些文件会在 v0 实现时加入；当前 CMake 会对缺失文件给出明确错误。
