# IndexAdd BF16 止损轮：B4 验证与发布

已打包 `51eed5990a11141b48b4655561ebe545b94a9b5f`，显式开启
`ASCEND_S9_INDEX_ADD_BF16_VECTOR_ACCUMULATE=ON`。实际 kernel/Host 未在本轮
修改；通过验证的 RUN 直接封入 ZIP，没有重新编译。

基线为用户上一轮原 ZIP（源码 `880f028`）；另构建同提交 OFF。两份源码从本地
bundle 上传，服务器无需访问 GitHub。实测 Ascend910B4、CANN 8.5.0，NPU 6 / torch
device 0。全部设备工作串行执行，任务结束时设备空闲且健康。

## 性能

使用未改动的原官方 30 次 Mul→IndexAdd wrapper。每个应用依次运行 resident、
streamed 两个案例，每个案例都有独立的 30 对任务；CSV 按时间戳核对。每次去掉
前 10 次 IndexAdd，取后 20 次 Task 中位数。无 kernel replay。

顺序：previous→OFF→ON→ON→OFF→previous。每格为两个独立应用中位数的均值。

| BF16 代理，self `[1,2048,128]`，dim=1 | 原 ZIP µs | OFF µs | ON µs | 相对原包 |
|---|---:|---:|---:|---:|
| resident，Q=4096 | 731.415 | 731.380 | 37.001 | **-94.94%** |
| streamed，Q=32768 | 5802.991 | 5802.851 | 251.680 | **-95.66%** |

source 为 `[1,Q,128]`，index=`arange(Q)%2048`。数据是确定性 BF16 随机数，
CPU `torch.index_add` 作逐位参考。每次应用检查完整输出，两个 ON 中位数分别为
36.781/37.2205 µs 和 251.865/251.495 µs，收益明显大于重复测量波动。

该结果支持 BF16 逐元素 Scalar 更新是这两个代理的重要开销。候选把每个更新
改为最多 256 个元素的 Cast/Add/Cast，仍在**每次索引更新后**回到 BF16；没有
合并多个重复 index 的 FP32 累加，也没有改变索引遍历顺序或 tiling。

额外执行原官方 INT8 可见 Case1，同样的 NumPy 随机种子和官方测试脚本：

| 包 | Task 中位数 µs | MAD µs |
|---|---:|---:|
| 原 ZIP | 9.220 | 0.210 |
| 候选 | 8.840 | 0.200 |

两次均通过官方结果校验。此处只有一次前后对照，用来检查明显回退，不把约
0.38 µs 的差异宣传为新的 INT8 优化。

## 正确性与身份

- 基础五 dtype/广播维度/重复索引/空输入矩阵：30 项。
- BF16 专项：12 项，覆盖 resident、streamed、重复密集、255/256/257、长 inner、
  空 index、正负逐次舍入反例、subnormal 和极值。除 NaN payload 外要求逐位一致。
- 长 inner 与分散/集中索引的额外覆盖：10 项，逐字节一致。

合计 **52/52**，另加上述官方可见 Case1。基础矩阵沿用原 dtype 容差，不能称为
52 项全部逐位校验；BF16 专项与额外覆盖采用更严格的比较。

ON 与同提交 OFF 比较，仅 BF16 设备对象改变；INT8、INT32、FP16、FP32 四个
`.o` 逐字相同。OFF 与原 ZIP 的设备对象并非逐字相同，因此原 ZIP 仍独立参与
计时；两个 BF16 代理上，OFF 与原包性能相近。

每次性能应用均核对原 wrapper 来源和 extension SHA、私有安装目录不变，结束后
通过原 `GetOpApiFuncAddr` 缓存 handle 与 `dladdr` 验证 IndexAdd 两个 API 函数
绑定到所选包。没有把“磁盘上有某个 RUN”当成加载证明。

最终 ZIP 检查 CRC、唯一顶层目录、唯一 RUN、RUN SHA、所有 op_host/op_kernel
源文件 SHA；RUN 内嵌 kernel 源码与公开源码一致。

```text
ZIP d224959f34dd0d0a8cf3c0d08af8567fe34b3efb004355beba690b3483507523
```

包：`/Users/neo/Downloads/transpose-indexadd-b4-20260909/release/index_add.zip`。
同目录 `release-manifest.json` 记录实际构建提交、开关、RUN SHA 与检查路径；
`performance-summary.json` 保存逐次中位数，单列最终匹配原包对照，避免混算阶段。
原始日志、CSV、构建/安装树、官方桥接来源、源码 bundle 均在
`transpose-indexadd-b4-evidence-20260909.tar.gz`，已在本地解包核验。

## OJ 边界

本轮没有提交 OJ，也没有证据确定隐藏 Case2/Case5 使用 BF16。新路径只覆盖
destination-owned key1/key3/key5 的 BF16 更新；scalar fallback 和 source-owned
路径没有加入此实现。如果 OJ 两个大 Case 属于其他 dtype 或路径，可能仍不动。
不能把本地约 20×/23× 的代理加速直接当作 OJ 总分预测。

达到本轮止损门槛，适合提交一次 OJ 裁决。若两个大 Case 仍无响应，再冻结
IndexAdd；不基于这轮代理结果扩展更多缓存、分桶或索引快路径。
旧 ZIP 保留在证据的 `upload/index_add-previous.zip` 中。
