# IndexAdd 止损轮：BF16 每次更新的向量累加

## 状态与范围

基于已提交的 `880f028d4259c10ec88cebbfc1d439042c77ccc8`；基线 ZIP SHA256 为 `739bc9d3acc5d440a0fa102ce99cdcfc98d04c2f01fd0747502842da9365c7ab`。优化前 OJ 为 8.63 / 61434.61 / 1167.80 / 528.62 / 77193.18 μs，总计 140332.84 μs。

2026-09-09 已完成 B4 编译、52 项正确性检查、原提交包/同提交 OFF/ON 对照和 ZIP
打包。BF16 resident/streamed 代理相对原包约快 94.94%/95.66%，官方 INT8 可见
案例通过。详见 [B4 实测与发布结果](2026-09-09-bf16-vector-b4-release.md)。
同日用户回报 OJ 五项均 Pass，Case3 1167.800→89.170 µs（-92.36%），总耗时
140332.840→139390.920 µs（-0.67%）。Case2/5 无实质改善，占剩余总耗时 99.55%；
**已触发下文第 4 条止损判据，保留候选并冻结开发。**
本轮不改索引组织，只验证 BF16 Scalar 逐元素更新是否形成主要开销；下文保留原计划。

历史 key1 放大探针对两个大 Case 有明显响应，但没有证据证明它们一定使用 BF16。因此只能证明这个分支的本地收益，不能凭此宣称 OJ 命中。

## 改动

开关 `ASCEND_S9_INDEX_ADD_BF16_VECTOR_ACCUMULATE` 默认 OFF。

原 destination-owned key1/key3/key5 的 BF16 `AccumulateIndexItem` 对 inner 的每个元素执行两次 GetValue、标量加法和一次 SetValue。候选将每个源更新切为最多 256 个元素：

```text
BF16 destination → FP32 lhs
BF16 source      → FP32 rhs
FP32 lhs += rhs
FP32 lhs → BF16 destination，CAST_RINT
```

保持索引原始顺序和逐更新舍入。不能跨多个重复 index 更新保留 FP32 累加器，例如 `0 + 256 + 1 - 256` 逐步 BF16 舍入的结果为 0，跨更新 FP32 累加后转换会得到 1。

两个 FP32 槽合计 2 × 256 × 4 = 2048 B，从原 Host 已预留的 8KiB 中取用，仍保留 6KiB 余量；物理 UB 超过 160KiB 预算的部分保持额外余量。原索引容量、axis/inner tile、分核和路由均不变。尤其避免为临时区缩小 tile 后，在 resident 临界点反而进入 Scalar fallback。

INT8、INT32、FP16、FP32 计算分支不变；scalar fallback 和 source-owned 研究路径不新增 BF16 实现。没有改原 L2 设置、原子写策略或重复索引顺序。

官方依据：[CANN 8.5 Cast](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/850/API/ascendcopapi/atlasascendc_api_07_0073.html) 的 Atlas A2 类型表支持 BF16→FP32 CAST_NONE，以及 FP32→BF16 CAST_RINT。实际舍入、subnormal/overflow 行为仍须 NPU 测试验证，不能由 API 可编译性替代。

## 验证

- 实际 Host planner 的 UB 扫描：开关 OFF/ON 各 4936 个合法计划，包含低 UB、resident index 临界值、长 index、inner tile 尾部、向量筛选 scratch；两者合法计划集合和 tiling 相同。
- 既有 IndexAdd CPU 模型 3 项通过。
- metadata 配置与构建通过。
- 新 `check_bf16_vector_device.py` 提供 12 项设备检查：resident、streamed、重复密集、255/256/257 chunk 边界、跨 8192 inner tile、空 index、正负舍入反例、subnormal 和极值。除 NaN payload 外要求逐位一致，不能用宽松 allclose 掩盖逐更新舍入变化。该设备脚本尚未执行。

本地应指定 CPU 测试模块：`PYTHONPATH=operators/index_add/tests python3 -m unittest test_bf16_vector_plan test_tiled_model -v`。对整个目录执行 discovery 会导入既有 `test_streamed_filter_device.py`，当前 Mac 缺少 torch/NPU 环境，实际尝试在 import torch 处失败；不能把全目录 discovery 记成通过。

## 止损判据

仅进行这轮 BF16 向量化验证：

1. 先构建基线/候选并通过原基础矩阵和新 12 项检查。若只有极值/非正规数出现差异，要明确隔离并解释；未解决前不能作为完整生产候选。
2. 在同一设备、同一未修改官方 Mul→IndexAdd 桥接下，对 resident `[1,2048,128], Q=4096` 和 streamed 同 shape/Q=32768 做 ABBA；额外检查长 inner 和重复密集控制。
3. 本轮将两个 BF16 代理的 Task 改善至少 20%、ABBA 两种顺序一致作为继续打包的目标门槛。这是投入判据，不是当前预测值。达不到且无明确测量异常时结束本轮，不转去队列深度、L2 或更多索引快路径。
4. 即使代理大幅改善，仍要说明隐藏 Case2/Case5 dtype 未知；只有 OJ 结果才决定继续投入。若 OJ 两个大 Case 仍不动，冻结 IndexAdd。

本轮不自动提交 OJ，也没有生成未经实机验证的新 RUN/ZIP。

## 构建与检查入口

使用 CANN 8.5.0、ascend910b，分别用独立 build/安装目录构建：

```text
control:   ASCEND_S9_INDEX_ADD_BF16_VECTOR_ACCUMULATE=OFF
candidate: ASCEND_S9_INDEX_ADD_BF16_VECTOR_ACCUMULATE=ON
共同设置: ASCEND_S9_OPERATOR=index_add
          ASCEND_COMPUTE_UNIT=ascend910b
```

两者 `binary`/`package` 构建、私有目录安装后，用每个安装包自身的 `libcust_opapi.so` 和相应私有 OPP 环境启动新进程：

```bash
python3 operators/index_add/tests/check_bf16_vector_device.py \
  --extension-dir "$INDEXADD_BRIDGE_DIR" \
  --opapi "$INDEXADD_VENDOR_DIR/op_api/lib/libcust_opapi.so"
```

桥接需接受 `(self, index, source, dim)`；性能测试沿用未改动的官方 30 次 Mul→IndexAdd 桥接。仅指定 `--opapi` 不能代替对应私有 OPP 的环境配置。
