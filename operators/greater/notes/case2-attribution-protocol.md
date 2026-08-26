# Case2 attribution protocol

这套协议先回答“哪类物理 workload 仍在贡献 Case2”，不把 B1 的绝对时间外推到
B4，也不新增 Device executor。

## 固定身份

- accepted golden package reference：`1b433082be17548b7ba94a798ae80e99b9f17d73`；
- attribution tooling/source：`703e680`；
- baseline build：同一 source，`INT32_MAX_TILE_ELEMENTS=4096`；
- candidate build：同一 source，`INT32_MAX_TILE_ELEMENTS=0`（strict planner）；
- CANN 与 ops：8.5.0；
- 官方评测目标：Ascend910B4，40 AIV，96 MiB 标称 L2；
- B1 只做机制与相对 A/B：48 AIV，192 MiB 标称 L2；
- warmup=20，stream-event samples=50，仅用于 launch/dispatch 诊断；
- Pipe/L2/Memory 各自独立采集，不把 profiler replay 时间与 event 时间混算。

`capture-ascend-capabilities.py` 在每轮直接调用
`aclGetDeviceCapability()` 保存 AIC/AIV/L2。只要 SoC、AIV、L2、CANN、build SHA 或
cache state 不同，就不能进入同一个绝对时间组。

## 两种 cache 状态

`greater-only` 直接执行 Greater。`mul-precondition` 先对同一对输入执行一次广播 Mul，
再记录 start event，因此 Mul 不进入 event 区间，但它产生的 cache 状态会保留。start
event 早于 Host 侧 custom-op 调用，所以该区间还包含 tiling/dispatch 期间的 stream idle
gap；它不是 Greater kernel task time，只能作同进程 launch/stream 诊断。

```bash
event_jsonl=/cache/ma-user/greater-case2-events.jsonl
cd "$case_dir"
python3 "$repo/operators/greater/tests/benchmark_large_shapes.py" \
  --case case2-attribution \
  --task-event-samples \
  --cache-state both \
  --warmup 20 \
  --iterations 50 \
  --jsonl-output "$event_jsonl"
```

## 路径与 pipe 采集

profile suite 固定为 11 个 probe，覆盖 key9 的短 run、多行；长 run、少行；多 segment；
scalar control，以及 FP16/FP32 dtype/repeat controls。

```bash
export ASCEND_S9_PROFILE_REPEATS=5
export ASCEND_S9_PROFILE_WARMUP=5
export ASCEND_S9_PROFILE_METRICS=PipeUtilization
./scripts/profile-greater-case2.sh --case-dir "$case_dir" --suite case2-attribution
```

L2Cache 与 Memory 应作为独立 profile 重跑代表点。正式 `task_us` 使用 msprof 选中的
Greater Task Duration；stream-event median 单独保存，不参与 kernel 累计归因。

## 归因表

```bash
python3 scripts/report-greater-case2-attribution.py \
  --output-dir /cache/ma-user/greater-case2-attribution \
  --profile-csv "$median_summary" \
  --event-jsonl "$event_jsonl" \
  --capability-json "$profile_root/device-capabilities.json" \
  --cores 40 \
  --ub-kib 192 \
  --int32-tile-elements 4096
```

输出逐 shape 保存：dtype/broadcast、模型与实测 key、blockDim、inner run、logical rows、
period、segment、tile、batch/UB cap、fast/full-batch coverage、逻辑 footprint、task
median/MAD、Scalar/MTE2/Vector/MTE3 与 L2 hit（可用时）。

调用次数默认只能写 1，并标记为 `default-one`；只有获得真实 runner 调用清单后，才用
`label,call_count` CSV 覆盖并解释 `cumulative_task_us`。不得把本地 11-shape suite
冒充隐藏 Case2 的 shape 构成。

## 进入 9A 实现的门槛

只有同时满足以下条件才实现新的短-run executor：

1. B4 上实际 key 与模型 key 一致；
2. 慢点集中在 `innerRunBytes` 小、`logicalRows` 多的 9A 类，而不是 9B control；
3. `estimatedDmaCount`、MTE2/MTE3 active 或 queue issue 至少一项随 batch=1/2/4
   呈可解释下降；
4. cache 两状态不会翻转结论；
5. UB planner 从容量反解 batch，且 period、core chunk、DMA stride 都合法。

之后仍按 single-buffer batch=1/2/4，再到 double-buffer batch=1/2 的顺序做同机 A/B。
