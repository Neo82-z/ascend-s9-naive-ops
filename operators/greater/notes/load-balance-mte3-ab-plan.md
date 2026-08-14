# Greater INNER_RUN 负载与 MTE3 A/B 计划

## 已知证据

上一轮 `pipeline` profiling 暴露了两个互相独立的问题：

- `760x8193` 相比 `760x8192` 只多 `760` 个元素，却从单 segment
  变为 `8192 + 1` 两个 segment；旧调度把 full 和 tail 分给不同核，
  AIV core spread 达到约 `78.5%`。
- `2024x3000` 的 FP16 非对齐输出中，MTE3 平均约占 AIV 时间的
  `52%`；对照 `2024x3072` 约占 `40%`。这说明逐行非对齐搬出和
  逐行队列生命周期值得单独验证。
- `40x3072`、`80x3072` 的 core spread 接近 `90%`，不能仅凭大 shape
  使用满 40 核；但 `2024x3072`、`760x8192` 等大任务仍可能需要 40 核。

## 本轮改动

1. 二维 row tile 改为 quotient/remainder 均分，所有有效核的行数差不
   超过一行。
2. row tile 数不再除以 segment 数。`760x8193` 会生成
   `40 row tiles x 2 segments`，每核连续领取同一 row tile 的 full+tail。
3. 增加 INNER_RUN 专用 core cap：`0/14/27/40`，不影响其他 tiling key。
4. 增加实验性 MTE3 batch rows：`1/4/8`。仅 FP16/FP32、单 segment、
   scalar-contiguous 且连续输入能跨行复用时启用；默认 `1` 保持原行为。

## 实验顺序

一次只改变一个变量：

1. 先保留一份 v7 干净基线证据。
2. `core0-mte3r1-*` 与 `core40-mte3r1-*` 都跑 `balance` 和 `core`；比较
   kernel/key/blockDim，确认默认值等价，再验证 8192/8193/10000 与多
   period 反例。
3. `core14/27/40-mte3r1` 跑 `core`：按两个大 shape 的 Task 中位数之和
   选择最快 cap；差距在 3% 内时取核数更少的候选。
4. 使用第三步选中的 core cap，分别以 `mte3r1/4/8` 跑 `mte3`。
5. 候选配置必须再跑完整 correctness matrix，才可形成提交包。

构建脚本会把每个变体安装到独立目录，不覆盖正式 `.local-opp`：

```bash
./scripts/build-greater-experiment.sh 40 1

# 原样执行构建结束时打印的唯一 source 命令，例如：
# source /home/ma-user/work/ascend-s9-naive-ops/build/greater-910b-core40-mte3r1-<UTC>-<PID>/experiment.env

case_dir="$PWD/third_party/official-s9/算子挑战赛S9赛题/case_910b/Greater"
./scripts/profile-greater-case2.sh \
  --case-dir "$case_dir" --suite balance
```

在 v7 干净 worktree 中可用
`ASCEND_S9_EXPERIMENT_LABEL=v7-baseline ./scripts/build-greater-experiment.sh 0 1`
给基线设置可读前缀。脚本会继续附加 UTC 时间和进程号，因此不同
构建不会重复实验 ID，也不会复用 build/install 目录。
如果不加载 `experiment.env`，profile、trace、correctness 和官方五 case
脚本也会为 `default/manual` 后缀自动添加 UTC 时间与进程号；但正式 A/B
必须加载对应构建生成的环境文件，才能让证据与实际 OPP 一一对应。

每个 profile 点默认独立采集 5 次并生成 `profile-summary-medians.csv`。
多个变体跑完后用以下脚本固化判定，参数是各变体的 median CSV：

```bash
./scripts/evaluate-greater-experiments.py equivalence CORE0.csv CORE40.csv
./scripts/evaluate-greater-experiments.py balance CORE40-BALANCE.csv
./scripts/evaluate-greater-experiments.py core CORE14.csv CORE27.csv CORE40.csv
./scripts/evaluate-greater-experiments.py mte3 R1.csv R4.csv R8.csv
```

核数实验只改第一个构建参数并运行 `--suite core`；MTE3 实验固定选中的
核数，只改第二个参数为 `1/4/8` 并运行 `--suite mte3`。最终候选用同一个
`ASCEND_S9_LOCAL_OPP_ROOT` 运行：

```bash
ASCEND_S9_LOCAL_OPP_ROOT="$build_dir/installed-opp" \
  ./scripts/test-greater-matrix.sh --case-dir "$case_dir" --large
```

## 判定标准

- 8193：先看 spread 是否从约 `78.5%` 明显下降，再看 Task Duration；
  只降低平均时间但仍有明显长尾，不算调度问题解决。
- 核数：以 Task Duration 为主，spread 为解释指标。不同规模的最优核数
  不一致时，应在 host tiling 中做规模阈值，而不是固定成一个 cap。
- MTE3：要求两个方向的 `2024x3000` Task Duration 与 MTE3 time 都下降，
  且 `2024x3072` control 回退不超过 5%；只看到 ratio 下降不能视为成功。
