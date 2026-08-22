# INT32 tileLength × batchRows 设备校准

## 问题

P2 shadow planner 在 `80 x 8 x 9001` one-side-reused INT32 key9 布局上找到
一个静态严格支配点：生产选择为 `tile4096/batch2`，候选为
`tile2048/batch4`。两者使用相同 UB-Broadcast-flat executor、40 AIV、六阶段
Max/EQ lowering 和广播语义；候选的模型 MTE2 calls 不变，MTE3 与 six-stage
chains 从 960 降到 800。

静态调用数不能推出硬件时延。更短 tile 会把每个 run 的 segment 从 3 增到 5，
可能损失流水、重复搬运 reused row 或增加固定控制。因此先做隔离 A/B，不把
shadow policy 写入生产动态 planner。

## 实现边界

`ASCEND_S9_GREATER_INT32_MAX_TILE_ELEMENTS` 是默认值为 0 的 Host-only 实验
参数：

- `0`：保持生产 tile 选择，目标布局得到 `4096×2`；
- `2048`：仅限制 INT32、contiguous/contiguous、恰好一侧跨行复用的 INNER_RUN；
  现有 UB planner 自动得到 batch 4；
- 不新增 tiling key、tiling data、Device executor 或同步；
- 不影响其他 dtype、scalar INNER_RUN、两侧都变化/都复用或 GENERAL。

## A/B

运行：

```bash
case_dir="$PWD/third_party/official-s9/算子挑战赛S9赛题/case_910b/Greater"

ASCEND_S9_EXPECTED_PHYSICAL_SOC=Ascend910B4 \
ASCEND_S9_GREATER_ARTIFACT_ROOT=/cache/ma-user/ascend-s9-naive-ops \
  bash ./scripts/run-greater-int32-tile-batch-ab.sh \
    --case-dir "$case_dir" \
    --order baseline,candidate
```

controller 会构建两个同 commit 变体，基线跑两个目标 correctness，候选跑完整
`--large` matrix，再对以下四个 probe 各 profile 5 次：

- `80x8x9001` reuse-other；
- `80x8x9001` reuse-self；
- `2024x30x100` reuse-other control；
- `2024x30x100` reuse-self control。

评估器强制检查同一 commit/toolchain/hardware、key9、40 AIV、五次中位数和唯一
配置差异。只有两个目标 Task 都至少下降 8%、两个 control 最大回退不超过 5%、
目标 core spread 不超过 20% 才保留候选。首轮通过后，再以
`--order candidate,baseline` 做反序复验；首轮未通过则停止，不实现动态 policy。
