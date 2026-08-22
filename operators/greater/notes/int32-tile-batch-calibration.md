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

## 设备结果

物理 Ascend910B4、同一提交与工具链、每个 probe 五次取中位数的正序 A/B
结果如下。Task、Scalar、MTE2、Vector、MTE3 均为微秒：

| Probe | Policy | Task | Scalar | MTE2 | Vector | MTE3 | Spread |
|---|---|---:|---:|---:|---:|---:|---:|
| reuse-other | `4096×2` | 51.841 | 11.119 | 24.357 | 21.396 | 10.127 | baseline |
| reuse-other | `2048×4` | 48.081 | 10.041 | 24.828 | 17.716 | 9.798 | 9.11% |
| reuse-self | `4096×2` | 51.541 | 11.235 | 24.510 | 21.396 | 10.041 | baseline |
| reuse-self | `2048×4` | 48.841 | 10.583 | 25.156 | 17.716 | 10.031 | 9.66% |

由评估器保存的精确相对变化为：

- reuse-other：Task `-7.253%`，Scalar `-9.698%`，Vector `-17.199%`，
  MTE2 `+1.934%`，MTE3 `-3.259%`；
- reuse-self：Task `-5.239%`，Scalar `-5.802%`，Vector `-17.199%`，
  MTE2 `+2.630%`，MTE3 `-0.099%`；
- 两个 `2024×30×100` control 的 Task 变化为 `0.000%` 与 `+0.144%`；
- 两个目标的 core spread 为 `9.11%/9.66%`，低于 20% 门禁。

证据目录为：

```text
/cache/ma-user/ascend-s9-naive-ops/profiles/greater/controllers/int32-tile-batch-20260822T082331Z-p58100
baseline:  int32-tile-batch-baseline-20260822T082334Z-p58370
candidate: int32-tile-batch-candidate-20260822T082413Z-p60873
```

## 解释与决定

候选确有真实收益，且 control 与核间均衡排除了明显的顺序漂移和分核退化；但
两个方向都没有达到预先规定的 8% Task 门禁，因此
`retain_int32_tile_batch=false`，选择基线，不做反序复验。

这轮同时校准了 shadow cost model 的边界：静态 six-stage chains 从 960 降到
800（`-16.67%`），设备 Vector active 也下降 `17.20%`，二者高度吻合；然而
总 Task 只下降 `5.24%--7.25%`。更短 tile 把每个 run 的 segment 从 3 增到 5，
总 GM 输入输出字节没有减少，MTE2 active 反而上升约 2%，MTE3 active 仅下降
`0.10%--3.26%`。Vector issue 的静态减少因此只部分转化为端到端收益。

结论冻结如下：

- 保留 `4096×2` 生产选择和默认关闭的校准开关；
- 不继续试 `1024×8`，不为该结构新增 tiling key、动态 Policy 或 executor；
- shadow planner 继续作为 coverage/legality/成本解释工具，不作为自动性能选择器；
- 后续编译器基础设施必须显式呈现 segment inflation、总传输字节和设备校准证据，
  不能仅凭调用数 Pareto 支配关系生成生产策略。
