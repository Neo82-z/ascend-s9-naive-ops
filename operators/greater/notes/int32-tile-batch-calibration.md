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

`ASCEND_S9_GREATER_INT32_MAX_TILE_ELEMENTS` 是默认值为 0 的 Host-only 覆盖
参数：

- `0`：使用设备校准后的生产联合选择器；
- 非零值：显式覆盖 INT32、contiguous/contiguous、恰好一侧跨行复用的
  INNER_RUN tile，用 `4096` 可复现旧 `4096×2` 基线；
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

该轮当时的结论冻结如下：

- 保留 `4096×2` 生产选择和默认关闭的校准开关；
- 不继续试 `1024×8`，不为该结构新增 tiling key、动态 Policy 或 executor；
- shadow planner 继续作为 coverage/legality/成本解释工具，不作为自动性能选择器；
- 后续编译器基础设施必须显式呈现 segment inflation、总传输字节和设备校准证据，
  不能仅凭调用数 Pareto 支配关系生成生产策略。

## 第二轮跨布局校准与生产决定

后续在物理 Ascend910B1 上补充了 `40×30×4097` 两个方向，并同时扫描
`4096/2048/1024/512`。三次中位数结果为：

| Tile / derived batch | reuse-other Task | reuse-self Task | 相对 4096 |
|---|---:|---:|---:|
| `4096×2` | 39.860 | 39.920 | baseline |
| `2048×4` | 35.980 | 36.160 | `-9.73%/-9.42%` |
| `1024×8` | 41.300 | 41.700 | regression |
| `512×15` | 44.740 | 44.920 | regression |

`2048×4` 还在不同 period/run 的 `80×8×9001` 单次交叉筛查中得到
`-9.30%/-6.42%`；`2024×30×100` control 的 tile 本来只有 128，因此计划不变。
结合此前 Ascend910B4 上两个方向 `-7.25%/-5.24%` 的正收益，2048 不是单卡或
单 shape 的偶然点，而是 segment inflation 与 batch issue reduction 之间的稳定
甜点；1024/512 的反向结果同时给出了明确的下界。

生产选择器因此不采用“长 run 一律 2048”的 shape 规则，而是同时估算当前与
2048 候选的 blockDim、UB 上限和合法 batch。只有候选把 batch 提升到至少 4，
且严格大于当前 batch 时才选择 2048；core/period 限制导致 batch 仍为 1/2 时保留
原 tile。该规则不增加 key、Device executor、tiling ABI 或同步，并保留显式 4096
覆盖用于旧基线复现。

生产配置随后以默认覆盖值 0 完成 CANN 8.5 正式构建、五 dtype kernel 生成、
RUN 安装和 `422/422` 完整设备 correctness。相同构建的三次中位数为：

- `40×30×4097`：`34.660/35.700 us`；相对同机旧计划约
  `-13.05%/-10.57%`；
- `80×8×9001`：`36.960/37.920 us`；旧计划参考为
  `41.060/39.860 us`；
- tile 本来只有 128 的 `2024×30×100` control：`89.660/89.420 us`，
  旧计划参考 `89.220/90.160 us`，处于正常漂移范围。

生产 evidence 为
`int32-joint-production-v2-20260825T060700Z-p34839`，profile 目录分别为
`int32-joint-tile-batch-20260825T061015Z` 与
`int32-tile-batch-20260825T061335Z`。全部门禁通过，保留 cost-aware 2048×4
联合选择器。

## Hidden-case acceptance rollback

The calibrated selector was later packaged with `INT32_TILE_CAP=0`. Two OJ
submissions failed all five cases before reporting timings. A bridge package
from `1b433082be17`, built with the accepted row-batch, Max/EQ, and UB-flat
policies but without the joint selector, passed all five cases on 2026-08-26:

| Case | Task (us) |
|---|---:|
| 1 | 5.392 |
| 2 | 442.360 |
| 3 | 58.452 |
| 4 | 81.828 |
| 5 | 201.428 |
| Sum | 789.460 |

The same-day accepted `greater-ub.zip` control scored `789.872 us`, only
`0.412 us` apart. Package structure, installer scripts, dtype objects, and
embedded source were independently matched, so the bridge result isolates the
acceptance regression to the post-bridge production selector rather than ZIP
transport or the established INT32 executor.

Production submission packaging therefore pins `4096` again. Passing `0`
remains an explicit experiment for the calibrated selector; it is not a
submission default until a hidden-compatible legality condition is found.

## Strict cost gate follow-up

The first selector considered only whether shortening the tile increased the
legal batch from two or three rows to at least four. That condition ignored
segment inflation and selected 2048 even when every source-level issue metric
became worse, including runs 2500, 3000, 4096, and 8192.

The experimental selector now evaluates the exact quotient/remainder core row
ranges, period-bounded chunks, batch tails, and segment count for both plans.
The 2048 candidate must satisfy all three conditions:

- strictly fewer six-stage Vector chains;
- strictly fewer MTE3 calls;
- no additional MTE2 calls.

The mirrored model rejects `2500/3000/4096/8192` and retains
`4097/5000/6144/8193/9001` for the `40x30xN` reuse layout. These are cost and
legality filters, not a latency model. Submission packaging stays pinned to
4096 until the rejected controls and retained intervals pass CANN correctness
and same-device profiling.
