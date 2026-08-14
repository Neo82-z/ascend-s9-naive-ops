# Greater double-buffer 反序复验与 instruction trace

本轮目标不是继续修改 kernel，而是回答两个归因问题：固定的
`db0 -> db1` 构建顺序是否放大了收益，以及 key 10/11 的收益是否确实来自
MTE2、Vector、MTE3 steady state 重叠。实际 Case2 的 tiling key 是后续优化
分流的唯一入口，不能从延迟大小猜测。

## 反序复验契约

已有顺序是 `OFF -> ON`。复验只把构建顺序改为 `ON -> OFF`；probe 顺序、
commit、core cap、MTE3 batch、dtype、profile 次数和接受条件均不改变。

```bash
case_dir="$PWD/third_party/official-s9/算子挑战赛S9赛题/case_910b/Greater"
reverse_log="profiles/greater/double-buffer-reverse-$(date -u +%Y%m%dT%H%M%SZ).log"

ASCEND_S9_PROFILE_REPEATS=5 \
  bash ./scripts/run-greater-double-buffer-ab.sh \
    --case-dir "$case_dir" \
    --order ON,OFF \
  2>&1 | tee "$reverse_log"
```

控制器为每个候选执行独立 build/install、五 dtype `--large` correctness 和
五次 profile。`controller-identity.txt` 固化顺序，`experiment-envs.txt`
保存两个隔离安装的入口；evaluator 通过实际 tiling key 识别 OFF/ON，不依赖
输入文件顺序。

接受条件：

- 两个 middle-axis 方向在原顺序和反序中都由 db1 获胜；
- 保守 control 归一化改善至少 10%；
- 两轮改善幅度相差不超过 5 个百分点；
- 三个 key 9 control 最大回退不超过 3%；
- correctness 完整通过，key 必须严格为 `9 -> 11` 与 `9 -> 10`。

现有 evaluator 继续执行单轮硬门槛；跨轮归一化和 order interaction 在两份
controller 都到齐后再汇总，不能用其中一轮替代另一轮。

## 四份固定 trace

trace 复用反序 controller 生成的两个 `experiment.env`，不重新安装默认 OPP：

```bash
controller=$(
  sed -n 's/^Double-buffer A\/B evidence: //p' "$reverse_log" | tail -1
)

bash ./scripts/run-greater-double-buffer-trace.sh \
  --case-dir "$case_dir" \
  --controller "$controller"
```

固定配对如下：

| Probe | OFF | ON |
| --- | ---: | ---: |
| `middle-axis-2024x30x100` | key 9 | key 11 |
| `reverse-middle-axis-2024x30x100` | key 9 | key 10 |

每份 simulator trace 同时生成 Markdown 和 schema 2 JSON。比较器要求两边 core
集合完全相同，按相同 core 配对，并报告：

- kernel span、main data path 和各 lane active union 的中位数；
- MTE2∩Vector、Vector∩MTE3、MTE2∩MTE3 时间交集；
- `WAIT_FLAG`、`SET_FLAG`、`BAR` 的次数和 duration；
- flow distance、代表性中位核和最慢核；
- lane event 总数及最大的 instruction-count delta。

overlap 增大只有在 kernel span 不回退时才是正证据。Scalar active time 接近
kernel span 可能包含地址计算和队列控制，不能单独解释为 Scalar 计算瓶颈。

## Case2 key 分流

- key 10/11：反序和四份 trace 为 P0；之后只研究 steady-state wait、预取
  距离及 period/segment 的预热排空。
- key 9：key 本身不足以判断子路径。必须同时取得 dtype、tile/run/period/
  segment、两侧 mode/step、output batch rows 和 blockDim。scalar-contiguous
  与 materialized 是输入策略，MTE3 batch 是另一正交轴。
- key 4：先查 Host 分类。Host 模型已固定以下性质：rank 1..4 的小 shape
  穷举和 rank 5..8 的固定 seed 随机合法、非空、dense broadcast 都能找到
  `innerRunLength > 1`。大规模 key 4 首先表示 metadata 异常或未覆盖输入，
  不能直接归因为普通 GENERAL 广播。
- key 0：按 dtype trace 普通连续 MTE2/compare/MTE3；INT32 单独观察精确 GT
  指令链。
- key 5/6：检查对齐 FlatRepeat 是否重复搬运同一周期，两个 operand 方向成对
  测量。
- key 7/8：以 3000 对 3008 control 隔离 `DataCopyPad` 与周期尾部，按
  ns/element 归一化。
- key 2/3：按 dtype 区分 CompareScalar、Cast/materialize 和 INT32 精确比较。
- key 1：若单 tile kernel 仍形成高 Case2，总耗时更可能来自 launch/runtime，
  先核对 launch 数而非修改 device loop。

若官方平台只给 Case2 延迟而不提供 `Greater_<key>`，不得从时间反推隐藏
shape 或 tiling key。此时同源码 db0/db1 官方配对提交是黑盒归因证据；本地
probe 和 simulator trace 只说明机制，不宣称还原隐藏 Case2。
