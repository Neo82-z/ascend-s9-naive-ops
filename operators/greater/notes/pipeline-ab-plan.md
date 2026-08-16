# Greater pipeline A/B plan

## Why this round exists

The official score is an aggregate over hidden shapes.  It can tell us that a
submission regressed, but it cannot identify the hidden Case2 shape or prove
that a particular kernel path was selected.  Do not rename a local synthetic
shape to `case2` and treat it as evidence.

Before changing `BUFFER_NUM`, this round separates four possible causes:

1. fixed launch and queue overhead;
2. Scalar loop/address overhead;
3. inter-core load imbalance between unequal inner segments;
4. serialized MTE2 -> Vector -> MTE3 work that double buffering could overlap.

## Run

Build and install the exact candidate first, then run:

```bash
repo_root=/home/ma-user/work/ascend-s9-naive-ops
case_dir=$(find "$repo_root/third_party/official-s9" \
  -type d -path '*/case_910b/Greater' -print -quit)

cd "$repo_root"
export ASCEND_S9_EXPECTED_PHYSICAL_SOC=Ascend910B4
./scripts/build-greater-experiment.sh 0 8 ON
# source 上一条命令最后打印的 build/.../experiment.env
./scripts/profile-greater-case2.sh \
  --case-dir "$case_dir" \
  --suite pipeline
```

The script writes one `PipeUtilization` profile per shape and one summary CSV
under `results/greater/`; the pipeline suite also emits a compact Markdown
table through `scripts/summarize-greater-pipeline.py`.  Important columns added
for this experiment are:

- `kernel_name` and `tiling_key`: prove which path actually ran;
- `output_elements`: prevent comparisons between unrelated workloads;
- `task_ns_per_element`: normalize the 1/2/51-row-per-core slope probes;
- `aiv_core_spread_over_mean`: `(slowest - fastest) / mean` across AIVs;
- `data_stage_sum_over_aiv_mean`: mean `(MTE2 + Vector + MTE3) / AIV time`.

Pipe lane active times may overlap, so their sum is not latency.  A value above
1 in the last column is positive evidence that some overlap already exists,
not an arithmetic error.

## Attribution matrix

| Probe | What changes | Question answered |
| --- | --- | --- |
| same `[2024,3000]` | no broadcast | continuous two-input reference |
| global scalar, both orders | one scalar for whole output | cost of `CompareScalar` without key 9 row scheduling |
| middle-axis | key 9, neither side globally scalar | cost of the ordinary two-input queue path |
| two-sided `40/80/2024 x 3072` | about 1/2/51 rows per core | fixed per-core cost versus repeated row lifecycle |
| two-sided `2024 x 3000/3072` | padded versus full aligned run | cost of valid length and Vector padding |
| reverse two-sided | scalar operand order only | asymmetry between LT and GT scalar paths |
| `768 x 8192/8193` | one full segment versus `8192 + 1` | segment boundary and inter-core imbalance |
| `608 x 10000` | `8192 + 1808` segments | realistic unequal two-segment control |

The three large two-sided cases contain about 6.1--6.3 million output elements,
so their Task Duration and per-core spread are directly comparable.

## Decision gate for double buffer

Do **not** enable double buffer merely because `BUFFER_NUM` is currently 1.
Proceed only after all of the following hold:

1. the profiled kernel suffix is `_9` for the intended INNER_RUN probes;
2. correctness passes for every probe;
3. `aiv_core_spread_over_mean` is small on the two-segment probes, or load
   imbalance has already been fixed;
4. the 2-row/core and 51-row/core probes show repeatable per-row growth in MTE2,
   Vector, or MTE3 rather than mostly Scalar growth;
5. an instruction trace shows adjacent rows/segments are serialized with an
   avoidable wait between output of tile `n` and input/compute of tile `n+1`.

Interpretation:

- high `core spread` at 8193/10000: balance work by valid elements first;
- high Scalar ratio with low MTE/Vector activity: reduce loop/queue/address
  control first;
- high MTE2 but a stride-zero input is reloaded: extend UB reuse first;
- balanced cores plus repeated MTE/Vector/MTE3 serialization: double buffer is
  justified.

The first double-buffer experiment is implemented behind
`ASCEND_S9_GREATER_INNER_RUN_DOUBLE_BUFFER`.  It does not change the global
queue depth: key 10 keeps self in one slot and double-buffers other/output;
key 11 does the symmetric layout.  Key 9 remains the OFF baseline and all
ineligible paths fall back to it.  The loop explicitly prefetches the next
changing input before computing the current row so that copy-in of unit
`n+1`, compute of `n`, and copy-out of `n-1` can be outstanding.

Build the stable A/B with fixed core/MTE3 settings:

```bash
./scripts/run-greater-double-buffer-ab.sh \
  --case-dir /path/to/case_910b/Greater
```

The controller builds `0/8/OFF` and `0/8/ON` in isolated directories, runs the
large correctness matrix, profiles `--suite double-buffer` five times, and
passes both median summary paths to:

```bash
python3 scripts/evaluate-greater-experiments.py \
  double-buffer <db0-medians.csv> <db1-medians.csv>
```
