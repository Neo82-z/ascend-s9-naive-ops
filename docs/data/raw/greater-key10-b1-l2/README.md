# Greater key10 B1 L2 raw profiles

Date: 2026-09-02. Device: Ascend910B1. CANN/ops 8.5.0. Production Greater
package: `d586c61`, run1024 proxy `(80,1,1024)` versus `(80,30,1024)`, INT32.

Both profiles used full `msprof --application` collection with
`--aic-metrics=L2Cache --l2=on`; kernel replay was not used. The application
ran two warmup invocations and 30 measured invocations. Each official PyBind
invocation emits 30 Greater kernels. The published steady aggregate discards
the first 90 Greater rows (validation plus two warmups) and sums the remaining
900 rows.

- `greater-only/` contains the uninterrupted Greater sequence.
- `mul-precondition/` inserts the benchmark's broadcast Mul before Greater.
- Each directory preserves the exported `op_summary` and top-level
  `l2_cache` CSV exactly as copied from the B1 profiler output.

The normalized aggregate used by the audit is
`docs/data/greater-key10-b1-l2-cache.csv`.

Reproduce either aggregate from the repository root with:

```bash
python3 scripts/summarize-l2-cache.py \
  docs/data/raw/greater-key10-b1-l2/greater-only/op_summary_20260901205252.csv \
  --op-name Greater --skip-rows 90
```
