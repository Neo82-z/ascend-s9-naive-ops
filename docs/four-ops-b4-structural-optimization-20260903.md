# B4 structural optimization: IndexAdd and SquareSumV1

Date: 2026-09-03

Hardware/software: Ascend 910B4, CANN 8.5.0, GCC 10.3.0.  Every timing
below is an `msprof op` Task duration on the same B4 instance.  Percentages
are paired same-machine comparisons, not projections from B1.

## IndexAdd: source-owned long-index executor

Production commit: `4205d88`

The old destination-owned executor scans the complete index for every
destination tile.  Its work therefore grows approximately as destination
tiles times `indexElements`.  The new physical key 2 instead:

1. copies disjoint SELF ranges to output on all AIVs;
2. performs a hard all-AIV barrier;
3. partitions `(outer, source-row)` ownership across AIVs;
4. reads every source row once and uses atomic add at its destination.

The hard barrier is legal only with `KERNEL_TYPE_MIX_AIV_1_0` on CANN 8.5.
The Host also supplies a non-zero workspace as required by the hard-sync
contract.  The route is deliberately restricted to FP32, INT32 and INT8 with
`indexElements >= 1024`.

FP16/BF16 were rejected even though the FP32-workspace experiment was fast:
their reference semantics round after each ordered low-precision addition,
whereas source-owned atomic accumulation changes the order (and FP32 staging
changes the rounding points).  This is a semantic rejection, not a missing
synchronization issue.

Representative INT8 proxy `(outer=1, axis=2048, inner=128, Q=32768)`:

| Executor | Task |
|---|---:|
| destination-owned baseline | 53.80--53.95 ms |
| source-owned candidate | 19.92--19.99 ms |

Improvement: approximately 62.9%, exact output.  The complete public matrix
passes 30/30 on the freshly rebuilt package.

## SquareSumV1 key 0: fill UB for contiguous reductions

Production commit: `eae7d1b`

The contiguous-axes Host planner fixed `tileReduceElements` at eight.  At
`tileInnerElements=1024`, that uses only about 44 KiB for FP32 and leaves most
of the 192 KiB UB idle.  Device then pays one MTE/queue/Mul/RA-ReduceSum/
accumulator-update control group per eight reduction rows.

The new planner keeps the full-width inner tile and grows the reduction
rectangle until the existing UB byte estimator reaches its limit.  It does
not change output ownership, arithmetic semantics, queue depth or the key.

| Geometry (all about 256 MiB input) | Baseline | UB-filled | Change |
|---|---:|---:|---:|
| FP16 `[1,16384,8192]`, axis 1 | 1292.426 us | 592.892 us | -54.1% |
| FP32 `[1,8192,8192]`, axis 1 | 570.831 us | 391.168 us | -31.5% |
| BF16 `[1,16384,8192]`, axis 1 | 1183.044 us | 600.372 us | -49.2% |
| FP16 `[32,16384,256]`, axis 1 | 1953.299 us | 801.856 us | -58.9% |
| FP16 `[1,1024,131072]`, axis 1 | 531.051 us | 509.850 us | -4.0% |

The final row is the expected boundary: when the reduction dimension is only
1024, control amortization is small and the path is already dominated by the
very wide surviving inner dimension.

## SquareSumV1 key 1: remove the phantom RA inner pitch

Production commit: `1b872ca` (contains `eae7d1b`)

The scalar-inner GENERAL_AXES leaf copies and reduces one packed AR row.
Nevertheless Host aligned its logical inner of one to the generic 16-element
RA pitch when calculating and allocating UB.  This reserved 16 times the
input/cast storage actually addressed by Device and sharply limited the
reduction run held in one tile.

The planner now represents this leaf with `tileInnerElements=1`.  The long
FP16 proxy `[8,512,32768]`, axes `(0,2)`, improved from 2040.128 us to
410.128 us (-79.9%).  The expanded matrix includes key-0 multi-tile and key-1
50,000-element reduction runs and passes 33/33 across FP16, FP32 and BF16.

## OJ packages

The packages were rebuilt from empty operator-specific build directories.
`zip_op.sh` extracted each `.run` and compared its embedded kernel source to
the public source before creating the ZIP.

| Package | SHA-256 |
|---|---|
| `index_add-source-owned-4205d88.zip` | `f0f0944084706fa620740c220967af10e7b36ff833ee767b81064c3db1105d3b` |
| `square_sum-key0-key1-ubfill-1b872ca.zip` | `00039889042b33e77e56a6d4c8659e10964e7724e32e91825e6da3dc4a0ecd12` |

Local copies are under `/Users/neo/Downloads/ascend-s9-four-ops-20260903`.

## Interpretation and stop conditions

- Both changes remove a multiplicative control/scan cost; neither is a small
  cache-state or tile-number bet.
- SquareSum key 0 and key 1 are independently attributable.  Submit the
  combined `1b872ca` package first because the routes are disjoint.
- IndexAdd long FP16/BF16 remain unresolved.  Do not re-enable source-owned
  execution for them unless an implementation reproduces sequential
  low-precision rounding, not merely a loose local tolerance.
- OJ is still the only evidence that hidden Case2/Case5 IndexAdd and hidden
  Case4/Case5 SquareSum use the optimized geometry.  B4 proxy percentages must
  not be added directly to the public score.
