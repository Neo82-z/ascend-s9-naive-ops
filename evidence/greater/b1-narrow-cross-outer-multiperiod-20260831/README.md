# B1 narrow cross-outer multiperiod evidence

## Result

The accepted narrow cross-outer executor originally admitted exactly one
shared changing period.  This extension reuses the same compact lookup across
multiple changing GM period bases and retains the established Cartesian
`(period, outer)` cell partition.  It does not change the BF16/INT8 exact
comparison lowering, UB allocation, tile geometry, or INT32 routing.

Local commits:

- `ca3691b`: production extension;
- `b01b992`: benchmark, profile, and correctness coverage.

The equivalent remote CANN 8.5 production commit is `4a001f3`; its build/test
tip is `fa056e2`.

## Strict B1 protocol

- SoC: Ascend910B1 V1, 48 profiled AIVs
- driver: 25.5.1
- CANN / 910B ops: 8.5.0 / 8.5.0
- protocol: one selected Greater launch, five profiler warmups, median of five
- hardware fingerprint:
  `ec698040ea4976eaddc012dedce82655f10e26b8cc58bc7e69fa5e5401f9caff`
- toolchain fingerprint:
  `fab57603e418d5244efb8832b3af53f7588bc9dbbe3b658822e75b45c80fc793`

The two operands are `(512, 1, 1, 100)` and `(1, 4, 30, 100)`.  This keeps
the output work near the accepted 2024-by-30 single-period proxy while adding
four distinct changing periods.

| dtype | orientation | baseline Task | candidate Task | delta | speedup |
|---|---|---:|---:|---:|---:|
| BF16 | reused SELF | 89.340 us | 46.220 us | -48.27% | 1.933x |
| BF16 | reused OTHER | 92.540 us | 46.360 us | -49.90% | 1.996x |
| INT8 | reused SELF | 88.660 us | 33.820 us | -61.85% | 2.622x |
| INT8 | reused OTHER | 87.520 us | 35.720 us | -59.19% | 2.450x |

All candidate routes use key 27/28 and all 48 AIVs.  The reduced stage table
is retained in `profile-summary-reduced.csv`.  MTE2 is the decisive change:

- baseline: 71.1--76.9 us;
- candidate: 10.2--11.5 us.

Candidate Task and transport times also remain near the accepted single-period
executor despite having four changing bases.  This proves that lookup reuse
and cell scheduling prevent period count from reintroducing the old repeated
transport cost.

## Correctness

The exact candidate build passed:

- targeted multiperiod BF16/INT8 orientations: 4/4;
- full large matrix: 453/453;
- strict profiler accuracy checks: 20/20 launches.

## Decision

Keep `ca3691b` as a production candidate.  The gain is structural, symmetric,
and far above the 10% admission threshold.  `b01b992` has identical production
inputs and is the preferred test-bearing tip.

B4/OJ attribution remains separate.  The next same-family experiment should
test `outerCount < blockDim` only when `outerCount * uniquePeriodCount` still
occupies every AIV.  This evaluates whether the cell partition can beat the
resident executor on many-period shapes without broadening any unrelated
layout or dtype.
