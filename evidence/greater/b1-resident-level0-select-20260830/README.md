# B1 resident compact Level-0 VSEL evidence (2026-08-30)

## Result

The resident reused-SELF compact executor now consumes the packed INT32 EQ
predicate with an explicit Level-0 `set_cmpmask + SelectCal` sequence. A
persistent 32-byte UB block holds scalar one; it is reloaded immediately before
each VSEL because the preceding compare mutates CMPMASK.

The final specialization gate is deliberately narrow:

```text
INT32 Max/EQ
&& resident reuse
&& compact gather
```

Non-resident key21, key9 and other dtypes retain their previous generated
instruction paths.

## Same-window A/B

Both variants used the same Ascend910B1, CANN/ops 8.5.0, `blockDim=40`, five
profiler warmups and five independent single-launch `msprof` repeats. Reported
values are medians; stage columns are mean per-core active windows and overlap.
All times are microseconds.

| proxy | parent `03c6333` | candidate `b80cc6d` | delta |
| --- | ---: | ---: | ---: |
| key21, 2 periods/AIV | 10.660 | 10.760 | +0.94% |
| key21, 4 periods/AIV | 12.600 | 12.500 | -0.79% |
| resident key22 | 31.341 | **28.101** | **-10.34%** |

For resident key22, the stage attribution is:

| stage | parent | candidate | delta |
| --- | ---: | ---: | ---: |
| Scalar | 22.572 | 21.385 | -5.26% |
| MTE2 | 10.993 | 10.710 | -2.57% |
| Vector | 18.685 | 16.137 | -13.64% |
| MTE3 | 6.814 | 6.728 | -1.26% |

The unchanged transport windows and the 13.64% Vector reduction attribute the
complete-kernel gain to packed-predicate consumption rather than to a routing,
tile, queue or DMA change. The key21 controls confirm that the final restricted
build restores the non-resident specialization.

## Correctness and decision

- Full public matrix: **441/441 passed**.
- Keep `b80cc6d` as an OJ candidate layered on resident period pairing
  `03c6333`.
- Do not submit the intermediate all-compact scope at `06a3586`; its key21
  effect was mixed and unnecessary.
- The direct INT32 compare-to-CMPMASK shortcut remains illegal; this candidate
  retains the required packed UB mask and only lowers its consumer.

## Provenance

- local candidate: `b80cc6d`
- B1 remote-applied equivalent: `4ba62c0`
- physical SoC: `Ascend910B1`, 40 AIVs
- CANN / 910B ops: `8.5.0 / 8.5.0`
- driver: `25.5.1`
- hardware fingerprint:
  `d6f41d9f18c4db049b9e32ed877e724e2fd989b2a0ed6147561d5e90602dc789`
- baseline median summary:
  `/data/ma-user/compact-select-one-baseline/profiles/greater/review-input/resident-pair-4e86fb8-ma39-core40-20260830T120533Z-p38686/int32-row-batch-20260830T134950Z/profile-summary-medians.csv`
- candidate median summary:
  `/data/ma-user/resident-select-one/profiles/greater/review-input/resident-select-one-candidate-20260830T135701Z-p86624/int32-row-batch-20260830T135914Z/profile-summary-medians.csv`
- correctness root:
  `/data/ma-user/resident-select-one/profiles/greater/review-input/resident-select-one-candidate-20260830T135701Z-p86624/correctness-20260830T135818Z`
