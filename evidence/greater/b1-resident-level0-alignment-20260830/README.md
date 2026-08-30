# B1 resident Level-0 alignment evidence (2026-08-30)

## Result

Resident compact key22 now rounds each eight-row INT32 exact-compute group to
the 128-element boundary already validated for direct Level-0 VMAX and VCONV.
For the scored-shape proxy (`run=100`), the physical compute extent changes
from 832 to 896 elements:

```text
8 rows * 100 logical elements = 800
old vector alignment          = 832 (13 * 64)
new direct-repeat alignment   = 896 ( 7 * 128)
```

The extra 64 padding elements remove the repeated Count-mode setup from both
Max and Cast.  The rule is compile-time scoped to resident compact key22;
non-resident key21 retains its existing 64-element lookup/alignment contract.

## Same-machine A/B

Both variants use the same Ascend910B1, CANN/ops 8.5.0, `blockDim=40`, five
profiler warmups and five independent single-launch `msprof` repetitions.
Times are microseconds; stage values are mean per-core active windows and
overlap.

| implementation | Task | Scalar | MTE2 | Vector | MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| resident Level-0 VSEL, 832 elements (`b80cc6d`) | 28.101 | 21.385 | 10.710 | 16.137 | 6.728 |
| plus 128-element group alignment (`29c502a`) | **25.361** | **18.688** | 10.753 | **13.968** | 6.793 |
| delta | **-9.75%** | -12.61% | +0.40% | **-13.44%** | +0.97% |

Against the parent before Level-0 VSEL (`03c6333`, Task 31.341 us), the two
instruction-boundary changes together reduce complete-kernel Task by 19.08%.
The stable MTE windows and simultaneous Scalar/Vector reduction attribute the
gain to removing repeated mask/count-mode management, not routing, DMA, queue
depth or cache state.

## Correctness and isolation

- Targeted resident + non-resident compact cases: 2/2 passed.
- Complete public matrix: **441/441 passed**.
- The run448 and run576 resident controls dynamically route to key27 and key23
  respectively; they do not instantiate this key22-only alignment.
- Host admission still uses the former full-cycle lookup UB budget, so the
  larger prepared prefix does not expand the set of shapes entering compact
  gather.

## Decision

- Keep `29c502a` as the next B4/OJ candidate, layered on the resident-only
  Level-0 VSEL at `b80cc6d`.
- Do not combine it with rejected wider compute groups.  Eight logical rows
  remain the measured optimum; this change pads their instruction extent
  rather than materializing 16 or 60 rows.
- B4 correctness remains mandatory because the direct Max/Cast path has a
  device-specific mask history, although this exact 128-element lowering has
  previously passed the full B4 INT32 matrix.

## Provenance

- local commit: `29c502a`
- B1 remote-applied equivalent: `2e8f4a1`
- physical SoC: Ascend910B1, 40 profiled AIVs
- CANN / 910B ops: 8.5.0 / 8.5.0
- driver: 25.5.1
- hardware fingerprint:
  `d6f41d9f18c4db049b9e32ed877e724e2fd989b2a0ed6147561d5e90602dc789`
- candidate median summary:
  `/data/ma-user/resident-level0-alignment/profiles/greater/review-input/resident-level0-alignment-candidate-20260830T143621Z-p104608/int32-row-batch-20260830T143817Z/profile-summary-medians.csv`
- complete correctness evidence:
  `/data/ma-user/resident-level0-alignment/profiles/greater/review-input/resident-level0-alignment-candidate-20260830T143621Z-p104608/correctness-20260830T144052Z`
