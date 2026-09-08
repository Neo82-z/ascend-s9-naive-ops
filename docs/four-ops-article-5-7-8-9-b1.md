# Four-operator article audit and B1 evidence

Date: 2026-09-02. Device: Ascend910B1. Toolchain: CANN/ops 8.5.0,
torch/torch-npu 2.5.1. Every package was clean-built and installed in an
operator-specific OPP root. Device accuracy used the official PyBind bridge;
performance used the official `Mul -> custom operator` runner under full
`msprof --application`, without kernel replay.

The comparison base is correctness checkpoint `e586104`. Task values are the
median of the runner's 30 custom-operator launches.

The final branch was then rebuilt through the compiler-error gate, installed
into fresh per-operator roots, and rerun once end-to-end. Its Task medians were
3.95, 14.85, 11.12, and 9.25 us respectively. Later controlled Host-lowering
A/Bs established final SquareSumV1 and Concat medians of 3.02 and 13.72 us.
The complete final pipeline
medians and controlled A/B pairs are stored in
`docs/data/four-ops-b1-final-profile.csv` and
`docs/data/four-ops-b1-ab.csv`.

| Operator | `e586104` Task | Article branch Task | Delta | NPU matrix |
|---|---:|---:|---:|---:|
| SquareSumV1 | 3.76 us | 3.02 us | -19.7% | 21 / 21 |
| Concat | 19.87 us | 13.72 us | -31.0% | 20 / 20 |
| IndexAdd | 2807.82 us | 10.94 us | -99.6% | 30 / 30 |
| Transpose | 93.94 us | 9.22 us | -90.2% | 28 / 28 |

IndexAdd's final number is the median of two run medians for the INT8 hybrid
path. Its paired scalar-narrowing baseline is 31.51 us, so vectorizing the
repeated INT8 additions while narrowing each final element once is -65.3%.
The earlier aligned-`DataCopy` change was only a preliminary -3.7%; the main
speedups come from execution-graph, ownership, and lowering changes.

## Section 5: cross-launch L2

Status: deliberately not implemented for all four operators.

Every Host tiler requests zero workspace, and no kernel consumes a persistent
phase. The official runner inserts a 4096x4096 FP32 Mul between operator
launches. More importantly, none of these contracts guarantees that the next
launch reuses the same input allocation:

- SquareSum and Transpose stream each input once;
- Concat streams independent list inputs once;
- IndexAdd reuses `index` inside one launch, which is already handled by one
  per-core UB load, but has no cross-launch address contract.

The B1/B4 L2 capacity difference therefore does not make an F/R phase valid.
Adding a workspace counter would create a state contract the runner does not
provide. This direction stays frozen until an external runner fixes tensor
addresses and demonstrates a benefit in the real `Mul -> operator` sequence.

A dedicated final Transpose run enabled `--aic-metrics=L2Cache --l2=on` in
that real sequence. Read-channel hit ratios were about 95.2% on launch 0,
99.2--99.4% on launch 1, and 99.794% aggregated over launches 2--29; steady
writes were 100% hits. The small B1 working set is therefore already naturally
warm and has no directional-phase headroom. This complements the B4 Greater
result near 0.3%: small working sets do not need F/R, while the large working
set is displaced by the runner. Raw aggregates are in
`docs/data/transpose-b1-l2-cache.csv`.

A second non-replay B1 profile used Greater's confirmed INT32 key10 run1024
proxy and compared 900 steady Greater kernel rows. In a Greater-only sequence,
R0/R1 read hit ratios were 64.068%/64.061% and write hit was 43.390%. Inserting
the proxy's broadcast Mul before each Greater reduced them to
52.400%/52.409% and 0.987%; median Greater Task moved from 15.58 to 15.76 us.
Across the 30 measured invocation groups, R0 stayed within
52.379--52.421% with Mul, versus 63.648--64.813% for Greater-only, so the
aggregate separation is not a cold-start outlier.
The precondition is smaller than the official runner's 4096x4096 FP32 Mul, yet
it already changes the cache state materially. B1's nominal 192 MB capacity is
therefore not evidence for a stable cross-launch phase. These aggregates are
in `docs/data/greater-key10-b1-l2-cache.csv`.

## Section 7: exact UB and queue lifetimes

SquareSum derives tiles from physical UB minus an 8 KiB reserve. Host uses the
same typed input/cast/partial/accumulator/output byte formula as Device
`InitBuffer`. FP32 aliases its input allocation as the compute tile; FP16/BF16
own an explicit FP32 cast tile. All queues remain depth 1 because the measured
visible case is launch/Scalar dominated and no double-buffer overlap has been
demonstrated.

Concat owns one 64 KiB VECIN allocation at depth 1. It is a transport kernel,
so a second queue slot would not by itself add a compute stage to overlap.
When VECIN is consumed directly by MTE3, the B1 accuracy run proved that
`DeQue` alone is not a complete MTE2-to-MTE3 dependency; the retained barriers
are required. Removing them corrupted the beginning of a concurrently owned
segment.

IndexAdd's Host plan accounts for an aligned resident INT32 index, one self
rectangle, one source row, one output rectangle, and an 8 KiB reserve under a
160 KiB path cap. INT8 additionally accounts for one INT32 destination tile,
one INT32 source row, and one FP16 conversion row; Host and Device use the
same 6-row-byte per-axis plus 7-row-byte source formula. All queues are depth
1. Destination ownership is separated from UB tile size: a task owns complete
output rows and may process them in smaller axis/inner tiles. That distinction
is what exposes 32 useful AIV tasks for the visible `[32,128]` case without
duplicate-index atomics.

Transpose's generic path owns one typed 4096-element queue. The matrix path
owns 47 KiB input + 47 KiB output + 1 KiB address lists = 95 KiB. It does not
claim the unused UB as an optimization: current matrix tiles are constrained
by output ownership and transpose geometry, not by capacity. Depth 2 remains
unjustified until a timeline shows MTE2 or MTE3 can overlap the Vector stage.

A final line-by-line Host/Device audit found no under-counted allocation.
SquareSum's two estimators match all five `InitBuffer` calls, including 32B
rounding. Concat's sole 64 KiB queue is identical on both sides. IndexAdd's
INT8 formula is exactly `index + 7 * source-row + 6 * axis-row` (typed queues,
INT32 destination/source work, and FP16 conversion scratch); other dtypes are
`index + 1 * source-row + 2 * axis-row`. Transpose's allocations are static as
listed above. The remaining Section 7 gap is provenance/report generation,
not a discovered UB safety hole.

## Section 8: `DataCopy` and `DataCopyPad`

The rule is geometric, not stylistic:

- SquareSum uses `DataCopyPad` for reduction rectangles and explicit zero
  padding. The visible row length is 31 FP16 values, so ordinary `DataCopy`
  would not be legal.
- Concat batches equal slices from several rows into one two-dimensional MTE2
  and one MTE3 descriptor. Fully aligned input segments may be independent
  tasks; sub-block segments keep complete output rows on one core. A trial UB
  byte-packing fallback was correct but regressed visible Task by 18.2% and
  was reverted.
- IndexAdd uses ordinary `DataCopy` only when a complete inner row is
  contiguous, its GM start is 32B aligned, and its byte length is a 32B
  multiple. Every tail and strided rectangle keeps `DataCopyPad`. The isolated
  A/B is small (-3.7% by median of run medians), so this is a secondary asset.
- Transpose keeps two-dimensional `DataCopyPad` for matrix tiles. Replacing a
  single 2-D descriptor with many aligned row copies would increase descriptor
  count; no zero-gap rectangle has yet been identified in the profiled path.
  An equal-utilisation tie-break from `4 x 10` to `8 x 5` cuts did reduce MTE2
  from 4.11 us to 3.26 us (-20.7%), but increased Scalar, Vector, and MTE3;
  paired Task medians regressed from 9.24 us to 9.71 us (+5.1%). It was
  reverted. A balanced `5 x 8` follow-up reduced MTE2 by 14.8% and AIV time
  by 4.6%, but Task still moved from 9.22 us to 9.37 us (+1.6%); it was also
  reverted. Input DMA geometry cannot be optimized independently of the
  transpose/output geometry or the launch-level Task floor.

No path reads or writes beyond the logical allocation to manufacture
alignment.

## Section 9: transferable lowering rules

Host lowering now removes the expensive semantic work from steady loops:

- SquareSum lowers arbitrary axes to a mixed-prefix odometer plus a contiguous
  reduction run; last-axis rows use a batched AR reduction. GM output-block
  ownership is now independent from the maximum UB row batch: the visible 123
  FP16 rows use eight legal 16-row owners while `tileRows=32` remains only an
  inner batch limit. Paired Task medians improved by 23.2%.
- Concat lowers list inputs to row bytes, output prefixes, task ownership, and
  two-dimensional DMA geometry. After ownership-aligned `blockTasks` rounding,
  Host also reduces `blockDim` to the actual number of non-empty task groups;
  the visible 128-row case launches 32 useful AIV blocks instead of 40 blocks
  with eight immediate returns. Paired Task medians improved by 7.2%.
- IndexAdd lowers to destination-owned rows, loads `index` once per core, and
  scans duplicate indices in program order before one output write. On 910B,
  INT8 input/source rows widen through FP16 to INT32, repeated additions run
  in Vector, and only the final modulo-256 narrowing remains Scalar. This
  reduces Scalar from about 16.10 us to 5.78 us while adding only 0.19 us of
  Vector work.
- Transpose recognizes suffix rotations as batched 2-D transposes and generic
  contiguous suffixes as runs; only the irreducible fallback retains a
  coordinate odometer.

Two dependency lessons transferred across operators during B1 validation:

1. A queue position describes its normal consumer, not every possible
   cross-pipe edge. VECIN-to-MTE3 in Concat and VECIN-to-Scalar in IndexAdd
   required explicit, accuracy-proven barriers.
2. GM write ownership must be chosen before UB tiling. UB capacity controls
   issued rectangle size; it must not accidentally decide which core owns a
   partial 32B output block or a duplicate-index destination.

Rejected ideas are kept in history rather than hidden: compacting TensorList
pointers around empty Concat inputs caused an MTE out-of-range fault; UB byte
packing was slower; Greater's external-TPipe A/B stayed below its 5% gate.
Two fully-vector INT8 narrowing chains either failed to compile or zeroed
negative results and were rejected. A separate build audit found that the CANN
aggregate target can print a per-dtype compile failure while returning success
and packaging its stale object. `scripts/build.sh` now scans the binary log and
refuses packaging on compiler/CANN errors. A stale-object regression reproduced
the false-success condition: the gate returned 1, emitted the refusal, and the
package timestamp remained unchanged. These negative results are not
templates for the other operators.

## Audit closure boundary

| Article area | Final state | Remaining gap |
|---|---|---|
| Section 5, cross-launch L2 | frozen by runner contract and B1/B4 evidence | only reopen with fixed-address F/R controls in the real intervening-op sequence |
| Section 7, UB/lifetimes | path-specific Host/Device byte formulas and depth-1 lifetime plans are implemented | one shared machine-readable `ResourcePlan` with offsets, alias groups, and compiler UB-report archival is still an engineering asset |
| Section 8, DMA selection | aligned full rows use `DataCopy`; tails, strides, and padded reductions keep `DataCopyPad` | no profitable zero-gap replacement remains in the measured paths; Transpose cut geometry now needs ISA-level issue-count work |
| Section 9, lowering | all four operators have geometry-specific Host lowering and destination ownership | IndexAdd signed narrowing and Transpose address generation are the two remaining lowering problems below AscendC's current surface |

All four kernels still own their `TPipe` inside the executor object. This is
intentional at this checkpoint: Greater's isolated external-`TPipe` A/B was
only -1.5% to -1.8%, below the 5% gate, so it is not copied blindly into four
different kernels. It remains a per-operator compiler experiment, not a
missing correctness or resource-plan requirement.

## Next profiling targets

The visible B1 stage medians identify different bottlenecks:

| Operator | Scalar | MTE2 | Vector | MTE3 | Next question |
|---|---:|---:|---:|---:|---|
| SquareSumV1 | 1.150 us | 0.742 us | 0.165 us | 0.126 us | launch/Scalar floor |
| Concat | 4.533 us | 4.403 us | 0.015 us | 1.355 us | descriptor and address issue count |
| IndexAdd | 5.78 us | about 2.1 us | 0.191 us | about 0.12 us | final INT8 narrowing / launch floor |
| Transpose | 2.154 us | 4.064 us | 0.183 us | 0.461 us | reduce per-tile address/instruction cost |

The next high-value experiments are therefore PTO/ISA-assisted signed INT8
narrowing for IndexAdd and lower per-tile address/instruction cost for Transpose. Cross-
launch L2, unconditional double buffering, and global TPipe ownership changes
remain outside the evidence boundary.
