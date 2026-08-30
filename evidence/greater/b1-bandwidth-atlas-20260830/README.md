# B1 bandwidth atlas: compact-gather setup decomposition

This checkpoint tests whether production key21 at `f525694` is still limited
by its reciprocal gather-index preparation. It changes no production Greater
Host or Kernel source.

## Provenance

- profile source commit: `228ed3c477660e4df5eb648ef3a425b54df586ff`
- production Greater source: byte-identical to `f525694`
- compile-only experiment setting: `ASCEND_S9_GREATER_INNER_RUN_CORE_CAP=40`
- SoC: `Ascend910B1`, 40 profiled AIVs, blocks `0..39`
- CANN / 910B ops: `8.5.0 / 8.5.0`
- hardware fingerprint: `f9dec931c93fa3b614cc386f679191df37eebd6748d72b9707983806d52cca9f`
- correctness: every launch passed
- protocol: five `msprof op` repeats, five profiler warmups, one selected
  Greater launch, `PipeUtilization`

## Setup/steady-state slope

The shape family fixes run length 100, period rows 30, reused SELF, key21,
queue depth, executor, and blockDim 40. Only complete periods per AIV change:
`1, 2, 4, 8, 16`.

OLS over the five medians gives:

```text
Task(us) = 8.8850 + 0.8521 * periods_per_AIV, R^2 = 0.9972
```

The intercept is 89.2% of the one-period Task. Stage fits are:

| stage | intercept (us) | slope/period (us) | R^2 |
|---|---:|---:|---:|
| Scalar | 2.4065 | 0.3932 | 0.9965 |
| MTE2 | 3.7287 | 0.4667 | 0.9935 |
| Vector | 0.4605 | 0.4995 | 1.0000 |
| MTE3 | 0.0035 | 0.2784 | 0.9998 |

This proves a large fixed cost, but the intercept also includes kernel,
queue, first-pipeline, and transport startup. It must not be attributed to
index preparation alone.

## Reciprocal preparation attribution

Standalone full-semantic one-block probes compare the exact production
reciprocal preparation chain against a GM-precomputed LUT. Both execute the
same packed MTE2, two Gather instructions, exact INT32 compare, and packed
MTE3. Five independent 5000-launch means give:

- reciprocal median: `2.29954 us`
- LUT median: `2.21083 us`
- removable difference: `0.08871 us` (`3.86%` of reciprocal Task)
- correctness: zero mismatches in every run

The former Scalar `SetValue` implementation is not representative of
`f525694`; production reciprocal arithmetic has already removed that cost.
The remaining LUT upper bound is below the 5% complete-kernel admission gate.

## Decision

- Stop persistent/external LUT work; do not enlarge TilingData or the public
  kernel contract for a sub-threshold bound.
- Do not label the 8.885 us intercept as index generation.
- Continue with the planned per-core 512-byte GM request-window census; the
  MTE2 intercept and low active bandwidth remain the largest unexplained
  fixed components.

Raw source hashes are recorded in `source-hashes.txt`; extracted medians and
the five reciprocal/LUT repetitions are stored beside this file.

## Static 512-byte request-window census

`scripts/report-greater-physical-transfers.py` reproduces key21/key22's
complete-period quotient/remainder partition, broadcast strides, and
resident-SELF lifetime. It groups requests by operand and per-core request
order, then counts all 512-byte GM windows touched by more than one AIV. This
is a phase-synchronous upper-bound model, not an observed bus trace.

| proxy | operand | requests | window visits | collided visits | colliding requests | exact duplicate starts |
|---|---|---:|---:|---:|---:|---:|
| distinct 40x30x100 | SELF | 40 | 70 | 38 | 40 | 0 |
| distinct 40x30x100 | OTHER | 40 | 975 | 37 | 40 | 0 |
| distinct 40x30x100 | output | 40 | 274 | 39 | 40 | 0 |
| distinct 2024x30x100 | SELF | 2024 | 3542 | 0 | 0 | 0 |
| distinct 2024x30x100 | OTHER | 2024 | 49335 | 0 | 0 | 0 |
| distinct 2024x30x100 | output | 2024 | 13852 | 0 | 0 | 0 |
| resident 32x64x30x100 | SELF | 71 | 125 | 75 | 71 | 8 |
| resident 32x64x30x100 | OTHER | 2048 | 49920 | 10041 | 2014 | 357 |
| resident 32x64x30x100 | output | 2048 | 14016 | 0 | 0 | 0 |

The ordinary 2024-period proxy has no same-order cross-core window overlap,
so a global key21 stagger is not justified. The resident/cross-outer proxy is
different: every SELF load participates in a shared window, while about 20%
of changing-input window visits collide and 357 requests have an exactly
duplicated start address. This exceeds the structural-admission threshold
and justifies a controlled 40-AIV transport experiment limited to repeated
cross-outer GM domains.

The request and collision CSV files under `physical-census/` retain the full
per-core evidence used for this decision.

## Hardware 512-byte window experiment

The transport-only probe holds GM bytes, working set, UB allocation, queue
depth, SELF lifetime, and request count fixed for the three 32-AIV variants.
Only the per-core order of 64 packed 12,000-byte MTE2 requests changes:

| variant | blockDim | wall median (us) | profiled Task (us) | MTE2 mean (us) | active BW (GB/s) |
|---|---:|---:|---:|---:|---:|
| quotient40 | 40 | 9.1846 | 10.54 | 7.5911 | 76.42 |
| bidirectional40 | 40 | 9.8751 | 11.22 | 8.4687 | 68.45 |
| round_robin40 | 40 | 37.2629 | 39.90 | 33.5660 | 17.79 |
| domain_same | 32 | 30.1628 | 36.42 | 32.6451 | 22.14 |
| stagger1 | 32 | 12.2168 | 18.46 | 15.4556 | 46.75 |
| colour2 | 32 | 10.0826 | 10.74 | 8.1668 | 88.55 |

`domain_same` makes all 32 AIVs read the same changing address at each
request order. `stagger1` gives every AIV a distinct start but leaves adjacent
12,000-byte regions sharing their boundary window. `colour2` spaces starts by
24,000 bytes and removes that boundary sharing. Moving from same-address to
colour2 reduces wall time by 66.6% and raises active MTE2 bandwidth by 4.0x.
The physical 512-byte collision mechanism is therefore real and large.

It does not follow that production should change its partition. The current
40-AIV quotient schedule is still 8.9% faster than the conflict-free 32-AIV
upper bound. Two 40-AIV attempts preserve total changing bytes:

- round-robin removes changing-address collision but reloads the 400-byte
  SELF row roughly 1,280 rather than 71 times; fixed MTE/queue cost dominates;
- reversing every even core preserves the number of SELF loads and reduces
  the static collision score from 10,041 to 6,024, but reverse streaming drops
  active bandwidth from 76.42 to 68.45 GB/s.

Neither schedule passes the 10% transport admission gate. No production
Greater source is changed. Global key21/key22 reordering is stopped here; the
next scheduled experiment is the Case5 transport-only roofline.

Five wall-time repetitions and the raw per-core PipeUtilization rows are in
`window-transport/`. The kernels intentionally have no semantic output; the
probe validates transport execution through non-zero MTE2 counters, not a
Greater correctness oracle.

## Dense FP32 transport roofline

The Case5 proxy fixes 6,072,000 FP32 elements, 4,096 elements per tile,
48 AIVs, queue depth one, two contiguous GM-to-UB inputs, and one byte of
UB-to-GM output per element. Three variants differ only after transport:

- `dense_transport_full`: no Vector semantic work;
- `dense_fp32_count`: the production Count API chain;
- `dense_fp32_repeat`: the same Compare/Select/Cast chain expressed as direct
  repeat parameters.

Five 5,000-launch wall measurements give medians of 12.1192 us for transport,
16.5672 us for Count, and 16.5376 us for repeat. Direct repeat improves the
semantic wall median by only 0.18%. Three `msprof op` repetitions do not show
a Task improvement: Count is 36.00 us median and repeat is 36.46 us median.
The smaller repeat Scalar/Vector counters are hidden by the MTE critical path.

The production `f525694` dense proxy profiles at 42.94 us median while the
transport-only proxy profiles at 35.04 us median, an absolute upper bound of
7.90 us or 18.4%. Its MTE2 window is already essentially the same as the
transport-only lower bound, so the missing time is not recoverable by changing
the Count API alone. Neither repeat nor a Case5 production change passes the
8% structural-admission gate.

The raw extracted rows are in `dense-fp32-roofline/measurements.csv`. A final
strict-CANN-8.5 correctness replay produced zero mismatches for all three
variants.

## Dtype legality gates

Compile-only CANN 8.5 / `dav-c220-vec` probes close three tempting direct
lowerings:

- native `Compare<int8_t>` requires a half UB input;
- native `Compare<bfloat16_t>` requires a half UB input;
- direct byte `SelectCal<uint8_t, uint8_t>` requires a half UB destination.

The exact diagnostics are retained in `dtype-legality.txt`. Direct byte select
was also tested and reverted previously in commits `b2a1d1a`, `01b96ae`,
`e20666b`, and `3afa8c1`. The compiler evidence means Case3/4 cannot remove
their conversion chain through a supported high-level native compare/select
path on this toolchain. No production source was changed.

## Updated stop decisions

- Freeze dense Case5 transaction/API work until a new transport geometry has a
  measured lower bound at least 8% below the current kernel.
- Stop native BF16/INT8 compare and byte-select work under CANN 8.5.
- Keep the current quotient core partition; 512-byte collisions are real but
  both tested 40-AIV reorderings lost to the forward quotient schedule.
- Return to Case2 only through a semantic compact/super-tile design that keeps
  forward GM streaming and amortizes its address plan; do not add another
  global stagger, tile-cap, queue-depth, or direct-repeat candidate.

## Compact aligned-group production candidate

The next semantic compact design passed its B1 gate. INT32 key21 now
materializes the reused pattern only for the smallest row group that restores
32-byte alignment, then compares a packed period as aligned groups while
preserving one packed MTE2 and one packed MTE3 per period.

For the run-300 proxy, the group is eight rows and the period decomposes as
`8 + 8 + 8 + 6`. Against production `24ce2b0`, five-repeat Task falls from
`86.50 us` to `66.34 us` (`-23.31%`); Vector falls from `60.602 us` to
`37.913 us`. Correctness passes `335/335` and `441/441`. This clears the
10% structural gate and is the next B4/OJ candidate. Full evidence is under
`compact-aligned-groups/`; guarded code candidate `a48f33d`.

### Aligned-group size stop decision

Doubling the run-300 compute group from eight to 16 rows reduces exact chains
from four to two, but raises Task from `66.34 us` to `70.16 us` (`+5.8%`).
Scalar falls by 25.9% and MTE2 by 5.2%, while the larger UB working set raises
Vector by 14.9%. The 16-row experiment `abd7aa0` was reverted in `38cb9cc`.
Eight rows is the measured hardware sweet spot for this proxy; group-size
tuning stops here. Full evidence is under `compact-aligned-group16/`.

### UB phase-padding stop decision

The guarded group8 path has about 13.5% total Vector conflicts, but inserting
128 bytes between exact scratch and zero-half does not reduce the bank-group
counter. Task changes from `66.68 us` to `66.80 us`, while bank conflicts rise
from about 2.2% to 4.0%. Commit `0025653` is reverted in `7871f95`; blind
key21 padding stops. Full evidence is under `compact-zero-phase128/`.

### Compact input API stop decision

For an aligned 36,000-byte compact period, replacing DataCopyPad with
DataCopy improves same-window Task only from `66.68 us` to `65.60 us`
(`-1.62%`). MTE2 moves by just `0.239 us`; the change is reverted. Future
transport work must change physical bytes or geometry. Full evidence is under
`compact-aligned-input-copy/`.
