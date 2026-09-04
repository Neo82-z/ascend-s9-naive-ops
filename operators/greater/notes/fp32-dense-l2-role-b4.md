# FP32 dense key0 L2-role experiment on Ascend 910B4

Date: 2026-09-04. CANN/OPS 8.5.0, physical Ascend 910B4 V1.

## Question

Official Case5 is already identified as FP32 physical key0: two dense,
contiguous FP32 inputs and a bool output. The official launch sequence runs a
large Mul before Greater. This experiment asks whether the three current-launch
streams should allocate in L2; it does **not** assume that a previous Greater
launch survives in L2.

The capacity proxy is `(16384,1024) > (16384,1024)`: each input is 64 MiB and
the output is 16 MiB. Its 144 MiB Greater footprint exceeds B4's 96 MiB L2.
Every profiled launch is preceded by Mul while the same tensor addresses remain
live. Profiling uses application replay rather than kernel replay so Mul really
executes before every selected Greater launch.

## Input-role sweep

Commit `c15da72` exposes a two-bit FP32 dense input mask: bit 0 disables L2
allocation for SELF and bit 1 for OTHER. The tile, blockDim, MTE2/MTE3 geometry,
queue depths, compute chain and output policy remain identical.

Representative B4 results were:

| FP32 input policy | Greater-only replay (us) | Mul -> Greater (us) |
| --- | ---: | ---: |
| both NORMAL | about 209 | 295.28 / 296.18 |
| SELF DISABLE | about 188 | 282.78 |
| OTHER DISABLE | about 187 | 273.96 |
| both DISABLE | about 187 | **217.70** |

For both-input bypass, the dynamic account retains about 128 MiB GM -> UB,
16 MiB UB -> GM and the same 18.3 us Vector work. Relative to the all-NORMAL
build, the MTE2 active window falls from about 186 us to 162--165 us in kernel
replay. The larger application-replay gain shows that the preceding Mul cache
state is part of the real cost model.

This is not cross-launch Greater reuse. Mul moves about 192 MiB of input/output
data and makes a durable previous-Greater residency assumption invalid on the
96 MiB B4. The successful policy prevents the *current* Greater launch from
allocating its two one-consumer input streams into that contested cache path.

The earlier 54 MiB total-input result was neutral under Greater-only replay.
That did not model the official runner. Repeating the size sweep with a real
Mul before every Greater launch found a sharp stream-length crossover:

| Output elements | Greater footprint | NORMAL (us) | both inputs DISABLE (us) | Delta |
| ---: | ---: | ---: | ---: | ---: |
| 655,360 | about 5.6 MiB | 24.48 | 26.82 | +9.6% |
| 1,048,576 | 9 MiB | 33.08 | 22.80 | -31.1% |
| 2,097,152 | 18 MiB | 48.20 | 36.18 | -24.9% |
| 4,194,304 | 36 MiB | 96.58 | 67.78 | -29.8% |
| 6,072,001 | about 52 MiB | 126.22 | 92.98 | -26.3% |
| 16,777,216 | 144 MiB | 295.28 | 217.70 | -26.3% |

The retained production policy therefore gates both-input bypass at
1,048,576 output elements. The comparison runs once in `Init`; no size branch
is added to the dense main loop. This is a measured stream-length threshold,
not an estimate of B4 L2 capacity.

## Rejected compositions

Two compositions were retested only after the input path changed:

| Candidate | Commit | Task (us) | Delta vs adjacent input-only control | Decision |
| --- | --- | ---: | ---: | --- |
| input bypass + single buffer | `c15da72` | 217.48 | control | retain |
| input bypass + depth-2 dense pipeline | `9832682` | 213.96 | -1.62% | reject |
| input bypass + output bypass | `75b252d` | 237.50 | +9.21% | reject |

The depth-2 candidate preserved the compute leaf and copy geometry but raised
representative per-core MTE2 active time from about 182--186 us to 202--203 us
and MTE3 active time from about 48--52 us to roughly 100--111 us. Its tiny Task
change is not useful overlap and fails the fixed 8% gate.

Disabling the output also lengthened representative MTE2 activity to roughly
203--207 us while Vector remained 18.3 us. The bool write stream therefore
must remain `CACHE_MODE_NORMAL`; treating all three forward streams alike is
incorrect for this memory system.

## Candidate and validation

The superseding gated package commit is
`8b362a0da1d294c1fc55d9663cc15780ddc0ef81`. It combines the production
INT32 changing-input policy with FP32 dense input mask 3, applies the mask only
at or above 1,048,576 elements, and leaves FP32 output normal. The isolated B4
package passed Greater 459/459 and official Case1 at 3.80 us. Profiling the
final installed RUN returned 21.98 us for the 655,360-element protected side
of the gate and 24.94 us for the 1,048,576-element bypass side.

Archive SHA-256:

```text
3b07fb233589243db14a2ef9465e24322094473e1390d951a76cd49a11acf880
```

The local submission artifact is under
`/Users/neo/Downloads/greater-fp32-gated-8b362a0-b4/`.

After an OJ report unexpectedly put Case2 back above 400 us, the packaged
INT32 object was audited directly from the self-extracting RUN. Its SHA-256 was
`8b23bcddf5dc585b10c503a58db7b6199efc34fcb824ebb3488c85ff7acc4eea`,
byte-identical to the previously submitted group-2 package that scored Case2
at 348.54 us. The two archives also contain identical Host `greater.cpp`
sources. FP32 specialization therefore did not remove or alter the INT32
changing-input bypass. The superseding package now extracts the final RUN and
records per-dtype object hashes. It also refuses to package unless INT32 equals
the required known-good hash. The final FP32 object hash is
`5f5420f2b125aed0fb4117bc1074c641e446419f53531f0ff4113b4a623cf4a0`.

OJ determines whether hidden Case5 occupies the same capacity regime. Until
that result arrives, do not generalize the hint to other dtypes or broadcast
families, and do not combine it with the rejected dense pipeline or output
bypass.
