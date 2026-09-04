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

The same 54 MiB total-input proxy remained essentially neutral, so the evidence
supports a capacity/role decision rather than unconditional claims about all
FP32 reads.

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

The retained package commit is `5c3dad3b9b713461c564f3ebe5e1ae5cb4128c1e`.
It combines the production INT32 changing-input policy with FP32 dense input
mask 3 and leaves FP32 output normal. The isolated B4 package passed Greater
459/459 and official Case1 at 4.25 us.

Archive SHA-256:

```text
b9480f19821d8e5d12d473bec6993dddcaf27f46d21b0ef8c9ea4028914b53d6
```

The local submission artifact is under
`/Users/neo/Downloads/greater-fp32-l2-capacity-5c3dad3-b4/`.

OJ determines whether hidden Case5 occupies the same capacity regime. Until
that result arrives, do not generalize the hint to other dtypes or broadcast
families, and do not combine it with the rejected dense pipeline or output
bypass.
