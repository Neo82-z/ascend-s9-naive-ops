# INT32 key10/key11 changing-stream L2 policy (B4 and OJ/B1)

## Result

Physical INT32 key10/key11 have two different cache roles:

- the reused row should retain normal L2 policy;
- the changing operand is read once by this executor and should bypass L2 for
  the large steady-state cases;
- output remains normal. Disabling output caching, or disabling both input and
  output caching, was slower than changing-input-only bypass.

The implementation selects the changing operand as
`OPPOSITE_SIDE<Policy::SIDE>`. It therefore applies the same role policy to
key10 (reuse self) and key11 (reuse other), rather than hard-coding an operand
name.

## Controlled transport roofline

The B4 roofline used the production batch geometry: every 30-row period is
transported as `12 + 12 + 6`, with 32 periods per core. Normal and bypass runs
had exactly 97 MTE2 and 97 MTE3 commands per core, 3,840 KiB read and 960 KiB
written per core. The full changing stream is 157.3 MB and output is 39.3 MB,
so the streamed working set is larger than the B4 96 MB L2.

Representative independent-duplex wall times:

| Policy | Time (us) |
| --- | ---: |
| all normal | 317.49 |
| changing input bypass | 207.25 |
| output bypass | 295.58 |
| both bypass | 294.21 |

Changing-input bypass raised active MTE2 bandwidth per AIV from about 13.8 to
17.9 GB/s without changing transport work. L2 no longer allocated the cold
changing stream; the small reused stream continued to use normal caching.

## Real Greater A/B

The A/B packages came from the same source commit and changed only
`ASCEND_S9_GREATER_INT32_PIPELINE_CHANGING_L2_BYPASS`.

| Shape / role | Normal (us) | Bypass (us) | Delta |
| --- | ---: | ---: | ---: |
| key10 direct long, `(1280,1,1024)` vs `(1280,30,1024)` | 277.95 | 219.94 | -20.9% |
| key10 materialized long, `(400,1,3000)` vs `(400,30,3000)` | 261.97 | 217.34 | -17.0% |
| key11 direct mirror long | about 279.4 | about 222.0 | about -20.6% |
| key10 materialized short, 7.2M outputs | 50.42 | 50.60 | neutral |
| key10 full-period small control | 12.24 | 11.86 | neutral |

For the key10 direct-long case, dynamic Vector, MTE2 and MTE3 command counts
and bytes were unchanged. MTE2 active time fell from about 229--231 us to
177 us, and active bandwidth rose from about 16.5 to 21.4 GB/s. MTE3 also
shortened because it no longer contended with L2 allocation for the cold input.
The gain survived a preceding Mul launch.

The bypass build passed the Greater correctness matrix, 335/335.

## Interpretation and limits

The 216 MiB cache-pressure sweep used during investigation was an intentional
experiment, not behavior inserted by the official runner. The official runner
does naturally execute Mul before Greater; its large working set is sufficient
to make cross-launch retention unreliable on B4. The candidate does not depend
on cross-launch phase or persistent workspace.

This is a bandwidth and cache-allocation result, not a compute-leaf result. It
works for both direct and materialized leaves and for both broadcast directions.
It does not apply to key27/key28, where cross-outer/resident reuse changes the
cache role of the nominally changing operand.

The SquareSumV1 counterexample is an important limit on the interpretation:
`CACHE_MODE_DISABLE` made its large contiguous FP16 key0 substantially slower.
Large footprint alone therefore does not select a cache policy. Transaction
geometry, cache-line spatial use, reuse distance and read/write contention all
matter. For Greater key10 the measured normal-policy read hit was only about
0.013--0.02%, while normal and cache-disabled builds reported the same main
memory read volume. The precise conclusion is that the cache-disabled access
mode improved this key10 changing-stream geometry, not that every stream larger
than L2 should bypass the cache.

## Schedule-level memory roles

The result changes the cost model, rather than merely selecting a better
`CacheMode` constant. Cache allocation is a property of the data object's role
in the selected schedule:

| Schedule object | Observed role in key10/key11 | Supported policy |
| --- | --- | --- |
| reused operand | small, consumed repeatedly | normal |
| changing operand | large, forward stream, consumed once | disable for the audited long pipeline |
| output | forward stream sharing the lower write path | normal |

The planner should eventually represent these as `REUSED`, `STREAMING_READ`
and `STREAMING_WRITE`, then lower the roles into a `CachePlan` only after loop
order has been chosen. The decision inputs must include reuse count and
distance, bytes per core, transaction geometry and MTE2/MTE3 contention.
Tensor size by itself is insufficient, as the SquareSumV1 cache-disable
counterexample demonstrates.

This also sharpens the bidirectional-broadcast result. key10 and key11 gain
symmetrically because the implementation selects the changing side as the
opposite of `Policy::SIDE`. The policy is not tied to the spelling `self` or
`other`; swapping operand direction preserves the semantic memory roles.

Three earlier negative experiments must not be conflated with this result:

- 216 MiB intentional pollution tested whether state survives across launches;
- combined changing-input plus output bypass tested two roles at once;
- forward/reverse Greater-only traversal tested warm boundary reuse under a
  different launch sequence.

None isolated whether the single-launch, one-consumer changing stream should
allocate in L2. They close their exact variants, not role-based input bypass.

## Role transition after loop reordering

The bounded cross-outer `G=2` schedule provides a direct test of why the cache
decision belongs after schedule selection. The same logical operand that is a
one-consumer stream in key10/key11 becomes a two-consumer resident panel in
key27/key28. The grouped executor therefore does **not** inherit key10/key11's
cache-disable hint; it uses normal caching while reducing physical GM -> UB
traffic by 48.4% and Task by about 67--68% on the B1 proxy.

This is not contradictory to the input-only bypass result. They optimize two
different lowered roles:

| Executor | Operand role | Lowering |
| --- | --- | --- |
| key10/key11 | consumed once per outer coordinate | streaming MTE2, L2 allocation disabled |
| bounded key27/key28 | consumed by a small outer group | resident MTE2, normal cache |

The planner must therefore derive `CachePlan` from the chosen loop nest, not
from tensor identity or size. A later schedule transformation is allowed to
change a tensor's memory role and must recompute the cache policy accordingly.

## OJ / Ascend 910B1 result

The exact packaged commit was
`d872d4b92bbd87184591e42aff416402116bfc03`. It passed the isolated B4
correctness matrix 457/457 before submission.

| Case | production control (us) | cache-role candidate (us) | delta (us) |
| --- | ---: | ---: | ---: |
| 1 | 4.11 | 3.99 | -0.12 |
| 2 | 414.86 | 347.17 | **-67.69** |
| 3 | 44.91 | 46.38 | +1.47 |
| 4 | 77.03 | 75.46 | -1.57 |
| 5 | 198.53 | 198.21 | -0.32 |
| total | 739.44 | 671.21 | **-68.23** |

Case2 improved by 16.3%; about 99.2% of the total improvement came from
Case2. This closely matches the 17--21% range measured on the B4 long proxies
and establishes that the role-based policy transfers from the 96 MiB B4 L2 to
the 192 MiB B1 environment. The result also validates the earlier identity
chain: hidden Case2 materially consumes the physical key10 multi-batch
executor.

The option remains OFF by default in the general repository configuration; the
submission packager enables it explicitly and records the setting in
`PACKAGE_INFO.txt`. Commit `d872d4b` is the immutable 671.21 production
baseline for subsequent Case2 work.
