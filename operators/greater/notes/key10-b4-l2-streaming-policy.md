# INT32 key10/key11 changing-stream L2 policy (B4)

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

The option remains OFF by default until B1 and OJ results are available. A B1
result can differ because its L2 is 192 MB, but the preceding Mul and the lack
of within-launch reuse still make this policy a plausible candidate. Do not
infer a 200 us score reduction from the B4 proxy: the structural finding is a
roughly 17--21% reduction on large key10/key11 executions, and OJ is needed to
map that percentage to hidden Case2.
