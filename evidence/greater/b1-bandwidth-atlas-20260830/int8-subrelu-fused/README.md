# Fused exact INT8 compare

This experiment replaces the non-scalar INT8 `Compare -> Select -> Cast`
tail with one `SubReluCast<half, int8_t>` instruction. INT8 inputs widen to
half exactly. A positive integer difference remains a non-zero output byte,
while subtraction plus ReLU maps every non-positive difference to zero. The
bool destination therefore consumes the fused byte result directly.

## Provenance

- SoC: Ascend910B1, 48 profiled AIVs
- CANN / 910B ops: 8.5.0 / 8.5.0
- candidate commit: `39281e156e5ed92712458536df7572c26693b882`
- exact baseline commit: `5b3e44856c2d16fd1203549c5e793303920ac503`
- proxy output: 6,072,000 elements per launch, INT8
- baseline protocol: three repeats, five profiler warmups
- candidate protocol: five repeats, five profiler warmups
- scope: one selected Greater launch with PipeUtilization
- correctness: complete large matrix passed, 441/441

## Result

| path | baseline Task | candidate Task | change | Vector change |
|---|---:|---:|---:|---:|
| dense | 19.76 us | 18.94 us | -4.15% | -35.50% |
| row-repeat | 22.16 us | 19.52 us | -11.91% | -43.15% |
| reused-other | 83.14 us | 77.92 us | -6.28% | -17.73% |
| reused-self | 81.22 us | 76.56 us | -5.74% | -18.34% |

The middle-axis paths are already transport-dominated: their MTE2 windows
change by only +0.31% and +1.82%, while MTE3 changes by +2.57% and +3.37%.
Consequently the large Vector reduction becomes only a 5.7%--6.3% Task
reduction there. Row-repeat retains an 11.9% end-to-end gain.

## Decision

Keep as a production candidate. The change is dtype-local, does not add a
tiling key or runtime route, and passes all 441 large correctness cases. It is
expected to help an INT8 hidden case by a few microseconds, not to provide the
next Case2-scale structural gain.

The next isolated experiment may remove the now-unused mask, ones, and select
UB allocations for non-scalar INT8. That follow-up must prove a planner or
batch/tile change; freeing UB without changing the physical plan is not by
itself a performance result.
