# Greater OJ same-commit runtime variability (2026-08-31)

## Observation

The exact same `ca3691b` submission package was evaluated three times.  All
five cases passed, but the runner exhibited two clearly separated performance
states.

| sample | Case1 | Case2 | Case3 | Case4 | Case5 | sum |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fast 1 | 3.670 | 413.270 | 46.030 | 74.640 | 196.960 | 734.570 |
| slow | 5.508 | 427.932 | 49.852 | 80.348 | 206.628 | 770.268 |
| fast 2 | 4.100 | 414.750 | 45.730 | 76.610 | 196.430 | 737.620 |

The two fast samples differ by only `3.050 us` (`0.42%`) in total.  The slow
sample is `32.648--35.698 us` slower and moves every case in the slower
direction.  The total slow/fast ratio is approximately `1.049`.

## Attribution consequences

- A single OJ comparison cannot attribute changes smaller than this state
  separation to source changes.
- `ca3691b` has a repeatable fast-state level near `736 us`; its `770 us`
  sample is not a source regression.
- The earlier `7c782bc -> f525694` Case2 change of `429.2990 -> 417.3185 us`
  remains encouraging, but no longer proves compact-gather route coverage.
- Descendants containing resident key22 Level-0 VSEL and 128-element group
  alignment did not show the roughly 19% hidden-Case2 reduction measured on
  the B1 key22 proxy.  Hidden coverage of that executor is therefore unknown
  and likely small.
- OJ is retained for correctness, route amplification, and final score
  sampling.  Performance attribution requires fixed-machine interleaved A/B.

The contest leaderboard uses the latest submission rather than the historical
best.  Once a production package reaches a favorable state, further diagnostic
submissions overwrite that score and must be treated as an explicit cost.
