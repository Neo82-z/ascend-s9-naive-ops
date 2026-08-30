# INT32 repeat-stride boundary rejection

## Hypothesis

For INT32, a 2048-element row has a 256-block UB stride and exceeds the
8-bit binary repeat-stride limit.  A 1984-element tile has stride 248, so
zero-stride Min/Max can consume the reused row directly and the released
materialization space permits a larger row batch.

## Controlled result

The compile-only candidate fixes the tile cap at 1984; production source is
unchanged.  The `(80,1,9001) > (80,8,9001)` proxy is otherwise identical.

| plan | key | Task median |
|---|---:|---:|
| automatic wide tile / batch 1 | 9 | 30.74 us |
| 1984 tile / direct strided MinMax | 20 | 36.32 us |

The candidate regresses by 5.58 us (18.15%).  Its three Task samples are
37.10, 36.32 and 36.12 us.

The legal Vector stride is real, but the 9001-element run changes from one
segment to five.  Added per-segment reused loads and fixed MTE/queue work cost
more than eliminating materialization.  Do not add 1984 to the production
