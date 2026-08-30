# Rejected aligned DataCopy fast path

Commit `e82577d` replaced DataCopyPad with DataCopy when a compact changing
period had an aligned GM offset and a 32-byte-multiple packed size. It changed
no bytes, queue depth, computation, output transfer, routing, or blockDim.

In a same-window five-repeat B1 comparison, the original DataCopyPad path is
`66.68 us` and the aligned DataCopy path is `65.60 us`, a `1.62%` improvement.
MTE2 changes from `35.587 us` to `35.348 us`; Vector is unchanged at
`37.913 us`. This is below the 5% admission gate and too small to justify a
runtime alignment branch in the shared compact loader.

The change was reverted in `d5a715b`. Raw paired summaries are retained beside
this file. Further compact transport work must change bytes or geometry, not
only the high-level API spelling.
