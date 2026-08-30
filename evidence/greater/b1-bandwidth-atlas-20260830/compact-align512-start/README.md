# Compact run-300 512-byte start alignment

This transport-only A/B keeps 48 AIVs, period ownership, request count,
queue depth and logical input bytes fixed. The candidate aligns every
36,000-byte changing request down to a 512-byte GM boundary and reads its
preceding 0-480-byte prefix into existing UB guard capacity.

Five alternating 1000-launch means:

- baseline median: `16.3968 us`;
- aligned-down median: `16.4119 us`;
- change: `+0.09%` (regression).

The added prefix traffic cancels any start-alignment benefit. The experiment
`f74bba6` is reverted by `684284b`; no production source changed. Do not
retry 512-byte align-down without a layout that removes rather than adds GM
bytes.
