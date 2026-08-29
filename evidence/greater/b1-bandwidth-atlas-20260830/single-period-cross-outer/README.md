# Single-period cross-outer admission

## Contract

The production exception is intentionally narrow:

- INT32 one-side-reused inner-run;
- one unique changing period;
- enough outer coordinates to occupy every AIV;
- the shortest physical period batch is at least 12000 bytes;
- direct INT32 repeat lowering remains legal;
- changing-row block removal remains at least 25% after accounting for added
  reused-row loads.

The established multi-period cross-outer contract remains unchanged at a
16 KiB minimum batch and `uniquePeriodCount >= blockDim`.

## B1 results

All profiles use CANN 8.5.0, 40 AIVs, the same
`(2024,1,1,100) > (1,1,30,100)` proxy, and five warmups.

| build | key | Task median | MTE2 mean | interpretation |
|---|---:|---:|---:|---|
| pre-admission baseline | 21 | 135.26 us | 124.78 us | changing period reloaded across outer |
| final scoped admission | 27 | 71.22 us | 18.53 us | one changing period shared across outer |

Task improves by 64.04 us (47.35%). The intermediate global 12000-byte
threshold routed the multi-period resident control to key27 and regressed it
to 65.20 us. The final split admission restores that control to key22 at
36.56 us while preserving the single-period result.

The ordinary reused-self control remains on key21 near 48.5 us and the dense
control remains on key0 near 43.3 us. The reverse single-period proxy remains
on key11; reused-other support is deliberately deferred to a separate stage.

## Packed gather epilogue

The first packed attempt used `BroadcastRows` and was intentionally rejected:
its output retained the 128-element UB row pitch while the changing period and
MTE3 path consumed 100-element packed rows. The mismatch phase repeated every
eight rows, confirming a layout-contract error rather than a transport error.

The accepted implementation reuses the compact-gather offset owner already
validated by key21. It loads the complete 12000-byte changing period
contiguously, gathers the reused row into the same packed layout, performs one
flat exact compare and writes the 3000-byte bool period contiguously.

| build | key | Task median | MTE2 mean | Vector mean | MTE3 mean |
|---|---:|---:|---:|---:|---:|
| scoped row-pitched admission | 27 | 71.22 us | 18.53 us | 11.03 us | 44.01 us |
| packed gather epilogue | 27 | 49.12 us | 14.55 us | 25.87 us | 13.06 us |

The packed epilogue improves Task by another 22.10 us (31.03%). The final
build passed the public official case, the 335-case standard matrix and the
441-case large matrix. Resident, ordinary reused-self and dense controls stay
