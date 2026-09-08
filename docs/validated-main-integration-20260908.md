# Validated main integration (2026-09-08)

This integration promotes only branches with positive hardware evidence and a
complete correctness record.  Experimental branches remain available for
follow-up, but are not ancestors of the integrated main candidate.

## Included

| Branch | Integrated tip | Evidence used for acceptance |
| --- | --- | --- |
| `codex/greater-key10-l2-schedule-b1` | `e143ce9` | Repeated OJ recovery of the Greater golden result, including the Case2 changing-input cache-role win and gated FP32 Case5 win. |
| `codex/four-ops-physical-v2` | `1f377d7` | B4 correctness and Task wins for Transpose unaligned suffix batching, SquareSumV1 ownership-aware tiling, and the initial IndexAdd physical fast path. |
| `codex/index-add-physical-fastpaths-20260904` | `cbcff0d` | B4 wins for streamed-index vector filtering and packed source batches; the rejected 32 KiB follow-up is not present in the final planner. |
| `codex/index-add-resident-vector-filter-20260904` | `7d52bec` | B4 Task wins and boundary checks for resident-index key5, including the final Compare-tail and DMA-padding fixes. |
| `codex/concat-dense-input-groups-20260904` | `53a7eed` | Full device correctness and interleaved B1 wins for dense TensorList grouping, with neutral fallback controls. |

## Deliberately not included

- `codex/greater-key10-wavefront-b1`: positive B1 proxy evidence, but OJ
  coverage is not yet established; keep isolated until an OJ result accepts it.
- Greater panel, superrow/group2, locality AUTO, small-expand, and period-panel
  branches: local mechanisms or proxy wins did not improve OJ, or validation is
  incomplete.
- Four-operator compact-plan, Transpose/Concat transport, and SquareSum split
  reduction branches: opt-in experiments or incomplete performance validation.
- Probe-only and explicitly rejected branches.

## Post-merge checks

- The integrated Greater Host/Device source matches `e143ce9`.
- IndexAdd matches `7d52bec`; Transpose and SquareSumV1 match `1f377d7`;
  Concat matches `53a7eed`.
- The excluded branch tips above are not ancestors of this integration.
- Python sources compile.  Host/model unit checks pass where their dependencies
  are available; Torch/NPU correctness tests still require the CANN device
  environment.
