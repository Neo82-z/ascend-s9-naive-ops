# Four-operator OJ baseline

This checkpoint adds correctness-first Ascend C implementations for the four
S9 operators that follow `Greater`.  It is deliberately smaller than the
`Greater` policy system: every operator has one generic semantic fallback and
only the obviously reusable fast paths.

## Shared scheduling invariant

Scalar stores from different AIV cores must not update the same 32-byte GM
block.  Host tiling therefore gives every core a contiguous, 32-byte-aligned
output range.  Operations with stronger semantic ownership use a larger unit:

- `Concat`: a complete output row;
- `IndexAdd`: a complete `[destination-axis, inner]` outer slab;
- `Transpose`: a contiguous output tile;
- `SquareSumV1`: a contiguous output tile, or a whole batch of reduction rows.

Scalar-heavy paths materialize consecutive results in UB and issue one MTE3
write.  This is both safer and cheaper than issuing one scalar GM store per
result.

## Operator designs and numerical rules

### Concat

Host collapses every input to `[outer, concat-axis, inner]`, validates all
non-concatenated dimensions and records byte prefixes for at most 64 dynamic
inputs.  Device assigns complete output rows to cores and copies every input
segment in 16 KiB DMA tiles.  Zero-length inputs are valid and consume no DMA.
Concat performs no arithmetic, so FP16, FP32, INT32 and INT8 outputs are
bit-preserving.

### IndexAdd

Host collapses tensors to `[outer, axis, inner]`.  A core owns the whole
destination axis of an outer slab, scans `index` in program order and writes
each destination element once.  Duplicate indices are consequently
deterministic and require no atomics.

For FP16 and BF16, each addition is evaluated through FP32 and rounded back to
the storage type before the next source item.  FP32 accumulates in FP32.  INT8
and INT32 use typed integer addition; the published finite ranges are expected
not to overflow INT32.

### Transpose

Host validates a rank-at-most-eight permutation and emits output shape plus
the input stride associated with every output axis.  Identity permutations use
contiguous MTE2/MTE3 copies.  The generic path decodes each output linear index,
loads the corresponding input scalar into a UB tile and commits the complete
tile with MTE3.  Transpose performs no arithmetic and is bit-preserving for
FP16, FP32, INT32 and INT8.

### SquareSumV1

The semantic result is

```text
output[remaining coordinates] = sum(input[all reduced coordinates] ** 2)
```

Host normalizes axes and selects one of three paths: contiguous reduced axes,
arbitrary axes, or a batched last-axis row reduction.  The two regular paths
use vector square/reduction; arbitrary axes retain a scalar address fallback
but batch output stores through UB/MTE3.  FP16 and BF16 values are converted to
FP32 for square and accumulation, then rounded once on output.  FP32 remains
FP32 throughout.  Reducing an empty extent produces the additive identity
zero.

## Device evidence

The final source snapshots were clean-built with CANN 9.0 for Ascend 910B1,
packaged independently and installed into isolated OPP roots.  The direct
PyBind matrices passed 71 device cases:

| Operator | Cases | Coverage |
| --- | ---: | --- |
| Concat | 16 | 4 dtypes, negative axes, empty inputs, unaligned rows |
| IndexAdd | 20 | 5 dtypes, duplicate indices, first/middle/last axes |
| Transpose | 20 | 4 dtypes, identity/general permutations, empty tensors |
| SquareSumV1 | 15 | 3 dtypes, contiguous/general/all axes, empty reduction |

The organizer runner on this temporary image cannot start because its unrelated
warm-up `Mul` binary is absent.  The custom operators were therefore verified
through the organizer-compatible PyBind ACLNN bridge without that warm-up.
These are OJ-submittable correctness baselines, not claims of leaderboard-level
performance.
