# Four-operator B4 physical follow-up

Date: 2026-09-02. Device: Ascend910B4. Toolchain: CANN/ops 8.5.0,
EulerOS aarch64, GCC 10.3. The comparison base is `757dc95` and the initial
candidate is `e8b99bd`. Each operator was clean-built, installed into an
operator-specific OPP root, and exercised through the official PyBind bridge.

The correctness matrices deliberately cover the generic behavior instead of
only the proposed fast path:

| Operator | Device matrix | Covered edge classes |
|---|---:|---|
| Concat | 20 / 20 | four dtypes, positive/negative axes, rank 2/3, aligned and unaligned extents |
| IndexAdd | 30 / 30 | five dtypes, duplicate indices, negative axes, short rows, empty index |
| SquareSumV1 | 21 / 21 | FP16/FP32/BF16, single/multiple axes, keep/no-keep, scalar output |
| Transpose | 28 / 28 | four dtypes, rank 1--4, several permutations, empty dimension |

The official Case1 runner reports `Task Duration(us)` multiplied by one
million. Dividing its raw `time_use` by one million gives:

| Operator | `757dc95` | `e8b99bd` | Delta | Decision |
|---|---:|---:|---:|---|
| Concat | 12.94 us | 12.94 us | 0.0% | reject aligned flat-DMA branch |
| IndexAdd | 11.24 us | 9.37 us | -16.6% | retain packed exact INT8 stores |
| SquareSumV1 | 3.15 us | 3.25 us | +3.2% | reject aligned-output branch |
| Transpose | 8.11 us | 8.20 us | +1.1% | reject address-template cache |

This comparison is a selection gate, not a claim that a single public case
fully predicts hidden OJ shapes. Concat was exactly unchanged, while the
SquareSumV1 and Transpose differences are small enough to be noise but provide
no reason to retain extra branches. IndexAdd is the only change with a large,
directionally clear B4 signal, so the production candidate retains it alone.

The retained IndexAdd path packs eight modulo-narrowed INT8 values into one
64-bit UB store and leaves the unaligned remainder on the original typed
fallback. It does not alter broadcasting, index semantics, duplicate-index
handling, accumulation width, tiling, or the public operator contract.
