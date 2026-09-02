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

## Packaging incident and permanent gate

The first `53ebbb3` ZIP set was not source-consistent for Concat,
SquareSumV1, or Transpose. The final source tree had reverted their rejected
experiments, but the fixed `build/<operator>-910b` directories were reused.
CANN refreshed the package and object timestamps while retaining the older
kernel source under `customize_impl/dynamic`. The organizer's source audit
correctly rejected all three archives. IndexAdd matched because its accepted
kernel did not change between the two builds.

This was reproduced locally by extracting every `.run` and comparing its
embedded `dynamic/<operator>.cpp` byte-for-byte with the public
`op_kernel/<operator>.cpp`. The production scripts now enforce two independent
gates:

1. `build.sh` removes only the resolved per-operator generated build directory
   before configuring, and refuses a symlinked or unexpected target.
2. `zip_op.sh` extracts the `.run` and refuses to create a ZIP unless the two
   kernel sources are identical.

The originally delivered three archives are invalid regardless of their B4
correctness results. A coherent recovery set was created from the exact
`e8b99bd` public sources paired with the already B4-tested runtime packages;
all four recovery archives passed the new byte-for-byte identity audit.
