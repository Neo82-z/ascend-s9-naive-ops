# Greater naive v0 review notes

## Scope of this cleanup

This cleanup intentionally preserves the author's original kernel structure and
algorithm sketch. It only fixes spelling, malformed identifiers, missing parentheses,
unbalanced braces, and prose that had accidentally been placed in C++ source.

The following items are deliberately **not** solved by this cleanup. They are the next
compile-, correctness-, and profiling-driven tasks on the Ascend 910B machine.

## Current implementation intent

The draft separates three execution paths:

1. Same-shape elementwise comparison.
2. Vector broadcast, such as comparing [M, N] with [N].
3. Scalar broadcast.

Its intended device pipeline is:

    GM inputs
      -> MTE2 / UB input buffers
      -> Vector Compare
      -> packed mask materialization through Select/Cast
      -> MTE3 / uint8-bool output in GM

The initial data-type plan treats FP16 and FP32 as native Compare paths and postpones
other types.

## Deferred compile blockers

- Add the extern C, global, aicore kernel entry expected by CANN.
- Add greater_tiling.h, parse its tiling payload in the kernel entry, and pass the
  values into Greater::Init.
- Verify every DataCopyPad, Compare, Select, Cast, and VecDup overload against the
  actual CANN version installed on the 910B host.
- Verify whether min is available in device code; otherwise use a device-compatible
  expression.
- Verify the provisional scalar-load path. Copying a GlobalTensor into an ordinary
  stack scalar is not assumed to be a valid Ascend C data-movement operation.

## Deferred correctness blockers

- SameShapePath must compare xBuf against oBuf, pass the generated mask into the
  materialization operation, write castBuf, and only then copy it to GM.
- The current bare TBuf flow has no established MTE2 -> Vector -> MTE3 synchronization.
  Choose either a TQue EnQue/DeQue pipeline or verified explicit events/barriers.
- If Host launches more than one AI Core, compute a per-core GM offset and length from
  GetBlockIdx(). Until then, Host must use blockDim = 1.
- Round the packed-mask allocation up to the required mask and UB alignment instead of
  using a raw tileElems / 8.
- Define tail behavior for input copy, vector execution length, mask materialization,
  and uint8 output copy.
- Confirm the exact NaN, +Inf, -Inf, and equality behavior against torch.gt.

## Deferred broadcast blockers

- otherCount * sizeof(T) cannot be used as an unbounded UB allocation.
- A vector of otherCount elements cannot be consumed as cur elements without an
  explicit repeat/modulo/stride strategy.
- General PyTorch broadcasting needs rank, shape, and stride information or a set of
  explicit tiling keys. Scalar/vector/same-shape detection by element count alone is
  insufficient.
- Tile boundaries must respect the broadcast period; otherwise a tile that starts in
  the middle of a row compares against the wrong other offset.

## Deferred UB and performance work

- Replace the fixed 32 KiB-per-input assumption with a Host-side UB budget.
- Account for all live buffers, allocator alignment, mask storage, and temporary space
  before choosing tileElems.
- Remove duplicated constant initialization after the first build is understood.
- Establish a correctness baseline before adding double buffering or multi-core work.

## First on-device milestone

Use the visible official Greater case as the smallest target:

    input dtype: FP16
    x shape: [32, 64]
    other shape: [32, 64]
    output dtype: bool / uint8 storage
    special values: NaN, +Inf, -Inf
    blockDim: 1
    broadcast: disabled

The acceptance sequence is:

1. Source parses with the installed Ascend C compiler.
2. Host and kernel link into the custom operator package.
3. Official case 1 passes accuracy.
4. Record the first official-runner latency.
5. Add one feature or optimization per commit.

## Current development hardware

The available development device reports Ascend 910B2C with 64 GiB HBM, so the compiler
target remains ascend910b. The device health currently reports Alarm; it is suitable
for compilation and functional investigation, but performance numbers should not
become a baseline until the alarm is understood.
