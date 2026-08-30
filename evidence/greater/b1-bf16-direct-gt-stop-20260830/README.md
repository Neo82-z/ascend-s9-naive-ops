# CANN 8.5 / C220 native BF16 compare boundary

The production BF16 Greater path widens both inputs to FP32 before comparing.
Commit `574cf85` bypassed the AscendC Level-2 policy and called packed
`vcmpv_gt` directly with BF16 UB operands to test whether a native C220
instruction was reachable.

Bisheng targeting `Ascend910B2C` / `dav-c220` rejected the kernel before code
generation:

```text
greater_vector_issue_bf16_direct_gt_compile.asc:38:9: error:
the 2nd parameter maybe need a type '__ubuf__ half *'
```

This is a compiler/intrinsic type boundary, not a performance result.  Native
packed BF16 compare cannot replace the two exact BF16-to-FP32 conversions on
CANN 8.5 C220.  Revert the compile probe and do not add a production dtype
route for it.

The failed build directory remains on the B1 host at
`/data/ma-user/bf16-direct-gt-compile/`.
