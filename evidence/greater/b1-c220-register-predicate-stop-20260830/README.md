# CANN 8.5 C220 explicit predicate-register boundary

## Question

The compiler's generic `__clang_cce_vector_intrinsics.h` advertises an
attractive register sequence:

```text
64 x INT32 vcmp_gt -> predicate
predicate + byte zero/one vsel -> 64 x uint8 bool
```

If it were available on 910B, this could replace Greater's production
`Max -> EQ -> half VSEL -> Cast` chain and remove its half materialization.
The compile-only probe used the underlying builtins directly so the C220
high-level `Select` type guard did not decide the result.

## C220 result

Bisheng 8.5 first compiled the UB setup and accepted the explicit builtin
spellings, then rejected the AIV specialization targeting `dav-c220-vec` at
the first explicit predicate-register operation:

```text
error: function type ... of '__builtin_cce_pset_b32'
does not support the given target feature
```

The generic header also leaves its explicit vector load/store feature guards
undefined for C220.  These APIs target a newer explicit vector-register model;
they are not a hidden C220 lowering that can be reached by bypassing AscendC's
Level-2 templates.

## Decision

Stop explicit `vector_s32` / `vector_u8` / `vector_bool` work on CANN 8.5
`dav-c220-vec`.  C220 production must continue to use the UB repeat ISA and
its supported pointer intrinsics.  Future PTO work should disassemble and
schedule those existing C220 instructions rather than importing the newer
predicate-register programming model.

The failed build remains on the B1 host under
`/data/ma-user/c220-register-predicate/`.
