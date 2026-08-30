# C220 INT32 delta-normalization boundary

## Candidate

For exact signed INT32 Greater, signed `max(a, b)` is exact and the bit-pattern
of `max(a, b) - b` is zero exactly when `a <= b`.  Treating that difference as
unsigned and clamping it with `min(delta, 1)` would replace the production

`Max -> EQ -> half VSEL -> Cast`

chain with

`Max -> Sub -> unsigned Mins(1) -> Cast`

while deleting the packed predicate and half select storage.

## CANN 8.5 / dav-c220 compiler result

An isolated 30 x 128 extreme-value probe established three independent ISA
boundaries:

1. `Mins(LocalTensor<uint32_t>, ..., 1U)` is rejected.  The C220 static
   assertion lists only `half / float / int16_t / int32_t`.
2. Direct `Cast(int32_t -> uint8_t)` is rejected because no matching C220
   `CastIntrinsicsImpl` exists.
3. The signed fallback `Abs(int32_t)` is rejected; the C220 unary intrinsic
   requires a half pointer for this operation.

The failed fused build is retained at
`/data/ma-user/int32-delta-normalize/build`.  It was compiled against CANN and
910B ops 8.5.0 for `Ascend910B2C` and did not produce a runnable candidate.

## Decision

Stop before production integration.  A legal signed fallback needs explicit
sign extraction, positive-part clamp, merge, and two-stage cast: at least
eight Vector operations versus the current four-operation chain.  It cannot
meet the 8% structural admission threshold and would reintroduce scratch that
the unsigned identity was meant to remove.
