# B4/CANN 8.5 INT32 exact validation

This directory records the clean submission validation performed on
2026-08-27 (Asia/Shanghai) for the INT32 exact/UB-tier Greater changes.

## Environment

- OS: EulerOS 2.0 SP10, aarch64
- Device: Ascend910B4 V1, 32 GiB HBM
- CANN toolkit: 8.5.0
- 910B ops package: 8.5.0
- Python: 3.9.10
- Driver: 25.5.1
- Remote validation commit: `48424dc1fc48b64c46dee96bf0f03c5873efe205`
- Hardware fingerprint: `5ae7badb6889426d1492119087fc8c73b8a04a70f7172d6e6f646c253186aa2e`

The validated production configuration was
`core0-mte3r8-db1-mp1-cp1-i32rb1-i32maxeq1-i32ubflat1-i32tile10752`.

## Results

- Clean CANN 8.5 configure, kernel compile, package and isolated OPP install:
  passed.
- Large correctness matrix: 422/422 passed.
- Public official Greater case1, using the unmodified runner and its Mul cache
  prelude: correctness and performance passed at 3.780 us.
- Clean EulerOS/aarch64 submission archive SHA256:
  `b72cffc8d75a9186cdea37296b243a9c14486e6d564fcafeb6643c89be821acc`.

The public official `test_op.py` contains only `case1`. Requesting case2 through
case5 produces `KeyError` before the custom operator is called; those hidden
cases can only be evaluated by the OJ. This is not counted as an operator
failure.

The upload-ready archive was copied outside the repository to
`/Users/neo/Downloads/greater-20260827T005502Z-48424dc1fc48.zip`.

See `evidence/build/device-identity.json`, `evidence/correctness.log`,
`evidence/official/case-1.log`, `PACKAGE_INFO.txt`, and `ARCHIVE_SHA256.txt` for
the raw records.
