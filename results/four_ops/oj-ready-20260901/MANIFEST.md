# Four-operator OJ checkpoint manifest

- Source commit: `e58610473727b6b55253eb4eba78751566ba0d36`
- Branch: `codex/four-ops-oj`
- Device: Ascend 910B1
- Build toolkit: CANN 9.0.0
- Device matrix: 71/71 cases passed

| Operator | Device cases | Submission ZIP SHA-256 | Embedded `.run` SHA-256 |
| --- | ---: | --- | --- |
| Concat | 16/16 | `695c788835569d56b53d981a0802302a4b777397cc59ec48c9a4c3eefc55470b` | `7fa66b58996cb46628bd4f1e3595814037a6f244d10ad5d72c6f0bc7f995ea39` |
| IndexAdd | 20/20 | `77fe305773f46d2a9c9d59e7ffd62f28a0e05920e62ff72030d2a9f85b70a713` | `cb667014f2ec6e4c288f487f8f2ac54cba76572cc57e3e5794e2e15faa01ced6` |
| Transpose | 20/20 | `d6faaa9954b85b38f8032d471b8a71b6e1abd7a7ba99b1831004f290f193faa8` | `3e1753e0e958a6b7db4e7b013c361e8eda1facbcee5359d4dbf6d04ba8aa22bb` |
| SquareSumV1 | 15/15 | `fef29e46869c8eb07ebba79719f05f3718fdc357f396e7927c3ebf8eeb3fcab7` | `0026386801254df7c29fe4ca2422ca961a24fb3ab40ff54b23e6b8632f6c191d` |

Each ZIP passed `unzip -t`; its checked-in Host, Kernel and CMake files are
byte-identical to this source commit. No AppleDouble or `.DS_Store` entry is
present.

The organizer `run.sh` cannot be used as evidence on this temporary image:
its pre-test `aclnnMul` warm-up fails because this CANN installation has no Mul
binary. The operator matrices use the same organizer-compatible ACLNN/PyBind
calling boundary but omit that unrelated warm-up.

The repository target remains CANN 8.5.0. Before uploading to an OJ that still
runs CANN 8.5.0, rebuild and restage the `.run` files on CANN 8.5.0; do not
assume a CANN 9.0 binary package is backward compatible.
