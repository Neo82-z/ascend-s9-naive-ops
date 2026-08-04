# Verified Ascend 910B2C environment

This is the first development-machine fingerprint recorded on 2026-08-02. It
is suitable for compile and correctness work. It is not yet accepted as a
performance baseline because `npu-smi` reports `Health: Alarm` for the NPU.

## Observed stack

| Layer | Observed value |
| --- | --- |
| Device | Ascend 910B2C, 64 GiB HBM |
| Board | IT21HMDB02-B2 |
| OS | openEuler 24.03 LTS, x86_64 |
| CANN toolkit | 8.5.0 (`V100R001C25SPC001B232`) |
| CANN root | `/usr/local/Ascend/cann-8.5.0` |
| CMake | 3.27.9 |
| Host GCC | 12.3.1 |
| Fused compiler | BiSheng/Clang 15.0.5 |
| Driver software | 26.0.rc1 |
| Firmware | 9.0.0.0.205 |

## Target-name mapping

These names belong to different interfaces and are not interchangeable:

| Context | Value | Purpose |
| --- | --- | --- |
| S9 package build | `ascend910b` | Generic CANN compute unit used by `npu_op_kernel_sources` |
| Standalone fused probe | `Ascend910B2C` | Concrete value passed to BiSheng as `--npu-soc` |
| Legacy split AIV backend | `dav-c220-vec` | Old `--cce-aicore-arch` value; rejected by this fused `-x asc` path |

The following fused compiler shape was verified by producing and linking a
minimal device object:

```text
bisheng -x asc --aicore-only --npu-soc=Ascend910B2C ...
ld.lld -m aicorelinux ...
```

Use `scripts/build-kernel-probe.sh` for the repository's reproducible form of
that check. A successful probe proves the compiler path and API compilation;
it does not prove correctness, synchronization safety, or performance.

Before recording timings, resolve or explain the device alarm and capture a
fresh `npu-smi info` snapshot with the benchmark result.

