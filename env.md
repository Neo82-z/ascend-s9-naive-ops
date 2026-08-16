# ModelArts Ascend 910B4 环境

这份记录来自 S9 赛季使用的华为云 ModelArts Notebook，采集于
2026-08-03。它用于复现编译与正确性测试环境；正式性能数据仍应同时记录
代码 commit、测试 case、runner 配置和计时结果。

## 环境摘要

| 项目 | 观测值 |
| --- | --- |
| NPU | Ascend 910B4 V1，单卡，32 GiB HBM |
| 设备状态 | `OK` |
| 驱动 | 25.5.1 |
| CANN Toolkit | 8.5.0 |
| CANN Ops | `Ascend-cann-910b-ops` 8.5.0 |
| BiSheng | Clang 15.0.5 |
| CANN 根目录 | `/home/ma-user/Ascend/cann-8.5.0` |
| 操作系统 | EulerOS 2.0 SP10，aarch64 |
| CPU | Kunpeng 920 |

## 目标名称

- 硬件型号与 ATC SoC 名称：`Ascend910B4`。
- Ascend C 平台枚举：`ASCEND910B`，覆盖 910B1～910B4、910B2C 等型号。
- `NPU ID: 7` 是 Notebook 透传的逻辑设备编号，不表示实例拥有八张卡。
- 容器中显示的 192 核和 1.5 TiB 内存可能是宿主机视图，不应直接当作
  Notebook 的实际 CPU/内存配额。

性能证据入口要求显式声明预期的物理型号，避免把 simulator target 当成真机：

```bash
export ASCEND_S9_EXPECTED_PHYSICAL_SOC=Ascend910B4
```

正式 profile/trace 还必须先由干净 commit 构建并加载唯一的产物环境：

```bash
source /home/ma-user/Ascend/cann-8.5.0/set_env.sh
export ASCEND_S9_EXPECTED_PHYSICAL_SOC=Ascend910B4
./scripts/build-greater-experiment.sh 0 8 ON
# source 构建输出最后一行给出的 build/.../experiment.env
```

门禁会把物理卡、PCIe、CANN Toolkit/Ops、`ASCEND_OPP_PATH`、CMakeCache、
Git commit、完整 installed-OPP 文件树和 case wrapper SHA256 绑定到同一证据
目录。脚本会先剔除并记录 PATH/LD_LIBRARY_PATH 中残留的旧 CANN package
条目，再验证实际工具与环境根；旧版 `experiment.env`、脏 build input 或多个
npu-smi/ACL 可见设备都会直接失败。

脚本随后分别记录并校验：物理 `Ascend910B4`、正式包的通用 compute unit
`ascend910b`，以及仅在 trace 中出现的 simulator target（当前为
`Ascend910B1`）。这三个字段含义不同，不要求字符串相等。

## 原始检查输出

<details>
<summary>展开完整终端记录</summary>

```text
[ma-user work]$npu-smi info -l
        Total Count                    : 1

        NPU ID                         : 7
        Chip Count                     : 1

[ma-user work]$npu-smi info -t board -i 7 -c 0
        NPU ID                         : 7
        Chip ID                        : 0
        Chip Type                      : Ascend
        Chip Name                      : 910B4
        Chip Version                   : V1
        Board ID                       : 0x34
        PCB ID                         : NA
        BOM ID                         : 1
        VDie ID                        : DE36A664 00E04345 6DBD7112 98500485 104301E3
        NDie ID                        : 00000000 00000000 00000000 00000000 00000000
        Chip Position ID               : 0
        PCIe Bus Info                  : 0000:42:00.0
        Firmware Version               : NA
[ma-user work]$npu-smi info -t health -i 7 -c 0
        Health Status                  : OK
        Error Code                     : NA
        Error Information              : NA
[ma-user work]$cat /usr/local/Ascend/driver/version.info 2>/dev/null
Version=25.5.1
ascendhal_version=7.35.23
aicpu_version=1.0
tdt_version=1.0
log_version=1.0
prof_version=2.0
dvppkernels_version=1.1
tsfw_version=1.0
Innerversion=V100R001C23SPC006B220
compatible_version=[V100R001C19],[V100R001C20],[V100R001C21],[V100R001C22],[V100R001C23]
compatible_version_fw=[7.0.0,8.9.9]
package_version=25.5.1
[ma-user work]$cat /usr/local/Ascend/firmware/version.info 2>/dev/null
[ma-user work]$command -v atc
/home/ma-user/Ascend/cann-8.5.0/bin/atc
[ma-user work]$command -v bisheng
/home/ma-user/Ascend/cann-8.5.0/bin/bisheng
[ma-user work]$command -v ccec
/home/ma-user/Ascend/cann-8.5.0/bin/ccec
[ma-user work]$command -v opc
/home/ma-user/Ascend/cann-8.5.0/bin/opc
[ma-user work]$readlink -f /home/ma-user/Ascend/cann
/home/ma-user/Ascend/cann-8.5.0
[ma-user work]$ls -ld /home/ma-user/Ascend/cann*
lrwxrwxrwx  1 ma-user ma-group   31 Mar 30 20:42 /home/ma-user/Ascend/cann -> /home/ma-user/Ascend/cann-8.5.0
drwxr-x--- 15 ma-user ma-group 4096 Mar 30 20:46 /home/ma-user/Ascend/cann-8.5.0
[ma-user work]$bisheng --version
2026-01-13T09:46:36+08:00 clang version 15.0.5 (clang-5c68a1cb1231 flang-5c68a1cb1231)
Target: aarch64-unknown-linux-gnu
Thread model: posix
InstalledDir: /home/ma-user/Ascend/cann-8.5.0/bin
[ma-user work]$# 3. 查 Toolkit、ops 等组件的真实版本
[ma-user work]$find /home/ma-user/Ascend/cann-8.5.0 -maxdepth 6 -type f \
>   \( -name '*install.info' -o -name 'version.info' \) \
>   -exec grep -H -E '^(version|version_dir|package_name|architecture)=' {} \;
/home/ma-user/Ascend/cann-8.5.0/opp/version.info:version_dir=cann
/home/ma-user/Ascend/cann-8.5.0/aarch64-linux/ascend_toolkit_install.info:package_name=Ascend-cann-toolkit
/home/ma-user/Ascend/cann-8.5.0/aarch64-linux/ascend_toolkit_install.info:version=8.5.0
/home/ma-user/Ascend/cann-8.5.0/aarch64-linux/ascend_ops_install.info:package_name=Ascend-cann-910b-ops
/home/ma-user/Ascend/cann-8.5.0/aarch64-linux/ascend_ops_install.info:version=8.5.0
/home/ma-user/Ascend/cann-8.5.0/share/info/ops_math/version.info:version_dir=cann
/home/ma-user/Ascend/cann-8.5.0/share/info/dflow-executor/version.info:version_dir=cann
/home/ma-user/Ascend/cann-8.5.0/share/info/metadef/version.info:version_dir=cann
/home/ma-user/Ascend/cann-8.5.0/share/info/ops_nn/version.info:version_dir=cann
/home/ma-user/Ascend/cann-8.5.0/share/info/ncs/version.info:version_dir=cann
/home/ma-user/Ascend/cann-8.5.0/share/info/ops_legacy/version.info:version_dir=cann
/home/ma-user/Ascend/cann-8.5.0/share/info/asc-tools/version.info:version_dir=cann
/home/ma-user/Ascend/cann-8.5.0/share/info/pto_isa/version.info:version_dir=cann
/home/ma-user/Ascend/cann-8.5.0/share/info/dvpp/script/version.info:version_dir=cann
/home/ma-user/Ascend/cann-8.5.0/share/info/dvpp/version.info:version_dir=cann
/home/ma-user/Ascend/cann-8.5.0/share/info/ops_cv/version.info:version_dir=cann
/home/ma-user/Ascend/cann-8.5.0/share/info/acl_extend/version.info:version_dir=cann
/home/ma-user/Ascend/cann-8.5.0/share/info/hixl/version.info:version_dir=cann
/home/ma-user/Ascend/cann-8.5.0/share/info/opbase/version.info:version_dir=cann
/home/ma-user/Ascend/cann-8.5.0/share/info/hccl/version.info:version_dir=cann
/home/ma-user/Ascend/cann-8.5.0/share/info/graph_autofusion/version.info:version_dir=cann
/home/ma-user/Ascend/cann-8.5.0/share/info/ops_transformer/version.info:version_dir=cann
/home/ma-user/Ascend/cann-8.5.0/share/info/tbe-tik/version.info:version_dir=cann
/home/ma-user/Ascend/cann-8.5.0/share/info/asc-devkit/version.info:version_dir=cann
/home/ma-user/Ascend/cann-8.5.0/share/info/oam_tools/version.info:version_dir=cann
/home/ma-user/Ascend/cann-8.5.0/share/info/aoe/version.info:version_dir=cann
/home/ma-user/Ascend/cann-8.5.0/share/info/hcomm/version.info:version_dir=cann
/home/ma-user/Ascend/cann-8.5.0/share/info/ge-compiler/version.info:version_dir=cann
/home/ma-user/Ascend/cann-8.5.0/share/info/ge-executor/version.info:version_dir=cann
/home/ma-user/Ascend/cann-8.5.0/share/info/bisheng-compiler/version.info:version_dir=cann
/home/ma-user/Ascend/cann-8.5.0/share/info/runtime/version.info:version_dir=cann
[ma-user work]$find /home/ma-user/Ascend/cann-8.5.0 \
>   -type f -name platform_ascendc.h -print
/home/ma-user/Ascend/cann-8.5.0/aarch64-linux/asc/include/utils/tiling/platform/platform_ascendc.h
[ma-user work]$grep -R -n -E '910B4|910B' \
>   /home/ma-user/Ascend/cann-8.5.0/include/tiling/platform 2>/dev/null |
>   head -40
/home/ma-user/Ascend/cann-8.5.0/include/tiling/platform/platform_ascendc.h:60:    ASCEND910 = 0,  // Ascend910A, Ascend910B
/home/ma-user/Ascend/cann-8.5.0/include/tiling/platform/platform_ascendc.h:61:    ASCEND910B,    // Ascend910B1~4, Ascend910B2C, Ascend910_93 Serials
/home/ma-user/Ascend/cann-8.5.0/include/tiling/platform/platform_ascendc.h:98:     * On Ascend910B MIX model, return AICore number
[ma-user work]$printenv | grep -E \
>   '^(ASCEND_HOME_PATH|ASCEND_TOOLKIT_HOME|ASCEND_OPP_PATH|ASCEND_AICPU_PATH|SOC_VERSION)='
ASCEND_TOOLKIT_HOME=/home/ma-user/Ascend/cann-8.5.0
ASCEND_OPP_PATH=/home/ma-user/Ascend/cann-8.5.0/opp
ASCEND_AICPU_PATH=/home/ma-user/Ascend/cann-8.5.0
ASCEND_HOME_PATH=/home/ma-user/Ascend/cann-8.5.0
[ma-user work]$
[ma-user work]$printf '%s\n' "$PATH" | tr ':' '\n' | grep Ascend
/home/ma-user/Ascend/cann-8.5.0/bin
/home/ma-user/Ascend/cann-8.5.0/tools/ccec_compiler/bin
/home/ma-user/Ascend/cann-8.5.0/tools/profiler/bin
/home/ma-user/Ascend/cann-8.5.0/tools/ascend_system_advisor/asys
/home/ma-user/Ascend/cann-8.5.0/tools/show_kernel_debug_data
/home/ma-user/Ascend/cann-8.5.0/tools/msobjdump
/usr/local/Ascend/ascend-toolkit/latest/bin
/usr/local/Ascend/ascend-toolkit/latest/compiler/ccec_compiler/bin
/usr/local/Ascend/ascend-toolkit/latest/bin
/usr/local/Ascend/ascend-toolkit/latest/compiler/ccec_compiler/bin
/usr/local/Ascend/driver/tools
/usr/local/Ascend/toolbox/latest/Ascend-DMI/bin
/usr/local/Ascend/ascend-toolkit/latest/bin
/usr/local/Ascend/ascend-toolkit/latest/compiler/ccec_compiler/bin
[ma-user work]$printf '%s\n' "$LD_LIBRARY_PATH" | tr ':' '\n' | grep Ascend
/home/ma-user/Ascend/cann-8.5.0/lib64
/home/ma-user/Ascend/cann-8.5.0/lib64/plugin/opskernel
/home/ma-user/Ascend/cann-8.5.0/lib64/plugin/nnengine
/home/ma-user/Ascend/cann-8.5.0/opp/built-in/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64
/home/ma-user/Ascend/cann-8.5.0/tools/aml/lib64
/home/ma-user/Ascend/cann-8.5.0/tools/aml/lib64/plugin
/usr/local/Ascend/driver/lib64
/usr/local/Ascend/driver/lib64/common
/usr/local/Ascend/driver/lib64/driver
/usr/local/Ascend/toolbox/latest/Ascend-DMI/lib64
/usr/local/Ascend/driver/lib64
/usr/local/Ascend/driver/lib64/common
/usr/local/Ascend/driver/lib64/driver
/usr/local/Ascend/ascend-toolkit/latest/lib64
/usr/local/Ascend/ascend-toolkit/latest/compiler/lib64/plugin/opskernel
/usr/local/Ascend/ascend-toolkit/latest/compiler/lib64/plugin/nnengine
/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/op_tiling/lib/
[ma-user work]$# 5. OS、CPU、内存和工作盘
[ma-user work]$uname -a
Linux notebook-10847378-6511-4af9-b60a-400f0ecacba7 5.10.0-60.18.0.50.r865_35.hce2.aarch64 #1 SMP Sun Mar 26 18:01:01 UTC 2023 aarch64 aarch64 aarch64 GNU/Linux
[ma-user work]$cat /etc/os-release
NAME="EulerOS"
VERSION="2.0 (SP10)"
ID="euleros"
VERSION_ID="2.0"
PRETTY_NAME="EulerOS 2.0 (SP10)"
ANSI_COLOR="0;31"

[ma-user work]$lscpu
Architecture:                    aarch64
CPU op-mode(s):                  64-bit
Byte Order:                      Little Endian
CPU(s):                          192
On-line CPU(s) list:             0-191
Thread(s) per core:              1
Core(s) per socket:              48
Socket(s):                       4
NUMA node(s):                    8
Vendor ID:                       HiSilicon
Model:                           0
Model name:                      Kunpeng-920
Stepping:                        0x1
BogoMIPS:                        200.00
L1d cache:                       12 MiB
L1i cache:                       12 MiB
L2 cache:                        96 MiB
L3 cache:                        192 MiB
NUMA node0 CPU(s):               0-23
NUMA node1 CPU(s):               24-47
NUMA node2 CPU(s):               48-71
NUMA node3 CPU(s):               72-95
NUMA node4 CPU(s):               96-119
NUMA node5 CPU(s):               120-143
NUMA node6 CPU(s):               144-167
NUMA node7 CPU(s):               168-191
Vulnerability Itlb multihit:     Not affected
Vulnerability L1tf:              Not affected
Vulnerability Mds:               Not affected
Vulnerability Meltdown:          Not affected
Vulnerability Mmio stale data:   Not affected
Vulnerability Retbleed:          Not affected
Vulnerability Spec store bypass: Mitigation; Speculative Store Bypass disabled via prctl
Vulnerability Spectre v1:        Mitigation; __user pointer sanitization
Vulnerability Spectre v2:        Not affected
Vulnerability Srbds:             Not affected
Vulnerability Tsx async abort:   Not affected
Flags:                           fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics fphp asimdhp cpuid asimdrdm jscvt fcma dcpop asimddp asimdfhm ssbs
[ma-user work]$free -h
              total        used        free      shared  buff/cache   available
Mem:          1.5Ti        32Gi       1.1Ti       130Mi       322Gi       1.4Ti
Swap:            0B          0B          0B
```

</details>
