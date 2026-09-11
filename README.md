# ascend-s9-naive-ops

一个面向昇腾算子挑战赛 S9 的小型优化实验仓库：先写能解释、能验证的 naive operator，再基于同一套 benchmark 做单变量优化。

当前目标：

- CANN Community Edition 8.5.0
- Ascend 910B / `ascend910b`
- 已实现的算子：`Greater`、`Transpose`、`IndexAdd`、`Concat`、`SquareSumV1`
- 提交形态：匹配同一 Git commit 的 `op_host`、`op_kernel` 与 `custom_*.run`

当前主分支采用 Greater OWNER、Transpose general rectangles / key2 groups、
IndexAdd BF16 逐更新向量化；Concat 和 SquareSumV1 保留此前已合入的版本。
详见 [主分支整合与分支归档](docs/validated-main-integration-20260911.md) 和
[Greater 完整复盘](operators/greater/notes/2026-09-11-greater-optimization-retrospective.md)。

## 目录

```text
operators/greater/        Greater 的 host、kernel、测试与结果
operators/transpose/      Transpose 的矩形、分组与尾部搬运
operators/index_add/      IndexAdd 的物理快路径与 BF16 更新
operators/concat/         Concat 的连续输入分组与搬运
operators/square_sum_v1/  SquareSumV1 的 Host tiling、三类 reduction 路径与模型测试
cmake/                    稳定的工程级 CMake 辅助逻辑
scripts/                  环境检查、构建、benchmark、提交暂存
docs/                     benchmark 与提交流程
third_party/official-s9/  官方 starter 的下载说明；不提交下载物
.agents/skills/           仓库级 Codex 工作流
```

各算子均保留通用回退。实验开关与诊断探针默认关闭，已验证的发布组合由独立 preset 明确开启。

## 本机检查

macOS 不需要安装 CANN 也能检查仓库和 CMake 元数据：

```bash
./scripts/doctor.sh
cmake --preset metadata
cmake --build build/metadata --target metadata
```

## 910B 构建

在 Linux 910B 开发机上加载 CANN 8.5.0 环境，并明确设置安装根目录：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export ASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/ascend-toolkit/latest

./scripts/doctor.sh --device
./scripts/build.sh greater
```

构建入口使用 CANN 8.5.0 官方工程化 CMake API。`CMakePresets.json` 只保存可共享配置；个人路径放环境变量或不提交的 `CMakeUserPresets.json`。

`scripts/build.sh` 使用 `910b-validated` preset，避免代码已合入但遗漏生产开关。
历史 `910b-release` preset 仍供显式实验配方使用。Transpose 的额外 slab 尾写回
保留为 `910b-transpose-slab-candidate`，已有 B4 收益、尚无 OJ 收益结论。
当前源码整合没有重建 RUN；已有成绩仍以冻结原 ZIP 为准。旧
`package-greater-submission.sh` 不表达 OWNER 完整配方，不作为当前 OWNER 打包入口；
OWNER 复现实验及封装使用 `packed-owner-round.json` 与对应构建、验证、打包脚本，见整合文档。

需要固定个人路径时，可以复制 `CMakeUserPresets.json.example` 为 `CMakeUserPresets.json` 后修改。

### 只编译 kernel 草稿

在 host/tiling 尚未完成时，可以先让 CANN 8.5.0 的融合编译器实例化并检查当前
`Greater<float>`：

```bash
source /usr/local/Ascend/cann-8.5.0/set_env.sh
./scripts/build-kernel-probe.sh
```

这个 probe 不运行算子，也不生成提交包；它只用于尽早发现 C++ 语法和 Ascend C
API 签名错误。当前开发机环境与目标名映射记录在
[docs/environment-910b2c.md](docs/environment-910b2c.md)。

## Benchmark

下载官方 S9 starter 后，使用它的 case runner：

```bash
./scripts/benchmark.sh \
  --op greater \
  --case-dir /path/to/算子挑战赛S9赛题/case_910b/Greater \
  --case 1
```

脚本保留原始日志及运行环境摘要。计时含义和可比条件见 [docs/benchmark-protocol.md](docs/benchmark-protocol.md)。

## 提交暂存

完成构建和验证后：

```bash
./scripts/stage-submission.sh \
  --op greater \
  --run /path/to/custom_customize_linux_aarch64.run
```

脚本只生成带 commit 与哈希的暂存目录。确认内容后，使用按主办方示例适配的脚本生成最终 ZIP：

```bash
./scripts/zip_op.sh greater /path/to/custom_customize_linux_aarch64.run
```

详细目录约定见 [docs/submission.md](docs/submission.md)。ModelArts 910B4
环境指纹见 [env.md](env.md)。
