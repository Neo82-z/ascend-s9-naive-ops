# ascend-s9-naive-ops

一个面向昇腾算子挑战赛 S9 的小型优化实验仓库：先写能解释、能验证的 naive operator，再基于同一套 benchmark 做单变量优化。

当前目标：

- CANN Community Edition 8.5.0
- Ascend 910B / `ascend910b`
- 已进入实现的算子：`Greater`、`SquareSumV1`
- 提交形态：匹配同一 Git commit 的 `op_host`、`op_kernel` 与 `custom_*.run`

## 目录

```text
operators/greater/        Greater 的 host、kernel、测试与结果
operators/square_sum_v1/  SquareSumV1 的 Host tiling、三类 reduction 路径与模型测试
cmake/                    稳定的工程级 CMake 辅助逻辑
scripts/                  环境检查、构建、benchmark、提交暂存
docs/                     benchmark 与提交流程
third_party/official-s9/  官方 starter 的下载说明；不提交下载物
.agents/skills/           仓库级 Codex 工作流
```

`Greater` 的工程槽位已经建立。第一版 kernel 由仓库作者亲手完成，agent 默认负责讲解、review、测试与后续优化。在源码存在之前，device preset 会明确失败；不会把未经 910B 验证的占位实现伪装成可用算子。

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
