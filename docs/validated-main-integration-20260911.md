# 主分支整合与实验分支归档：2026-09-11

本次按用户要求保存未提交工作、将有效实现整合到 main，并清理开发分支。
这是源码与配置整合，没有重跑 B4 或重新打包；历史 OJ 成绩仍对应各自冻结的原 ZIP。

## 主线保留的实现

| 算子 | 来源 | 默认行为与证据 |
| --- | --- | --- |
| Greater | `fb08d2fde9f778956756bb2ce3b4437955b58eec`，文档至 `2cb096b` | OWNER + PACKED fallback，保持 e143 缓存角色；最新用户报告 OJ 557.76 μs |
| Transpose | 已发布 `670de4b` 的 general rectangles、key2 tail/groups；源码取至 `719200c`，文档至 `3c6f4b0` | 默认保留已有 OJ 总分2114.424 μs的功能组合；新增 slab tail store 默认OFF |
| IndexAdd | `51eed5990a11141b48b4655561ebe545b94a9b5f`，文档至 `6b94d91` | BF16 每次更新后舍入的向量化；OJ Case3 1167.8→89.17 μs，保留后止损 |
| Concat | 已整合的 `53a7eed` | 本次 Host/Device 完全不变，不合入额外未验证实验 |
| SquareSumV1 | 已整合的 `1f377d7` | 本次 Host/Device 完全不变，不合入 split-reduction 等未完成路线 |

Greater 与 IndexAdd 采用原分支合并，保留提交历史。Transpose 仅提取其算子目录、
相关配置及验证工具，避免把同一祖先链上的其他算子实验一起启用。
Greater 的 transport-lifecycle、output-slots、scratch-bank 实现未合入主线；
复盘和已完成实验的结果文档已保留，代码由完整 Git 归档恢复。
既有 OWNER 源码包含的历史探针/实验开关仍保持关闭。

Transpose 的 slab tail store 已有两个 B4 代理约6.89%/8.49%的收益，属于可继续试投的候选。
它以 `910b-transpose-slab-candidate` 单独提供，不把 B4 结果写成已获得 OJ 加速。
已发布 key2 groups 的单次 OJ Case2 回退信号仍保留在原报告中。

## 默认构建配置

`scripts/build.sh <operator>` 现在使用 `910b-validated` preset。这个 preset 继承基础
`910b-release`，显式设置已验证开关，而不改变用于历史 A/B 的基础 preset：

- Greater：读取 `packed-owner-round.json` 的 common flags 与 OWNER flags；
  PACKED/OWNER开启，changing bypass开启、FP32输入mask=3、tile4096，探针/减核/phase关闭。
- Transpose：GENERAL_RECTANGLES、KEY2_BATCHED_TAIL_STORE、KEY2_COALESCE_OUTPUT_GROUPS开启；
  KEY4_SLAB_BATCHED_TAIL_STORE与所有探针关闭。
- IndexAdd：BF16_VECTOR_ACCUMULATE开启，route probe关闭。
- Concat / SquareSumV1：沿用已有生产实现，没有增加实验开关。

在设备上可运行：

```bash
./scripts/build.sh greater
./scripts/build.sh transpose
./scripts/build.sh index_add
```

每次仍使用独立算子构建目录。以上只构建RUN，不自动证明该次新构建的二进制与
旧包相同，不自动上传OJ。新RUN须验证加载身份和正确性后再封装。

当前OWNER的完整实验入口是 `operators/greater/tests/packed-owner-round.json`、
`scripts/build-physical-probes.py`、`scripts/validate-greater-packed-owner.py` 和
`scripts/package-greater-packed-owner.py`。旧 `package-greater-submission.sh` 保留用于历史
复现，其默认设置没有完整表达OWNER，不能将旧默认打包当成当前生产候选。

## 冻结包身份

| 算子 / 用途 | 原构建提交 | ZIP SHA256 |
| --- | --- | --- |
| Greater OWNER | `fb08d2f` | `923064fef316ddcd047e0d448609d22d07fe0f8d64de9290ff97f0c3d15fe163` |
| Greater PACKED 控制 | `a37d286` | `e5c61b2cd8bb8b1b8d2f94a211c58ff9a4af4a7cd6f43358b29446ab3704b204` |
| Transpose 已提交组合 | `670de4b` | `7439500d021f9903deeba609ee5950209102bfad321e7f2daf2970908c26e86f` |
| Transpose slab候选 | `719200c` | `992fd7b7d63415750945745d55f563da6e931f425a81ab35db6219f94c66c5ea` |
| IndexAdd 止损 | `51eed59` | `d224959f34dd0d0a8cf3c0d08af8567fe34b3efb004355beba690b3483507523` |

冻结ZIP不入Git，不被本次整合覆盖。构建号、整合提交号和文档提交号分别记录。

## 归档与未提交现场

清理前有两个共享Git仓库，合计176个本地分支；126个有效工作目录，另有一个已失效的临时worktree登记。
5处存在未提交内容，其中原仓库停在旧cherry-pick冲突。处理顺序是：

1. 保存工作文件、二进制diff、原index和冲突三个stage，逐文件核对tar内哈希。
2. 将待定源码/笔记保存为5个明确标记为未验证工作的归档提交。
3. 原仓库退出旧cherry-pick，冲突文件的全部原状留在归档；不把旧冲突结果当生产实现。
4. 将本地分支、远端跟踪分支和detached工作目录HEAD记录为本地 `refs/archive/20260911/*`。
5. 生成包含全部refs的独立bundle，验证完整性及每个原tip的覆盖，再进行分支清理。

已完成：删除175个本地开发分支（原仓库172个、恢复克隆3个）和64个GitHub开发分支。
原仓库与恢复克隆各仅保留main分支，GitHub仅保留main；另清理两个失效的远端跟踪引用。
远端删除采用atomic push，并逐ref校验预期SHA，避免删除期间出现的新改动。
原仓库目录已切回main；其余有效工作目录保留为detached快照，一条过期临时worktree登记已移除。

未提交机器配置、日志和结果文件仅保存到本地，不推送到main。清理分支时保留已有工作目录为
detached快照，使历史文档中的绝对路径仍可使用；这次不删除整个实验目录或回收其磁盘空间。

本地归档目录：`/Users/neo/Downloads/ascend-s9-consolidation-20260911/`。

| 完整bundle | 字节数 | SHA256 |
| --- | ---: | --- |
| `ascend-s9-naive-ops-all-refs.bundle` | 10,220,972 | `d6338c0baae5bd2f8910bf59d0c830d4c04526162c86f5c987e8c6817414b118` |
| `ascend-s9-greater-transport-lifecycle-20260911-all-refs.bundle` | 3,003,867 | `2d4abf5696fd8ffda56427b5febab99ba118da31db1a5534a3a15db888d0b3de` |

原分支/提交映射见 [归档清单](archive/20260911-branch-map.json)。原工作目录、快照、
冲突现场与bundle核验日志保存在上述本地归档中；bundle不依赖后来被删除的分支名称才能恢复。

例如需要恢复某个原分支时，先用 `git bundle list-heads <bundle>` 找到原ref，再用
`git fetch <bundle> <原ref>:refs/heads/codex/recovered-experiment` 恢复一个新分支。
本地 `refs/archive/20260911/*` 也保留tip；不依赖reflog的过期时间。

## 本次验证与证据边界

整合后核对五个算子共34份Host/Device文件与上表指定来源逐文件相同。
五个算子的生产preset各核验37个显式配置值，另核验Transpose slab候选配置。
本地doctor、metadata configure/build通过；Greater OWNER/PACKED 7项、
Transpose CPU测试20项、IndexAdd BF16预算检查1项，合计28项通过。
这些是合并与配置检查，不替代新整合提交的CANN编译或B4设备测试。

相关结果：

- [Greater复盘](../operators/greater/notes/2026-09-11-greater-optimization-retrospective.md)
- [Greater OWNER B4](../operators/greater/notes/2026-09-11-packed-owner-b4.md)
- [Transpose发布与OJ结果](../operators/transpose/notes/2026-09-09-key2-b4-release.md)
- [Transpose slab B4结果](../operators/transpose/notes/2026-09-09-optimization-round-b4-results.md)
- [IndexAdd发布与止损](../operators/index_add/notes/2026-09-09-bf16-vector-b4-release.md)
