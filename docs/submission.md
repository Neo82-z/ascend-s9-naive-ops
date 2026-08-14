# Submission contract

## 一键 clean Greater 打包

正式 Greater 候选优先使用控制脚本完成隔离构建、真机验证、官方 runner、
staging、ZIP 和逐文件复核：

```bash
case_dir="$PWD/third_party/official-s9/算子挑战赛S9赛题/case_910b/Greater"

./scripts/package-greater-submission.sh \
  --case-dir "$case_dir" \
  --commit HEAD
```

脚本从指定 commit 创建临时 clean worktree，不受当前 checkout 中历史 OPP、
日志或未跟踪结果污染。成功后自动删除临时 worktree，并把以下产物写回调用
脚本的仓库：

```text
submissions/greater-<UTC>-<commit>.zip
submissions/greater.zip
submissions/greater-<UTC>-<commit>/
```

目录中保留 `MANIFEST.txt`、源码与 RUN、构建/正确性/官方 runner 证据及最终
SHA-256。最终 ZIP 仍严格保持主办方要求的
`greater_zip/{op_host,op_kernel,custom_*.run}`，不会混入 manifest。脚本失败
时只退出自身并保留隔离 worktree 供排查，不会改变或清理原 checkout。

S9 的最终提交需要把本次实现的源码和同一实现生成的 `.run` 包一起交付。仓库采用下面的可追溯流程：

1. 完成 accuracy 与官方 runner benchmark。
2. 确认 Git 工作区干净并创建 commit。
3. 从该 commit 构建 `custom_*.run`。
4. 用 `scripts/stage-submission.sh` 暂存：
   - `op_host/`
   - `op_kernel/`
   - `custom_*.run`
   - `MANIFEST.txt`
5. 检查 manifest 中的 commit 和 SHA-256。
6. 使用仓库中按主办方示例适配的 ZIP 脚本生成最终归档：

   ```bash
   ./scripts/zip_op.sh greater /path/to/custom_customize_linux_aarch64.run
   ```

   输出为 `submissions/greater.zip`，归档根目录保持主办方示例要求的
   `greater_zip/`，其中只包含 `op_host/`、`op_kernel/` 和
   `custom_*.run`。

`submissions/` 被 Git 忽略。它是可重建的发布产物，不是源码。

不要：

- 把旧 `.run` 与新源码混装。
- 从 dirty worktree 暂存正式提交。
- 修改官方 runner 后仍把结果称为官方口径。
- 手工修改 ZIP 的目录层级或混入 `MANIFEST.txt` 等额外文件。
