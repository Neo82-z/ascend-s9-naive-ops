# Submission contract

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
