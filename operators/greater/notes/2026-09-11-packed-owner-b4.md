# Packed owner B4 结论：正确性通过，Task 小幅改善

本轮已完成 CANN 8.5 构建、B4 正确性、完整双顺序计时、打包、回传和本地独立核验。构建源码提交为 `fb08d2fde9f778956756bb2ce3b4437955b58eec`，分支 `codex/greater-key10-packed-owner-20260911`。本记录为后续文档，不能把文档提交号当作 RUN 构建号。

## 结果与裁决

这是一个可以试投的 **小收益候选**，尚无新 OJ 分数。没有证据支持它单独将 561.19 us 推至 500 us。

每格均为两次独立 application 的后 20 次 Greater 中位数，再取均值。每次 application 使用原样官方 30 对 Mul→Greater，Greater 前 10 次丢弃。

| 物理代理 | 上轮 packed 原包 | 同提交 OFF | 三项联动 OWNER | 相对原包 |
| --- | ---: | ---: | ---: | ---: |
| R998 / group4 | 292.08075 us | 293.00575 us | 289.076 us | -3.00475 us / -1.029% |
| R999 / group8 | 304.736 us | 304.516 us | 296.361 us | -8.375 us / -2.748% |

两个代理均使用 SELF `[432,1,R]`、OTHER `[432,96,R]`；实际 key10、40 AIV。它们是已有行为代理，不是恢复出的隐藏 Case2 shape。

执行顺序固定为 `reference → off → owner → owner → off → reference`：

| 代理 | reference 两次 | OFF 两次 | OWNER 两次 |
| --- | --- | --- | --- |
| R998 | 289.4655 / 294.696 | 293.976 / 292.0355 | 286.836 / 291.316 |
| R999 | 306.116 / 303.356 | 304.046 / 304.986 | 297.046 / 295.676 |

R998 原包首尾跨度约 1.79%，OWNER 两次跨度约 1.55%，而平均收益仅 1.03%，所以证据仍弱。R999 原包跨度约 0.91%，OWNER 约 0.46%，两个候选过程均比两个原包过程快，2.75% 的信号更明确。这里只执行约定的一轮，不把两个进程当成足以给出统计置信区间的大样本。

## 计算工作确实减少，但没有等量转化为 Task

下面也是每个 application 后20次的计数器中位数，再对两个 application 取均值，单位 us。各流水会重叠，不能相加推算 Task。

| 代理 / 版本 | Vector | Scalar | MTE2 | MTE3 |
| --- | ---: | ---: | ---: | ---: |
| R998 原包 | 107.056 | 72.866 | 227.823 | 87.879 |
| R998 OWNER | 85.417 | 42.916 | 221.438 | 85.796 |
| R999 原包 | 126.907 | 83.274 | 221.444 | 37.198 |
| R999 OWNER | 101.143 | 52.790 | 224.084 | 33.986 |

Vector 分别减少约 21.64、25.76 us；Scalar 分别减少约 29.95、30.48 us。Task 却只减少约 3.00、8.38 us。

这支持一个判断：本轮简化模板和计算块调度确实有效，但被缩短的工作较多与搬运重叠；当前总时间仍很受搬运及缓冲释放时序限制。这是基于计数器的解释，不是对某个具体 L2 slice 冲突的证明。

源代码几何也与这一现象相符：本轮没有减少必需的 changing GM 读和输出写字节；完整 P96 的传输批数仍分别是6、7。R999 的 panelRows 甚至由15变为14，计算块变大没有带来传输批数下降。输入槽兼任输出还引入了必须等 MTE3 完成才能重填的真实依赖。

后续若继续，不应仅凭 Vector/Scalar 再降多少就推算总分；需要方案能减少实际传输、改变批次/槽位利用，或用明确证据改善当前搬运瓶颈。这轮不新增诊断 ZIP，不继续扩展压力测试矩阵。

## 正确性与身份

- OFF、OWNER 各10项设备准确性控制，合计20/20通过；12个profile application也逐个通过精确比较。
- 覆盖group1/2/4/8、尾批、全大于、全相等、row==tile回退、key11回退和FP32控制。
- 真实key、40 AIV、加载的kernel object、API库路径及原样官方bridge身份审计通过。
- OFF的float16、int32、float32、bfloat16、int8五个object全部与上轮packed原包逐字节相同。
- OWNER只有int32 object改变，其他四种dtype与上轮原包及原e143相同；OFF/OWNER的Host/API/proto库相同。
- 新对象已通过目标CANN编译和B4执行；未另行取得独立compiler峰值UB报告。显式184KiB台账见本地设计文档。
- 原始e143和上轮packed均安装原RUN，未重新编译替代。未使用跨launch状态或结果缓存。

## 产物与归档

本地目录：`/Users/neo/Downloads/greater-packed-owner-b4-20260911`。

- OJ候选：`release/greater.zip`，覆盖group1/2/4/8的同一个联动实现。
- RUN：`release/custom_opp_euleros_aarch64.run`。
- 构建及发布身份：`release/manifest.json`。
- 完整证据：`greater-packed-owner-b4-evidence.tar.gz`，另有解压后的`evidence/`。
- 原始测量：`evidence/measurements/result.json`、各application原始CSV和日志。
- 流水汇总：`evidence/pipeline-summary.json`。
- 本地独立核验：`verification.json`、`verify-local.py`。1,179个证据文件和ZIP内13个文件核验通过；原始CSV重新排序并确认30对Mul/Greater及后20次统计一致。

ZIP SHA256：`923064fef316ddcd047e0d448609d22d07fe0f8d64de9290ff97f0c3d15fe163`

RUN SHA256：`f3e9af0179b53b7dc0cccc967ce0cf24b6247644e769616a1bd091feb9c20f92`

证据包 SHA256：`c346afa019d0b3d425a43c745f3815d6b97c958a75dfc201d241bc26ab6b1124`

远端工作目录：`/cache/greater-packed-owner-20260911`。本次实例物理NPU4/chip0，Ascend910B4，driver25.5.1；CANN固定`/home/ma-user/Ascend/cann-8.5.0`并剔除了默认latest混用路径。结束时设备健康、无NPU进程；只用了约499MB的/cache，无需清理其他实验数据。

B4会话退出码0。未替用户提交OJ，未关闭服务器；所有必要结果已回传，可以关机。
