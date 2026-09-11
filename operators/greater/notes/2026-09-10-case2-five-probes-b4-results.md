# Greater Case2五项探针：B4验证与交付

后续OJ返回见[五项探针OJ记录](2026-09-10-case2-five-probes-oj.md)：roweq的Case2为346.12μs、T768为344.17μs、P64为346.19μs、N64M为349.29μs，均优先判阴性；T768总分601.68μs的新低保留为观测，尚未证明稳定加速。仅rowpad待返回。

## 结论

本轮按固定源码/RUN提交`74b2b2b2be22afeb7cdd0f545adc34157aba96da`完成OFF及五个独立探针的B4构建、验证、打包与本地下载复核。25/25精度组合、40个profiling应用、10/10正负信号全部通过，最大首尾OFF漂移0.9372%。

五份包均为诊断包；命中时同launch执行三遍原executor。B4结果证明预定谓词可辨识，不能证明隐藏Case2命中，更不是优化收益。

## 环境与身份

- 物理Ascend910B4：NPU4/chip0；driver25.5.1。实际性能记录全部BlockDim40。
- 使用/home/ma-user/Ascend/cann-8.5.0环境，严格移除旧/usr/local/Ascend/ascend-toolkit/latest路径。
- 原e143黄金ZIP SHA256：`18b81ce64c1c818f202e6ad1813aa49f8c8fb40dc0a1f6a46955c781beb95a7d`。
- 同提交OFF五种dtype设备对象全部等于原黄金RUN；五个ON均只有INT32对象改变，Host/API/proto库与OFF相同。没有把重编译OFF整包当作原e143 ZIP。
- 源码从本地Git bundle上传，未使用服务器GitHub；原wrapper六份源文件哈希保持不变，在B4重编译extension。
- 构建/验证全过程源码提交固定且干净。本文为事后记录，不改变交付ZIP内的源码/RUN提交。

## 实测信号

三个性能代理与门禁见[本地五包配方说明](2026-09-10-case2-five-probes-local.md)。每个问题一个正样例、一个负样例，各OFF→ON→ON→OFF。每个profiling应用为原始30组Mul→Greater，丢前10次Greater、取后20次Task中位数，核验数量与任务顺序。

| ZIP | 独立问题（非空INT32物理key10） | 正样例ON/OFF | 负样例ON/OFF |
|---|---|---:|---:|
| [roweq](/Users/neo/Downloads/greater-key10-five-probes-b4-20260910/release/roweq/greater.zip) | 有效行宽等于UB行间距 | 2.5158× | 1.0000× |
| [t768](/Users/neo/Downloads/greater-key10-five-probes-b4-20260910/release/t768/greater.zip) | tileElements ≤ 768 | 2.5442× | 1.0061× |
| [p64](/Users/neo/Downloads/greater-key10-five-probes-b4-20260910/release/p64/greater.zip) | periodRows ≤ 64 | 2.5213× | 0.9990× |
| [n64m](/Users/neo/Downloads/greater-key10-five-probes-b4-20260910/release/n64m/greater.zip) | 输出元素数 ≥ 67,108,864 | 2.5282× | 0.9964× |
| [rowpad](/Users/neo/Downloads/greater-key10-five-probes-b4-20260910/release/rowpad/greater.zip) | 有效行宽小于UB行间距 | 2.3659× | 0.9954× |

门槛为阳性≥1.5、阴性≤1.15、OFF漂移≤10%；本轮全部通过，没有调整门槛或追加性能shape。

DEBUG运行逐组合核对30次Greater的key与所选设备对象；原wrapper最终返回值与CPU逐元素精确比较。这里没有声称每次launch的中间输出都单独验证。所有候选的FP32/key11隔离控制通过。

## 布局观察及限制

R1000/T1024代理的OFF均值两组分别334.006、333.3715μs；R1024/T1024代理各组约281～283μs。虽然T/B/P/N相同，两个代理仍不应被当作已证明的性能等价类。

该对照还有外层尺寸640/625、每核行数1024/1000、核边界截断和输入值映射差异，且并非两种shape的交错ABBA。因此不能把全部差值归因于padding，也不能从这次本地耗时恢复隐藏Case2。roweq/rowpad是launch级计划谓词；不能区分一个launch内部的full/tail工作比例。T/P/N独立阳性的联合解释仍要求覆盖同一显著工作负载。

## 交付与下载核验

[本地交付入口](/Users/neo/Downloads/greater-key10-five-probes-b4-20260910/README.md)。五个ZIP各9个文件，源文件/RUN/ZIP清单与实际验证对象一致：

| 包名 | ZIP SHA256 |
|---|---|
| roweq | a9307a3e37811c6bcf0ae0726295fb7d383d77a376802302113ece55add4615b |
| t768 | bb647880f2c389f6e63e14c9c960c2ab56f9865b532c68e773b43abdf057656b |
| p64 | 11b751d295368cc6c15aee618f58126f79e2f813374c6f2f53f3b2104a4c2c10 |
| n64m | 995424953f009e379f9557802fc8279170f3dadb1bf46c51b919690d48d1c073 |
| rowpad | 20d9c2258c53fe2a4b09818989f246a301d58d9be5f68e538b692a79ce0513b3 |

证据包`greater-case2-five-probes-b4-evidence.tar.gz`为53,500,087字节，SHA256 `a00b9962fb3d98a0c81af44f20016ce10e8ba8ff30b3b3648f2bab21b9bb4dbb`。本地解包后逐项核验3708个文件与清单一致；独立重新计算40个应用中位数及10项信号，检查25项精度/实际key记录，核验原黄金对象、候选非INT32隔离、Host库一致性和所有ZIP文件集合。

证据路径：[greater-key10-five-probes-b4-20260910](/Users/neo/Downloads/greater-key10-five-probes-b4-20260910/README.md)，[核验结果](/Users/neo/Downloads/greater-key10-five-probes-b4-20260910/verification.json)，[原始结果](/Users/neo/Downloads/greater-key10-five-probes-b4-20260910/evidence/measurements/result.json)。

远端工作目录`/cache/greater-case2-five-probes-20260910`，exit-code=0，completion.json已归档。结束时NPU健康且无运行中进程。没有自动提交OJ或关闭服务器。

## OJ返回与后续研究

五项OJ结果已全部返回，rowpad阳性，与roweq阴性互补支持R<T。该更新不改变本页B4原始数据。见[OJ记录](/Users/neo/code/ascend-s9-greater-key10-row-layout-probes-20260910/operators/greater/notes/2026-09-10-case2-five-probes-oj.md)、[架构与API复核](/Users/neo/code/ascend-s9-greater-key10-row-layout-probes-20260910/operators/greater/notes/2026-09-10-case2-architecture-api-review.md)。
