# transpose 物理结构探针：2026-09-09 B4 验证与封包

这是诊断交付，不是新的性能优化。所有代表样例的正确性与正/负信号检查通过；封包时尚未收到 OJ 结果；首轮返回及判读见 [OJ round1](2026-09-09-physical-probes-oj-round1.md)。

## 构建身份

- 构建分支：`codex/transpose-physical-probes-20260909`。
- RUN / 源码构建提交：`ec360f89c1914f861a04d8a228f3ae1755b28a58`。后续仅补文档的提交不改变这个构建身份。
- 物理 Ascend910B4，CANN 8.5.0；从本地 Git bundle / 原黄金 ZIP / 官方桥接源文件直接上传，不依赖外网 GitHub。
- 当前会话缓存盘为空，重新构建官方桥接；桥接源文件 SHA256 与此前保存的官方版本相同。
- 原黄金 ZIP SHA256：`7439500d021f9903deeba609ee5950209102bfad321e7f2daf2970908c26e86f`。
- 本轮 OFF 全部 4 个 dtype 内核对象与原黄金包逐字节相同；全部 Host 源文件也相同。保留原 ZIP 为控制，不用重编译包替代它。
- 每包独立 CMake 目录、独立安装路径。构建只从干净提交进行；最终 ZIP 使用已验证的 RUN，不再次编译。

## 定向信号结果

以下每行取同一 ABBA 序列中两次应用中位数的平均值。每个应用由原桥接运行 30 对 Mul→目标算子，保留全部 30 次 Task，去前十取后二十中位数。所有结果是本地代表输入，不是 OJ Case 的时间。

| 包 | 代表样例 | OFF 均值 μs | 探针均值 μs | 探针 / OFF |
|---|---|---:|---:|---:|
| group-off | groups | 793.900 | 1514.540 | 1.9077 |
| group-off | aligned | 290.760 | 285.635 | 0.9824 |
| slab | slab | 240.910 | 631.675 | 2.6220 |
| slab | rectangle | 30.680 | 30.425 | 0.9917 |

每个条件各一个命中和未命中代表，执行 OFF→ON→ON→OFF，没有铺开大规模 shape 压测。全部输出检查通过：Greater 与 CPU torch.gt 精确比对；Transpose 按原始位模式逐字节比较。

原包另外进行实际 key 的非计时日志审计。每个探针在其命中代表上再次进行非计时审计，核验实际 launch key、dtype、所选 .o 路径及该对象 SHA256 与构建 manifest 一致。正常计时前没有替代 API 的绝对路径预加载；应用结束后查询原桥接缓存 handle，确认 API 来自所选私有安装。安装树在 profile 前后逐文件哈希一致。

slab 还补充 FP32、INT32、INT8 三个代表的位精确检查，与 profile 中的 FP16 合计覆盖四种 dtype。group-off 保留尾行批量写回，只关闭输出分组。

## 交付包

- `transpose/group-off`：[ZIP](/Users/neo/Downloads/greater-transpose-physical-probes-20260909/release/transpose-group-off/transpose.zip)；SHA256 `9b384dea2e3ae68c3d05addf3602715c87fc0e378b5462dd1dc4d9c12e55b06e`；RUN SHA256 `10c3adefe3086353fd4bd6b1a485037b8dfd504efc98e3ab7f4d223700abe28c`。
- `transpose/slab`：[ZIP](/Users/neo/Downloads/greater-transpose-physical-probes-20260909/release/transpose-slab/transpose.zip)；SHA256 `782cbc690a7996fbd358a6791a74866f659d84decfe79896796a4d544139ddcf`；RUN SHA256 `995d292129e26485c37f09e089831fc1d4c89a736b8604981dac837d59ed8410`。

交付入口：[README](/Users/neo/Downloads/greater-transpose-physical-probes-20260909/release/README.md)。
完整信号表：[performance-summary.json](/Users/neo/Downloads/greater-transpose-physical-probes-20260909/release/performance-summary.json)。
源码 / 配置 / RUN / ZIP / 实际 kernel 审计：[release-manifest.json](/Users/neo/Downloads/greater-transpose-physical-probes-20260909/release/release-manifest.json)。
原始证据：[B4 evidence](/Users/neo/Downloads/greater-transpose-physical-probes-20260909/release/greater-transpose-probes-b4-evidence-20260909.tar.gz)。

## OJ 使用边界

先 group-off 看 Case5 是否明显回升，再 slab 分别观察 Case3 / Case5。前者是优化消融，后者是分支命中探针，不能互相替代。

条件命中会增加工作量，分数变慢是预期信号。重复执行会改变缓存状态，不能把倍率或增量反算路径占比、带宽、原始调用数或完整 shape。一个 OJ Case 如果聚合多种输入，明显响应只能证明部分工作满足条件。细小变化不作命中判据；结合原黄金控制、包身份和后续 OJ 原始返回解释。

以上是封包时的 B4 验证记录；后续 OJ 结果见 [OJ round1](2026-09-09-physical-probes-oj-round1.md)。诊断包不作为生产优化。
