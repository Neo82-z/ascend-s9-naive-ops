# greater 物理结构探针：2026-09-09 B4 验证与封包

这是诊断交付，不是新的性能优化。所有代表样例的正确性与正/负信号检查通过；封包时尚未收到 OJ 结果；首轮返回及判读见 [OJ round1](2026-09-09-physical-probes-oj-round1.md)。

## 构建身份

- 构建分支：`codex/greater-physical-probes-20260909`。
- RUN / 源码构建提交：`aa5ba84b7227d65db63aa32e1cd6c0688a408080`。后续仅补文档的提交不改变这个构建身份。
- 物理 Ascend910B4，CANN 8.5.0；从本地 Git bundle / 原黄金 ZIP / 官方桥接源文件直接上传，不依赖外网 GitHub。
- 当前会话缓存盘为空，重新构建官方桥接；桥接源文件 SHA256 与此前保存的官方版本相同。
- 原黄金 ZIP SHA256：`18b81ce64c1c818f202e6ad1813aa49f8c8fb40dc0a1f6a46955c781beb95a7d`。
- 本轮 OFF 全部 5 个 dtype 内核对象与原黄金包逐字节相同；全部 Host 源文件也相同。保留原 ZIP 为控制，不用重编译包替代它。
- 每包独立 CMake 目录、独立安装路径。构建只从干净提交进行；最终 ZIP 使用已验证的 RUN，不再次编译。

## 定向信号结果

以下每行取同一 ABBA 序列中两次应用中位数的平均值。每个应用由原桥接运行 30 对 Mul→目标算子，保留全部 30 次 Task，去前十取后二十中位数。所有结果是本地代表输入，不是 OJ Case 的时间。

| 包 | 代表样例 | OFF 均值 μs | 探针均值 μs | 探针 / OFF |
|---|---|---:|---:|---:|
| k5 | k3 | 275.870 | 276.445 | 1.0021 |
| k5 | k5 | 516.570 | 1288.165 | 2.4937 |
| n16 | n16-low | 214.605 | 213.780 | 0.9962 |
| n16 | n16-high | 216.200 | 564.340 | 2.6103 |
| b6 | k3 | 274.845 | 277.485 | 1.0096 |
| b6 | k5 | 515.175 | 1473.620 | 2.8604 |
| n8 | n8-low | 110.815 | 109.335 | 0.9866 |
| n8 | n8-high | 110.255 | 284.835 | 2.5834 |
| n32 | n32-low | 416.010 | 415.850 | 0.9996 |
| n32 | n32-high | 416.590 | 1114.475 | 2.6752 |

每个条件各一个命中和未命中代表，执行 OFF→ON→ON→OFF，没有铺开大规模 shape 压测。全部输出检查通过：Greater 与 CPU torch.gt 精确比对；Transpose 按原始位模式逐字节比较。

原包另外进行实际 key 的非计时日志审计。每个探针在其命中代表上再次进行非计时审计，核验实际 launch key、dtype、所选 .o 路径及该对象 SHA256 与构建 manifest 一致。正常计时前没有替代 API 的绝对路径预加载；应用结束后查询原桥接缓存 handle，确认 API 来自所选私有安装。安装树在 profile 前后逐文件哈希一致。

k5、b6 只改变 INT32 对象；n8、n16、n32 只改变 FP32 对象。其余 dtype 对象逐字节相同。k5 判断每个 segment 的完整 period 名义批数，不表示核边界截断后的实际 batch 次数；b6 判断 Host 选定的 batchRows。规模阈值均为元素数。

## 交付包

- `greater/k5`：[ZIP](/Users/neo/Downloads/greater-transpose-physical-probes-20260909/release/greater-k5/greater.zip)；SHA256 `9af597e18cc28a6428019e3441cead7f4d8dbbd11d2ace6adfb01a0230567adf`；RUN SHA256 `0ce383a10578c4c866f793fc4d3755c4e2bcefdfe18f829e6cd1a0e1cb33fa11`。
- `greater/n16`：[ZIP](/Users/neo/Downloads/greater-transpose-physical-probes-20260909/release/greater-n16/greater.zip)；SHA256 `dd99a8286faa6c55f35ae6ce02f34d0b988223eebe29a299a8fe56485f01e907`；RUN SHA256 `2226e9f919bb8cc51a009540a4d5e78fbb6fe911ede715a70f430fd4a2d50fe3`。
- `greater/b6`：[ZIP](/Users/neo/Downloads/greater-transpose-physical-probes-20260909/release/greater-b6/greater.zip)；SHA256 `78612215949597b29b75020eaadd9bca0957030495f8a634cbd823811af81609`；RUN SHA256 `1ce1550cd027282d007280fa2c6eda7d8e8661efb5479a0bc6b23e5b6c4c2780`。
- `greater/n8`：[ZIP](/Users/neo/Downloads/greater-transpose-physical-probes-20260909/release/greater-n8/greater.zip)；SHA256 `f228a8c888ea19767fe1fc4942d5e2e12904cc92a718ab6be325e39930dc31b8`；RUN SHA256 `167e850a13946c1b7d1800a0a47cc0e269c75f3aac68c905d2166062bc1230ee`。
- `greater/n32`：[ZIP](/Users/neo/Downloads/greater-transpose-physical-probes-20260909/release/greater-n32/greater.zip)；SHA256 `59c3506445896662c5a32a4144651e895431f67c41741e165a574ecab9b7dc0e`；RUN SHA256 `c4cabf1024272c4aab6567fbe7a40d58eb1998351fa7e8e098c2d3d8547a3d5c`。

交付入口：[README](/Users/neo/Downloads/greater-transpose-physical-probes-20260909/release/README.md)。
完整信号表：[performance-summary.json](/Users/neo/Downloads/greater-transpose-physical-probes-20260909/release/performance-summary.json)。
源码 / 配置 / RUN / ZIP / 实际 kernel 审计：[release-manifest.json](/Users/neo/Downloads/greater-transpose-physical-probes-20260909/release/release-manifest.json)。
原始证据：[B4 evidence](/Users/neo/Downloads/greater-transpose-physical-probes-20260909/release/greater-transpose-probes-b4-evidence-20260909.tar.gz)。

## OJ 使用边界

先 k5、n16。之后按结果选 b6 或一个规模备用包；n16 未命中再选 n8，命中再选 n32。不要把备用集合当成必须全部提交的列表。

条件命中会增加工作量，分数变慢是预期信号。重复执行会改变缓存状态，不能把倍率或增量反算路径占比、带宽、原始调用数或完整 shape。一个 OJ Case 如果聚合多种输入，明显响应只能证明部分工作满足条件。细小变化不作命中判据；结合原黄金控制、包身份和后续 OJ 原始返回解释。

以上是封包时的 B4 验证记录；后续 OJ 结果见 [OJ round1](2026-09-09-physical-probes-oj-round1.md)。诊断包不作为生产优化。
