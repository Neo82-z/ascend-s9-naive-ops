# Greater：新物理约束下的本地优化候选

状态：本地Host检查通过；没有执行B4编译、设备验证和计时。没有新的OJ可提交RUN/ZIP。

## 本轮决定

只实现一个 FP32 key0 并发度候选，Case2执行图保持黄金。此前扩大tile、普通双缓冲及DataCopy改写已有不足以保留的实测记录，本轮不重复这些路线。

候选检验的问题：黄金输入 allocation bypass 下，减小同时发出请求的输入流数量，是否能减少B4共享访存资源上的拥塞？这是待证假设。更多核也可能有利于隐藏延迟，因此减半可能明显回退；没有把核数和带宽效率当作单调关系。

## 唯一生产变量

`ASCEND_S9_GREATER_FP32_DENSE_HALF_CORES` 默认OFF，仅传给greater_optiling。

- 只有dtype=float32、SAME_SHAPE、非key1、N>=1,048,576进入候选分核。
- 使用 `max(availableAiv/2,1)` 的临时TargetInfo，继续由原ConfigureMultiCoreTiling生成aligned blockElements和真实blockDim。
- 门槛对应现有黄金双输入bypass启用区间，未使用隐藏Case5的8–16Mi推测区间硬编码路由。
- B4报告40 AIV时，大流由40变20。数值来自平台参数，不假设GetBlockIdx与物理核/L2 slice有可控绑定。
- FP32 tile=4096、单buffer、两个输入DISABLE、输出NORMAL、比较语义及每核UB（52.5KiB）保持不变。
- 并发度与blockElements、每核tile数、各核尾部形状会一起变化。若Task变化，只能先归因于整套Host分核，不能仅归因为L2 slice冲突减少。
- Greater kernel CPP和kernel CMake与aa5ba84完全相同。所有INT32 tiling/路由均未主动修改；B4仍须检查实际对象和性能控制，不能从源码推定评测环境稳定。

## 探针约束与代理修正

Case2 K5阳性、b6阴性，在主INT32 key10任务归因成立的条件下支持：batchRows>=7 且 periodRows>4*batchRows。名义完整period批数>=5，不等于每核实际执行批数，也未证明exact P30。

实际Host编译结果（40AIV、192KiB平台参数）：

| 代理 | SELF | OTHER | key | tile | batch | period | 名义批数 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| case2-b7 | [800,1,1792] | [800,30,1792] |10|1792|7|30|5|
| case2-b12 | [800,1,1024] | [800,49,1024] |10|1024|12|49|5|

两个代理都符合已知条件，分别覆盖较宽行和较长period；不是恢复出的隐藏shape，也未通过性能指纹证明等价。旧R1920/P30/B6与b6阴性冲突，停止拿它当隐藏等价代理。旧R1024/P30/B12只有三批。

Case5：n8=266.576μs、随后原包139.32μs，原包Case2也回正347.85μs。结合n16阴性，8,388,608<=N<16,777,216作为开发工作区间；n8连带Case2回退的混杂并未被原包回正完全解释。新的性能代理N=10,485,792（10Mi+32），包含正常核尾部，未额外添加OJ身份探针。

## 本地检查

- 实际Host代码在OFF/ON下用C++17 + ASan/UBSan各编译执行一次。
- 170个计划，包括1/3/40/48平台AIV、1Mi阈值两侧、对齐/非对齐尾部、五dtype、key1/标量/broadcast负控及两个新Case2代理。
- 只有15个预期的大流FP32计划改变分核；其余计划包括序列化tiling全部字段相同。目标计划仅blockDim/blockElements改变，覆盖连续无漏写、bool输出起点32B对齐。
- 新CMake配方ON/OFF通过；拒绝混入诊断重复、修改FP32 tile或缓存角色。优化配方dry-run只列OFF和half-cores，不输出RUN/ZIP。
- 既有physical probe谓词/真实Host模型、配方检查及doctor/metadata已运行。设备结果尚未产生。

## B4 验证与OJ条件

配方：`operators/greater/tests/optimization-round.json`。

1. 独立新build目录，仅构建off和half-cores。原黄金ZIP SHA256：`18b81ce64c1c818f202e6ad1813aa49f8c8fb40dc0a1f6a46955c781beb95a7d`，原ZIP唯一黄金控制，绝不重新编译替代。
2. 构建器强制OFF的所有dtype设备对象与原黄金相同；候选所有设备对象与OFF相同。任一不等就停止审查编译/包身份。Host库允许改变。
3. 正确性只需配方4个case：dense、below-bypass、case2-b7、case2-b12。原始官方30次Mul→Greater桥接、完整INT32边界和FP32特殊值验证沿用已有工具。
4. 性能只测dense和case2-b7：原包、OFF、ON、ON、OFF、原包。测量器检查dense的真实Block Dim为OFF40/ON20。使用单设备串行测量、独立进程、私有OPP和加载后API地址审计。
5. 只有dense相对原包和OFF均稳定改善至少8%，Case2控制无超出噪声的回退，才考虑OJ。如果没有明确收益，停止这个候选，保留黄金，不继续穷举核数。
6. OJ最终仍需看全部5 Case，确认Case5收益且Case2没有连带回退。若再出现Case2约415–432μs的旧档位，首先核验实际加载和测试状态，不能因数字相似就断言bypass失效。

本轮不把新代理和降低并发度包装成30% Case2结构性突破。当前可审阅的改动就是Host分核假设，价值由真实B4对照决定。
