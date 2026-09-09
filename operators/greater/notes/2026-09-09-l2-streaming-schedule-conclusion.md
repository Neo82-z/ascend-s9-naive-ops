# Greater：L2 流式调度结论

## 结论

Greater 目前两个最大的 OJ 单步收益具有同一个物理来源：**只读一次的大输入流不应占用 L2，输出仍保持正常缓存**。

| 隐藏项 | 已确认路径 | 唯一关键变化 | OJ 变化 |
| --- | --- | --- | ---: |
| Case2 | INT32 physical key10 multi-batch | changing input `NORMAL -> DISABLE`；reused/output 保持 `NORMAL` | `414.86 -> 347.17 us`（`-16.3%`） |
| Case5 | FP32 physical key0 dense | 两个 input `NORMAL -> DISABLE`；output 保持 `NORMAL` | `198.21 -> 136.853 us`（`-31.0%`） |

两次变化都没有减少请求字节、Vector 工作或 DMA 数量；收益来自 MTE2 活跃窗口缩短和有效带宽提高。它们不是跨 launch 留驻收益，而是避免当前 Greater 的冷输入流进入 L2 分配路径。前置 `Mul` 约有 192 MiB 流量，因此真实 `Mul -> Greater` application replay 是必要的本地裁决条件。

这说明现有实现已经把算术链、UB 资源和常规流水挖得很深；在**当前强制字节量和执行图**下，继续微调 Vector、queue depth 或等字节 panel 很难再产生排名级收益。现行代码已经超过通用官方实现并不矛盾：通用实现需要覆盖宽 shape 空间，而当前策略按最终 schedule 的内存角色进行了激进特化。

## 已关闭的直接 CacheMode 组合

- Case2 output bypass、input/output 同时 bypass：回退。
- Case2 在 batch、GlobalTensor alias 或不同 AIV 间混用 `NORMAL/DISABLE`：B4 正确性失败。
- Case5 单侧 input bypass：明显弱于双侧 input bypass。
- Case5 output bypass：回退约 9%；output 必须保持 `NORMAL`。
- Case5 depth-2 dense pipeline：几乎无 Task 收益，并拉长 MTE2/MTE3 窗口。

因此下一轮不能继续枚举 CacheMode。缓存策略必须保持：

```text
reused input       -> NORMAL
one-pass input     -> DISABLE
streaming output   -> NORMAL
```

## 唯一主线：请求顺序而不是更多缓存

下一层实验应保持 e143 的字节量、CacheMode、blockDim、tiling key 和计算链，只重排独立工作块映射：

```text
logicalBlock = Permute(physicalBlockIdx)
```

依次测试 reverse、odd-stride 和 4/8-core XOR/Morton-like 分组。目标不是让一次性输入留驻 L2，而是改变各 AIV 同时到达 L2 slice、片上互联和下层内存队列的地址顺序，减少同步冲突。该实验分别作用于 INT32 key10 和 FP32 key0；只有同一种映射在两条路径上都缩短 MTE2/Task，才能升级为共享的 memory-schedule 规则。

Case2 若通过新的 loop order 获得真实多次消费，changing operand 的角色才允许重新变为 `NORMAL`；Case5 没有语义复用，后续空间主要来自请求分布和事务几何，而不是 L2 留驻。

## 实验与打包纪律

1. `e143` 原 ZIP 是唯一黄金控制，不再重新编译一个“逻辑等价”的 A 包。
2. 从 e143 源码和 ZIP 文件结构直接构造候选，不增加无关 Host 路由、头文件或实验资产。
3. Case2 候选只允许 INT32 Device object 改变；Case5 候选只允许 FP32 Device object 改变。其他对象、opapi、opproto、安装结构均须与 e143 对账。
4. 本地必须使用 `Mul -> Greater` application replay、固定地址和顺序平衡 A/B；记录 Task、MTE2 active、有效带宽及 L2/内存计数。
5. OJ 仅提交通过本地裁决的单变量候选。新包若同时把 Case2 拉回 `415--432 us`、Case5 拉回 `198--206 us`，先按“缓存策略未实际生效或包未加载”调查，不作为算法回退证据。

## 边界

- 不能把该结论推广成“所有大流都应 bypass L2”；SquareSumV1 已给出反例。
- 不能宣称已达到 Ascend 910B 的绝对硬件上限；达到的是当前执行图的可见上限。
- 不能从 e143 与新包的差异单独证明评测机负载、L2 状态或安装缓存中的任何一个是唯一原因。
- 可以确认：若要从约 `606--609 us` 继续取得结构性突破，首要方向是 **L2/内存请求调度**，而不是再次重写已经充分优化的计算链。
