# Greater 物理计划探针：本地准备

## 范围与控制

这是诊断代码，不是新的性能候选。以 `07579cb` 的已验证 request-order OFF 源码为基础；
固定 e143 的缓存角色、10752 INT32 tile cap、4096 FP32 tile、原 Host 分核与 UB。
原黄金 ZIP SHA256：`18b81ce64c1c818f202e6ad1813aa49f8c8fb40dc0a1f6a46955c781beb95a7d`。
始终安装原 ZIP 作为控制。新 `off` 是同提交控制，必须在 B4 比对对象，不能自动
把它叫作原黄金包。OFF 不含运行时探针门禁；是否二进制相同留给 B4 编译后裁决。

## 一次构建的配置

| 配置 | 编译期模式 | 唯一问题 | 预期改变对象 |
|---|---:|---|---|
| off | 0 | 同提交控制 | 与黄金对账 |
| k5 | 1 | INT32 key10：`ceil(periodRows/batchRows) >= 5`？ | INT32 |
| n16 | 3 | FP32 key0：`totalElements >= 16777216`？ | FP32 |
| b6 | 2 | INT32 key10：`0 < batchRows <= 6`？ | INT32 |
| n8 | 3 | n16 不命中后备用：`N >= 8388608`？ | FP32 |
| n32 | 3 | n16 命中后备用：`N >= 33554432`？ | FP32 |

具体开关、问题和控制案例都在 `tests/physical-probes.json`，构建器不接受环境里
隐含的实验开关。每个 RUN 只开启一个问题。条件成立时，在已执行一次后再次调用
同一个 `op.Run()` 两次；无新增 UB/workspace、无输出修改、无 input-value 门禁、
无跨 launch 状态。非目标 dtype/key 编译期排除。

`k5` 测的是**完整 period、每个 segment 的名义批数**。核边界截断、多个 segment、
尾批会使实际执行生命周期数不同。它不证明每核严格执行五批，也不证明 UB 是唯一
限制。`b6` 直接读取 Host 选定 batchRows，不能用 interior/H1 时间比例代替。

## 修正原先的行距探针

原建议 `otherRowStep > runElements` 不进入预构建集合。当前 Host 从连续 ND tensor
生成 stride；对 INNER_RUN 中连续的 changing suffix，其紧邻的非广播 period 轴
步长已经等于 suffix 元素数。条件在该契约下缺少区分能力。

这不等于所有 DMA 块都零间隙：segment 有效长度、tile padding、UB 行距仍可能
制造不同搬运几何。今后若输入契约支持物理非连续 tensor，需重新审查该结论。
新增测试直接执行实际 `BuildBroadcastMetadata`/`BuildInnerRunMetadata`，覆盖
1296 种广播组合验证此不变量；源码推导为一般结论，有限测试仅作回归保护。

## 本地已核对的代表计划

CPU 测试抽取当前完整 Host planner，替换 CANN Shape/平台接口，按 40 AIV、192 KiB
UB 输入进行计算，不使用旧 Python pattern model 预测路由。

| SELF / OTHER | key | tile | periodRows | batchRows | k5 / b6 |
|---|---:|---:|---:|---:|---|
| `(1280,1,1024)` / `(1280,30,1024)` | 10 | 1024 | 30 | 12 | 否 / 否 |
| `(1280,1,1920)` / `(1280,30,1920)` | 10 | 1920 | 30 | 6 | 是 / 是 |

两个计划均 blockDim=40、segmentCount=1。N 探针在各自阈值减/加 32 个 FP32 元素
上各选一个控制。它们用于正确性和信号检查，不是已恢复的隐藏 Case。
CPU 验证不等于运行时读回 tiling，也不替代 CANN 编译、NPU re-entry 和性能验证。

本地验收：新探针/构建配方/证据处理 8 项、既有 request-order 6 项通过；C++ 片段
使用 ASan/UBSan。doctor 与 metadata 构建通过，全部六个配置完成 metadata 配置。
没有生成新的 CANN RUN，也没有记录新的设备性能结果。

## 本地检查与 B4 入口

```bash
PYTHONPATH=operators/greater/tests python3 -m unittest \
  test_physical_probes test_physical_probe_recipe test_stream_request_order -v

# 默认仅输出计划，不创建 RUN 或操作设备。
python3 scripts/build-physical-probes.py --operator greater \
  --output-root /cache/physical-probes/greater --variants all

# B4：已加载 CANN 8.5.0 环境，从 clean commit 构建。
python3 scripts/build-physical-probes.py --operator greater \
  --output-root /cache/physical-probes/greater --variants all \
  --golden-zip /cache/upload/golden-greater.zip --build
```

构建器顺序生成六个独立 build/私有安装目录，保存配置、源码/RUN/安装树哈希。
OFF 对黄金按 dtype 记录；其他配置强制非目标 dtype 对象与 OFF 一致。若 OFF 与
黄金不同，保留原包与 OFF 的对照，并检查目标配置与黄金的非目标对象后再晋级。
构建完成标记 `built_not_device_validated_not_for_oj`，不自动生成提交 ZIP。

设备验证通过原 S9 `custom_ops_lib`，必须先在 B4 编译原官方桥接，并保存
`sources`（相对文件名到 SHA256）及 `extension_sha256` 的身份 JSON：

```bash
python3 scripts/check-physical-probe-device.py --operator greater --variant k5 \
  --extension-dir /cache/bridges/greater \
  --wrapper-identity /cache/bridges/greater/identity.json \
  --vendor /cache/physical-probes/greater/k5/installed-opp/vendors/customize \
  --output-dir /cache/physical-probes/measurements/k5-first --profile
```

对照使用 `--variant off --cases k3,k5`，选择 OFF 或原黄金安装目录；N 探针则
用对应阈值的 low/high。每种情况各一正一负控制，先 OFF→ON→ON→OFF；只有
变化含糊时加原包复核。使用同一 measurements 父目录以共享设备锁，其他任务也
须保持设备互斥。配置列表只是预打包集合，不意味着全部提交 OJ。

正常计时前不绝对路径预加载 API；每个 case 保留官方 30 对 Mul→Greater，CSV
逐对核对，去前十取后二十中位数，并保存全部时长。结束后查询原 wrapper 缓存
handle，核对 API 绑定到选中私有安装。性能前后需核对完整安装树及实际 kernel
dtype/key 选路；此脚本的 expected_key 字段是期望，不是运行时选路证据。

## OJ 决策与边界

先 k5、n16，再根据需求选择 b6 或一个规模备用包；不用同时交 n8、n32。
每个条件只从明显且可复核的响应判断。重复执行会改变缓存状态，不能把倍率或
增量直接换算成耗时占比、带宽或原始调用数。若一个 Case 聚合多种输入，单一
命中只能说明至少部分工作满足条件，不能把它当成唯一 shape。

B4 必须确认重复后的完整输出、队列重入和正/负信号。黄金原 ZIP 保留；非零探针
是诊断包，不能替代生产包。打包使用已通过验证的 RUN 和同提交源码，不再编译。
