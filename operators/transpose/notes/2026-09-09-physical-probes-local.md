# Transpose 子路径探针：本地准备

基于 `d7501cc`，当前生产 RUN 对应 `670de4b`。原 ZIP SHA256：
`7439500d021f9903deeba609ee5950209102bfad321e7f2daf2970908c26e86f`。
其 OJ 总耗时 2114.424 µs，Case5=1030.592、Case3=601.564 µs。
本轮只准备诊断代码和构建工具，尚未 CANN 编译或在 B4 执行。

| 配置 | 开关 | 要回答的问题 |
|---|---|---|
| off | 当前生产配置，slab probe OFF | 同提交控制，另保留原 ZIP |
| group-off | 仅 COALESCE_OUTPUT_GROUPS=OFF | Case5 的改善是否主要由分组合并贡献？ |
| slab | 仅 KEY4_SLAB_PROBE=ON | Case3 是否执行 `rectangleSlabRows > 0` 分支？ |

三个配置均 GENERAL_RECTANGLES=ON、KEY2_BATCHED_TAIL_STORE=ON；额外 DMA
双缓冲、packed matrices、compact axes、旧 route mask 全部关闭。
`group-off` 是功能相同的性能消融，不是倍增探针；它的设备对象应与 off 相同，
只允许 Host tiling 分组变化。`slab` 在 key4/slab 完整执行后再执行两次，保留
所有权、原转置运算及输出结果。key2 不重复，key4 非 slab 不重复。

## 控制与本地检查

| 情况 | FP16 输入 / permutation | 期望 |
|---|---|---|
| 分组合并目标 | `(2,257,131071)` / `(0,2,1)` | group-off 响应 |
| key2 对齐控制 | `(4096,8192)` / `(1,0)` | group-off 无显著响应 |
| slab 正控制 | `(65,257,128)` / `(2,1,0)` | slab 重复 |
| key4 普通矩形 | `(64,257,128)` / `(2,1,0)` | slab 不重复 |

新增 CPU 测试执行实际 Host `ConfigureRectangle` 确认两组 slab 分支；执行实际
Device Process 的分派片段验证 ON/OFF 调用次数，包含 key2 排除。它不模拟 NPU
重排，也不证明设备队列可重入；该条件必须在 B4 通过完整输出比较验证。

本地验收：原路径/ownership/store、slab 和构建配方共 14 项通过，新增证据处理
2 项通过，共 16 项。doctor 与 metadata 构建通过，三个配置均完成 metadata 配置。

```bash
PYTHONPATH=operators/transpose/tests python3 -m unittest discover \
  -s operators/transpose/tests -p 'test_*.py' -v

# 本地仅打印三组构建计划。
python3 scripts/build-physical-probes.py --operator transpose \
  --output-root /cache/physical-probes/transpose

# B4 中加载 CANN 8.5.0 后，从 clean commit 构建并私有安装。
python3 scripts/build-physical-probes.py --operator transpose \
  --output-root /cache/physical-probes/transpose \
  --golden-zip /cache/upload/golden-transpose.zip --build
```

构建器沿用原 ZIP 独立安装控制，新 off 不替代原包；记录四个 dtype 对象、配置
及源码/RUN/安装树哈希。group-off 四个对象必须与 off 相同；slab 允许四对象变化。
各 RUN 标为 `built_not_device_validated_not_for_oj`，不提前生成 OJ ZIP。

原官方桥接需在 B4 先编译，并生成身份 JSON，含 `sources`（源码相对路径到
SHA256）和 `extension_sha256`。例如：

```bash
python3 scripts/check-physical-probe-device.py --operator transpose --variant slab \
  --extension-dir /cache/bridges/transpose \
  --wrapper-identity /cache/bridges/transpose/identity.json \
  --vendor /cache/physical-probes/transpose/slab/installed-opp/vendors/customize \
  --output-dir /cache/physical-probes/measurements/slab-first --profile
```

配对 OFF 用 `--variant off --cases slab,rectangle`，选择 off/原黄金目录；group-off
配对为 `--cases groups,aligned`。各一个命中/不命中代表，按 OFF→ON→ON→OFF
检验信号即可。与 Greater 使用同一 measurements 父目录共享设备锁，保持串行。
原 wrapper 每 case 30 对 Mul→Transpose，CSV 检查交替、取后 20 次中位数；输出
按原始位模式逐字节比较。计时前无替代 API 预加载，结束后核对缓存 handle 的绑定。
运行时 key/kernel 选路仍需 B4 单独确认；recipe 的 expected_key 仅为期望。

## 返回 OJ 后

先交 group-off；Case5 明显回升支持分组主导，持平则需重新分离尾行/构建因素。
再交 slab；明显放大支持 slab 分支，未放大前先验证包、调用和控制信号。
重复时间不是原 slab 耗时的线性估计，不能推导完整 shape/dtype；若 Case 聚合
多输入，仅能说明其中部分工作满足条件。两个探针都不是新的生产提交包。
