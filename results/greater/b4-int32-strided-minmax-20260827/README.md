# INT32 reused-row strided Min/Max（Ascend 910B4）

## 结论

这轮把 `BroadcastRows` 从 INT32 key9 reused-row 主路径的强制阶段降级为硬件边界 fallback。计算层现在能直接消费：

- reused SELF：`VMAX(self, other) == other`，SELF 的 repeat stride 为 0；
- reused OTHER：`VMIN(self, other) == self`，OTHER 的 repeat stride 为 0。

因此不再为每个 batch 把复用行物化成完整矩形。修改覆盖两个操作数方向，不依赖隐藏 Case2 的进一步路由身份。

## B4 单 launch A/B

条件：Ascend 910B4 V1、CANN/ops 8.5.0、driver 25.5.1、40 AIV、key9、6,072,000 个输出元素、5 次 `msprof` 中位数。

| 方向 | baseline | candidate | task delta | Vector mean delta |
| --- | ---: | ---: | ---: | ---: |
| reused SELF | 123.622475 us | 117.862358 us | -5.760117 us (-4.659%) | 28.978909 -> 13.159394 us (-54.590%) |
| reused OTHER | 123.262466 us | 119.782394 us | -3.480072 us (-2.823%) | 29.253940 -> 14.883515 us (-49.123%) |

Vector 链缩短约一半，但 MTE2 时间上升，所以 task 端收益被压缩。这说明移除物化确实有效，同时也把下一瓶颈暴露为搬运/流水调度，而不是 INT32 exact Compare 本身。

## 硬件边界

- 910B/dav-c220 的物理 UB 是 192 KiB，但 CANN 8.5 Level-2 helper 从 `TMP_UB_OFFSET = 184 KiB` 使用顶部 8 KiB。显式 `TPipe::InitBuffer` 的预算必须限制在 184 KiB，否则会和 Select 等 helper 的临时区重叠。
- `BinaryRepeatParams` 的 repeat stride 是按 32 B block 编码的 8 bit 字段，最大 255 block。INT32 对齐行 1984 元素对应 248 block，合法；2048 元素对应 256 block，必须回退到 `BroadcastRows`。
- 这两个限制已经同时进入 Host 规划和 Kernel 守卫，不能只在一侧判断。

## 正确性

生产配置：`core0-mte3r8-db1-mp1-cp1-i32rb1-i32maxeq1-i32ubflat1-i32tile10752`。

- B4 完整矩阵：430/430 通过；
- reused SELF/OTHER 分别覆盖 run 512、1024、1984；
- run 2048 验证物化 fallback；
- FP16、FP32、BF16、INT8 和通用广播 fallback 均保留。

## 提交序列

- `dd2c89a`：reused SELF 的 zero-stride VMAX；
- `299b74c`：将显式 TPipe UB 上限修正为 184 KiB；
- `ce29ad0`：恢复宽行的物化 fallback；
- `4bb6f7e`：移除多余 barrier；
- `7f6f46e`：扩展为任一复用操作数；
- `68cd74b` / `bc38047`：补齐硬件边界回归；
- `3abc90d`：按真实字段类型收紧 repeat stride。

## 文件

- `baseline-profile-summary-medians.csv`：`be4f42b` baseline；
- `reused-self-profile-summary-medians.csv`：`4bb6f7e` reused-SELF candidate；
- `reused-other-profile-summary-medians.csv`：`3abc90d` reused-OTHER candidate；
- `ab-summary.csv`：提取后的 A/B 关键指标；
- `final-correctness.log`：提交配置完整矩阵；
- `build-identity.txt`、`device-identity.json`：构建与设备指纹；
- `cann85-c220-ub-abi.txt`：本轮使用的 CANN 8.5 UB ABI 事实。

隐藏 Case2 是否落在 stride 合法区间仍需 OJ 结果验证；若其实际 tile 大于 1984，这一版会正确回退，但不会获得上述直接收益。
