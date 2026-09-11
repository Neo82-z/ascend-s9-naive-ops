# Transpose key4 slab：批量尾行写回，本地候选

状态：本地检查通过；没有执行 B4 编译、设备正确性或计时。不是可直接提交的 OJ RUN/ZIP。

## 证据与选择

用户反馈 slab 探针 Case3=1730.12 μs，group-off 对照 Case3=592.612 μs，支持 Case3 消费 key4 slab。仅据此不能恢复 dtype、精确 shape 或证明 MTE3 占比。

当前 slab 的非32B尾行会在 CopyOutput 中逐行 DataCopyPad。key2 早已使用正确的隐式 UB 源填充计算，把同样的逻辑输出行交给一个二维描述符。这轮只把该方法扩展到 slab。

## 实现边界

- 新开关 `ASCEND_S9_TRANSPOSE_KEY4_SLAB_BATCHED_TAIL_STORE`，默认 OFF。
- ProcessSlabRectangles 在编译期选择 TransposeTile/CopyOutput 的 SlabTailStore 模板；其他调用默认 false。没有在全部 key4 tile 上加入运行时门禁。
- 源 stride：`(roundHigh - align_up(highLength, 32/sizeof(T))) / (32/sizeof(T))`。
- 目标 stride 仍为 `(rectangleOutputRowStride - highLength) * sizeof(T)`。大于 uint32 上限时保留逐行 fallback。
- Host、slab任务划分、GM字节范围、输入搬运、5HD、queue/event和UB分配不变。
- key4 显式 UB 仍为输入80KiB + 输出80KiB + 地址表1KiB =161KiB。
- key2 批量尾行写回和 output-group coalescing 均保持黄金 ON 配置，继续保护 Case5 已有收益。

CANN 对 UB→GM 的非32B blockLen 隐式源填充及 srcStride 单位有明确说明：[官方非对齐搬运说明](https://www.hiascend.com/developer/techArticles/20250627-1)。二维描述符减少的是调用/标量提交数，不能直接等同于减少物理内存事务数或按比例降低 Task。

## 本地验证

1. 实际 CopyOutput 函数体接入字节寻址 DMA 模型：4 种开关组合 ×2016 几何 =8064。覆盖1/2/4字节元素、矩阵和普通rectangle负控、slab正控、完整/尾行以及大于4GiB目标gap fallback。ASan/UBSan通过。
2. 实际 ConfigureRectangle、ProcessSlabRectangles、DecodeRectangleOuter、CopyOutput 联合执行；5HD仅由正确本地转置替身代替。6个几何覆盖三种字节宽度、middle轴、prefix切换、high=256+1、非整slab边界。每个输入字节用唯一地址token验证完整排列，检查写覆盖、UB边界、32B块跨核所有权。通过。
3. 上述6个模型的 MTE3 描述符总数 OFF=8325、ON=1550。此数字是模型调用计数，不是设备计时或硬件带宽。
4. 新开关的 CMake ON/OFF、冲突拒绝和优化配方 dry-run 通过；禁止与 slab/route 重复探针混用。
5. 既有 slab 诊断分发、output-group模型、矩阵排列及rectangle所有权检查，以及 doctor/metadata 检查已运行。详见本轮工作记录。

模型不模拟真实指令时序、CANN lowering或UB bank行为；正式 UB 编译报告和设备 bit-exact 仍需 B4。

## B4 最小验证

配方：`operators/transpose/tests/optimization-round.json`。构建器和测量器均新增可选 `--recipe`，旧探针配方保留且不参与这轮构建。

- 只构建 `off`、`slab-tail`。原黄金 ZIP SHA256：`7439500d021f9903deeba609ee5950209102bfad321e7f2daf2970908c26e86f`，原包作为独立控制。
- 正确性：slab、groups、aligned rectangle，再用一个rank5/full+tail几何覆盖 float16/float32/int32/int8，总7个case。全部走原始官方30轮Mul→Transpose wrapper，逐字节比较CPU排列结果。
- 性能仅 `slab`、`groups` 两个case：原包、OFF、ON、ON、OFF、原包。采用现有官方wrapper并取30次任务中后20次中位数，保留原始CSV和实际API绑定。
- 构建审计：OFF/ON Host/API/proto动态库应逐字节相同；记录各dtype对象变化。原包与OFF对象若不同，必须保留原包/OFF/ON三方计时，不能把OFF冒充原黄金。
- 候选建议保留条件：slab相对原包和OFF均稳定改善至少8%，groups无超出噪声的回退。若无明确改善即停止，不继续遍历tile/group参数。
- 相同源码提交产生的同一RUN通过后，才用 `scripts/zip_op.sh` 生成最终OJ包，核对包内源码/RUN哈希。不能提交任何 slab/group-off诊断包。

Slab收益可能有限：若实际任务由MTE2或5HD主导，减少MTE3调用不会带来同等Task下降。当前只认为覆盖路径有证据，尚不宣称性能命中。
