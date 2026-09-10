# Greater：有效行宽与UB行间距的互补探针

本页记录最初两项布局探针。用户确认T768/P64/N64M仍需同时准备后，完整B4会话已扩充为[五项独立探针](2026-09-10-case2-five-probes-local.md)，使用case2-probe-round.json。原两项配方保留可复现，不再作为本轮完整交付入口。

本轮为本地准备。没有连接B4，没有Ascend设备编译、NPU精度或性能结论，也没有可提交的OJ ZIP。设备验证通过后才允许打包。

本地检查已通过：25项探针相关测试（含真实Host及实际Device谓词的ASan/UBSan执行）、doctor、metadata配置/构建、diff检查。新流程预演为16个profiling应用，历史geometry默认流程仍为24个；离线入口的Python和shell语法检查通过。Host源码、tiling ABI与历史geometry配方未改变。

## 两个问题

| 包名 | mode | 条件（另有非空INT32物理key10限定） |
|---|---|---|
| roweq | 8 | `0 < runElements == tileElements` |
| rowpad | 9 | `0 < runElements < tileElements` |

当前Host的key10准入保证segmentCount=1，有效非空计划满足0<R≤T，所以两者互斥且覆盖该计划域。不加入T≤1024、K5、P128、N32M等历次推断，也不加入特定shape条件。Host、tiling ABI、原executor、缓存角色、分核、batch、UB分配均保持原样。

命中时沿用已有PhysicalProbeMatches入口，在同一次launch中执行三遍原op.Run()；不命中仍为一遍。默认mode=0。不涉及跨launch状态、结果复用或对官方Mul→Greater流程的修改。

rowpad表示GM有效行搬入UB后存在行尾padding，并不表示GM行间有逻辑gap。两者检测整个launch的计划，不能检测同一个launch内部的完整batch/尾batch占比，也不能直接证明一个OJ Case同时包含两个shape。

## 最小B4集

| 代理 | SELF | OTHER | key / T / B / P / N | roweq | rowpad |
|---|---|---|---|---|---|
| r1000-t1024 | [640,1,1000] | [640,64,1000] | 10 / 1024 / 12 / 64 / 40960000 | − | + |
| r1024-t1024 | [625,1,1024] | [625,64,1024] | 10 / 1024 / 12 / 64 / 40960000 | + | − |

两项均由真实Host以40 AIV、192KiB UB规划得到；GM changingRowStep分别1000、1024，均等于runElements。已有K5/b6/t1k/t512/p128/n32m无法区分它们。两种输入的总行数及核边界位置不同，因此不以A与B相互比较来估计padding成本；每个代理只比较自己的OFF与对应ON。

性能只用上述两个代理，每项探针对正负样例各跑OFF→ON→ON→OFF，共16个profiling应用。每个应用使用原始官方wrapper的30组Mul→Greater，丢前10次Greater，取后20次Task中位数。现有汇总脚本核对任务顺序、数量及BlockDim=40。

精度额外使用已有FP32 dense和INT32 key11作为隔离控制；OFF、roweq、rowpad各4项，总共12个精度组合。输入含完整INT32随机范围及极值/相邻整数，结果逐元素精确比较。独立DEBUG日志核对每组合30次Greater的实际key和所选设备object；只对wrapper返回的最终结果作精度检查，不把它说成30次中间输出全部检查。

预先沿用信号阈值：阳性ON/OFF≥1.5，阴性ON/OFF≤1.15，首尾OFF漂移≤10%。失败保留日志并停止出包，不扩大压力测试矩阵，也不自动调整门槛。

## 身份与打包

- 唯一黄金控制为原e143 ZIP，SHA256 `18b81ce64c1c818f202e6ad1813aa49f8c8fb40dc0a1f6a46955c781beb95a7d`。
- 同提交OFF的五种dtype设备objects须与黄金RUN逐字节相同；两个探针仅允许INT32 object变化。
- 两个探针与OFF的Host/API/proto库须逐字节相同。此要求不等于声称重编译OFF的整包与原e143 ZIP一致。
- 原始wrapper源码哈希保持不变，在B4重编译extension，记录实际加载API和运行前后vendor文件哈希。
- 验证与打包工具新增`--recipe`，默认仍使用历史geometry-probe-round.json。本轮显式使用row-layout-probe-round.json；打包需核对本轮四个正负信号，不能拿旧六项结果替代。
- 用官方zip_op.sh，将实测RUN与同一干净提交的Host/kernel源文件打包。出包后逐项核对ZIP文件集合和哈希。

## 本地入口

```bash
python3 -m unittest discover -s operators/greater/tests -p 'test_*probe*.py' -v
python3 scripts/plan-greater-row-layout-probes.py
bash scripts/doctor.sh
cmake --preset metadata
cmake --build build/metadata --target metadata
```

独立分支为`codex/greater-key10-row-layout-probes-20260910`。离线交付材料另放Downloads，包含干净提交的Git bundle、原黄金ZIP、原wrapper源码、环境选择脚本和单次构建/验证/打包入口；不依赖服务器访问GitHub。source-ref.json与handoff-manifest.json记录最终提交和文件哈希。

## OJ返回的解释

| roweq | rowpad | 在输入/包身份一致、控制稳定时支持的解释 |
|---|---|---|
| + | − | 显著key10工作为有效行宽等于UB行间距 |
| − | + | 显著key10工作为有效行宽小于UB行间距 |
| + | + | 复核评测状态和输入一致性，再考虑多计划/多输入；不能直接判成混合shape |
| − | − | 复核包身份、key10覆盖与信号强度；不能据此选择任一布局 |

同包快慢波动不能单独证明布局切换；这些谓词不依赖GM基址。两包可以在同一B4会话中独立验证和打包，无需等待第一包OJ分数再生成第二包。先提交roweq，若需要交叉验证，rowpad已经备好；两包均为诊断用途，不能替换黄金成绩。
