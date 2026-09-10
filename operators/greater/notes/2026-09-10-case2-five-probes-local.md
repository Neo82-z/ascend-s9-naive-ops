# Greater Case2：五项独立探针一次准备

B4已完成：实测源码/RUN为74b2b2b，25/25精度组合及10/10正负信号通过，五个ZIP已交付。详见[设备结果与证据](2026-09-10-case2-five-probes-b4-results.md)。下文保留原设计与门禁。

T768/P64/N64M继续用于收紧数值范围；roweq/rowpad补充有效行宽与UB行间距的区别。布局问题不替代前三项。五项在同一B4会话中独立构建和验证，无需等第一项OJ返回才能生成其他包。

本轮完整配方为`operators/greater/tests/case2-probe-round.json`。Host/kernel实现与cb5965f相同，只新增完整配方、CPU计划检查与交付说明；使用已有mode 5/6/7/8/9。

| 包名 | 模式 | 独立条件（均为非空INT32物理key10） | 作用 |
|---|---|---|---|
| t768 | 5 | `tileElements <= 768` | 继续二分物理tile容量 |
| p64 | 6 | `periodRows <= 64` | 继续二分名义复用period |
| n64m | 7 | `totalElements >= 67108864` | 继续约束总输出量 |
| roweq | 8 | `0 < runElements == tileElements` | 有效行填满UB行间距 |
| rowpad | 9 | `0 < runElements < tileElements` | UB每行包含padding |

N64M严格表示64×1024×1024个输出元素，不是输入字节数。五个条件不AND，不添加历次推断门禁。每个命中仍为同launch执行三遍原executor，否则一遍；同提交OFF与原e143黄金对象核验不变。

## 三个性能代理

| 代理 | SELF / OTHER | T / B / P / N | roweq | rowpad | t768 | p64 | n64m |
|---|---|---|---|---|---|---|---|---|
| A | [640,1,1000] / [640,64,1000] | 1024 / 12 / 64 / 40960000 | − | + | − | + | − |
| B | [625,1,1024] / [625,64,1024] | 1024 / 12 / 64 / 40960000 | + | − | − | + | − |
| C | [800,1,768] / [800,128,768] | 768 / 17 / 128 / 78643200 | + | − | + | − | + |

目标均为40 AIV、192KiB UB。A/B检查两个布局；C只新增一个shape，同时为三个数值问题提供另一侧对照。每项性能信号仅使用一个正样例、一个负样例，均与该样例自己的OFF比较，不拿不同shape的绝对耗时互相比。

- 编译六份：OFF、roweq、rowpad、t768、p64、n64m。
- 精度组合25项：OFF覆盖A/B/C和FP32/key11；每个ON覆盖自己的两个信号样例及FP32/key11。
- 性能应用40次：5项×正负2个样例×OFF→ON→ON→OFF四次。每次沿用原官方30组Mul→Greater，丢前10次Greater、取后20次中位数。
- 信号门禁沿用阳性≥1.5、阴性≤1.15、首尾OFF漂移≤10%；不通过则停止打包、保留日志。
- 打包脚本必须核验本轮10项正负信号、固定提交、原黄金对象、非INT32对象隔离、Host库一致性及源/RUN身份；不能混用旧两项或三项验证结果。

## 本地与离线入口

```bash
python3 -m unittest discover -s operators/greater/tests -p 'test_case2_probe_round.py' -v
python3 scripts/plan-greater-case2-probes.py
```

CPU程序编译真实Host及实际Device谓词，检查所有5个问题在全部5个输入上的答案，包括未被选为性能样例的交叉组合。独立测试核对黄金配置、精确阈值、CMake配置及正负样例覆盖。

离线交付目录为Downloads下`greater-key10-five-probes-ready-20260910`，内含新提交bundle、原e143 ZIP、原wrapper源码及单次构建/验证/打包入口；原两包准备目录保留并标记已被完整五包交付替代。

本地准备不代表B4编译、正确性或性能已通过。服务器上完成上述检查后才会出现五个release ZIP；它们仍是故意放大耗时的诊断包，不是优化成绩包，不会自动提交OJ。

OJ可以优先提交roweq、t768、p64、n64m，rowpad用于互补复核；也可一次备齐后由用户按实际额度选择顺序。所有分数须记录包名和五个Case，独立阳性合并解释仍以同一显著工作负载为前提；两个布局都阳性时先复核评测状态与输入/包身份，不能直接推断混合shape。
