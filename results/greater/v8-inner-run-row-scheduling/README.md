# Greater v8 INNER_RUN row scheduling cleanup

本记录对应 2026-08-14 在 Ascend 910B 上运行的
`inner-run-cleanup-mte3r1` balance profile。候选使用独立安装目录：

```text
build/greater-910b-inner-run-cleanup-mte3r1-20260814T032617Z-p4806/installed-opp
```

本轮源码意图对应 `c19c065`（`fix structure`）。控制台日志没有打印 commit
字段，因此这份记录能证明候选 OPP 路径、key、BlockDim、正确性和性能，不能
单独闭合“Git commit -> RUN -> installed OPP”的完整哈希链。原始控制台附件的
SHA256 为：

```text
ecfee286934dcc1f7651430d57b97c865d7d1aaf27e020aa3b42c12b584d749b
```

## 结果

四个 probe 各 profile 5 次，共 20 次；每次均 `accuracy=pass`，全部命中
tiling key 9，`Block Dim = 40`。下表使用脚本生成的 Task Duration 中位数及
对应的逐核 PipeUtilization 聚合值。

| Probe | Task (us) | Core spread | Scalar mean (us) | MTE2 mean (us) | Vector mean (us) | MTE3 mean (us) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 760x8192，单 segment | 15.020 | 13.0% | 4.640 | 4.071 | 3.784 | 3.314 |
| 760x8193，双 segment | 21.000 | 14.6% | 6.996 | 4.340 | 4.786 | 7.590 |
| 608x10000，双 segment | 20.400 | 12.7% | 6.048 | 4.122 | 4.261 | 7.672 |
| 3x100x9001，多 period、双 segment | 13.780 | 19.4% | 4.052 | 4.085 | 2.024 | 3.989 |

## 与 v7 的同 probe 比较

| Probe | v7 Task (us) | v8 Task (us) | Task change | v7 spread | v8 spread |
| --- | ---: | ---: | ---: | ---: | ---: |
| 760x8192 | 15.120 | 15.020 | -0.7% | 13.6% | 13.0% |
| 760x8193 | 23.520 | 21.000 | **-10.7%** | 78.5% | **14.6%** |
| 608x10000 | 19.980 | 20.400 | +2.1% | 33.6% | **12.7%** |

`8193` 的 spread 下降 63.9 个百分点，是“完整 logical row 归属同一核”生效
的直接证据。`10000` 的 Task 回退 2.1%，处于本轮五次 profile 的波动范围，
但负载离散度显著收敛。多 period probe 的 spread 为 19.4%，刚好通过本轮
`<=20%` 门槛，后续实验仍应持续观察。

本轮固定为 `mte3r1`，所以只能验收 row scheduling / period chunk cleanup；
不能把结果归因于二维 MTE3 batch。完整五 dtype matrix、CANN 编译报告以及
`mte3r4/r8` A/B 仍是独立门禁。
