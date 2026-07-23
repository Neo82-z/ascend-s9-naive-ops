# Benchmark protocol

## 官方 runner 的可见行为

以当前 S9 starter 中的 `case_910b/Greater` 为准：

- PyTorch 扩展连续调用目标 aclnn 算子 30 次。
- 每轮前插入一个体量较大的 `aclnnMul`，计时解析脚本会排除该 dummy op。
- `msprof` 采集执行记录。
- 解析时丢弃目标算子的前 10 次调用，把后 20 次的中位数作为 `time_use`。
- starter 中本地 `time_base` 是占位值，不能当作官方基线。

主办方可能更新 starter。每次正式比较前都要重新核对 runner 和比赛页面。

## 可比较实验

两次数字只有在以下条件相同时才直接比较：

- 设备型号与可用 AI Core
- CANN、驱动、固件和 torch-npu 版本
- 算子 `.run` 的安装状态
- starter 版本、case、输入生成方式和 profiler 设置
- 频率、并发负载和超时配置

每次结果至少记录：

```text
commit
dirty/clean
operator and case
CANN version
npu-smi summary
runner path or starter revision
time_use
change under test
```

## 优化循环

1. 用同一输入确认精度。
2. 记录基线。
3. 只改变一项：分核、tile、buffer 数、搬运方式、vector 算法或同步策略。
4. 重复官方 runner。
5. 保存数字和解释；回退无收益或不稳定的变化。

不能从静态代码、CPU 仿真或 macOS metadata build 推断 910B 性能。
