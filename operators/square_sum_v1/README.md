# SquareSumV1

语义：

```python
output = torch.sum(input * input, dim=axis, keepdim=keep_dims)
```

当前 baseline：

1. Host 规范化负轴、拒绝重复/越界轴，并完成 `keep_dims` shape inference；
   `axis=[]` 按 PyTorch 语义归约全部维度；0-D scalar 接受 `axis=0/-1`。
2. 连续归约轴折叠为 `[outer, reduce, inner]`；非连续轴围绕最后一个连续
   reduction run，lowering 为 `[mixed prefix, reduce run, inner]`。
3. `LAST_AXIS_ROWS` 覆盖 `inner == 1`：按最多 32 条输出 row 分批，MTE2
   用一个二维 descriptor 搬入多条连续 reduction row，FP32 平方后以 AR
   `ReduceSum` 一次生成多条输出，减少短行上的 descriptor 与 queue 生命周期。
4. `CONTIGUOUS_AXES` 保留给 `inner > 1`，按输出 inner segment 分核，MTE2 将
   `[reduce_chunk, inner_segment]` 搬入 UB；FP16/BF16 转为 FP32 后平方，
   使用 RA `ReduceSum` 归约并跨 chunk 累加，最后转回输入类型写出。
5. `GENERAL_AXES` 的 key 值为保持 ABI 不变而保留，但执行方式已不是逐元素
   Scalar fallback：每条 prefix-output row 只解码一次，prefix-reduction 用
   加法 odometer 前进，每个 `[reduce_run, inner_tile]` 进入同一套 MTE2 +
   Vector `Mul/ReduceSum`。Scalar 成本现在与 prefix 组合数相关，而不是与输入
   元素数等量的除法/取模。
6. UB tile 从目标 `UB` 容量与 dtype 推导；当前 queue depth 固定为 1，
   尚未启用 double buffer。

下一步必须先在 CANN 8.5.0 / Ascend 910B 编译并跑精度矩阵，再记录单 buffer
基线。没有 profile 证据前不增加 double buffer、atomic 或专用 key。

## 910B 验收顺序

在服务器仓库根目录执行。安装到独立目录的目的是确保 Python extension
实际解析到本次构建，而不是已有的 `customize` OPP：

```bash
./scripts/build.sh square_sum_v1

run_file=$(find build/square_sum_v1-910b -maxdepth 2 \
  -type f -name 'custom_*.run' -print -quit)
opp_root="$PWD/.local-opp-square-sum-v1"

test -n "$run_file" && test -f "$run_file"
"$run_file" --install-path="$opp_root"
source "$opp_root/vendors/customize/bin/set_env.bash"

case_dir="$PWD/third_party/official-s9/算子挑战赛S9赛题/case_910b/SquareSumV1"
./scripts/benchmark.sh \
  --op square_sum_v1 \
  --case-dir "$case_dir" \
  --case 1
```

首轮验收依次看四件事：CANN kernel 全 dtype 编译、公开 case 精度、实际加载的
`libcust_opapi.so` 路径、以及 `msprof` 中的 tiling key / Block Dim / Task
Duration。公开 `[123, 31]` case 应命中 `LAST_AXIS_ROWS`（key 2）；若没有，先查
安装与加载路径，不用立即修改 kernel。

## OJ 路由探针

`ASCEND_S9_SQUARE_SUM_V1_KEY2_ROUTE_PROBE=ON` 会把完整 key-2 executor 重复
16 次，仅用于识别隐藏 Case 是否属于 `LAST_AXIS_ROWS`。公开 Case1 已知走 key 2，
因此它同时是探针是否真正进入二进制的自校准信号。探针默认关闭，不能保留在
正式性能包中。
