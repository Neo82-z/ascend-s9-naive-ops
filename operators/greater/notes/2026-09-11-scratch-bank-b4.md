# B4：scratch地址错开使Vector变快，但Task持平，停止扩展

构建源码：`b436f337bebc11506cd5da7581c48ebc41df880c`。分支：`codex/greater-key10-scratch-bank-20260911`。后续记录结果的文档提交不是RUN构建提交。

结论：三份构建完成，30/30项设备准确性通过，R998/G4的6次双顺序计时完成。COLOR没有达到事先约定的约2% Task门槛，未继续R999性能验证、未生成OJ ZIP。生产仍保留fb08d2f OWNER原包，最近已知OJ为557.76us。

## 完整计时

代理为SELF `[432,1,998]`、OTHER `[432,96,998]`。实际key10、40 AIV、M4096、panelRows16，P96为6批。每个application原样运行官方30对Mul→Greater，丢弃前10次Greater，取后20次中位数。以下单位均为us。

| 版本 | 第一次application中位数 | 第二次application中位数 | 两次均值 | 相对OFF改善 |
| --- | ---: | ---: | ---: | ---: |
| OFF，原OWNER | 287.446 | 284.856 | 286.151 | — |
| ARENA，同空间/分配控制 | 287.256 | 289.156 | 288.206 | -0.718% |
| COLOR，按槽错开scratch | 286.666 | 285.576 | 286.121 | +0.0105% |

顺序严格为`OFF → ARENA → COLOR → COLOR → ARENA → OFF`。COLOR相对ARENA均值改善2.085us/0.723%，相对OFF只差0.030us。两次COLOR都慢于末次OFF；OFF首尾相差2.590us。因此不能把本轮称为稳定Task收益，也不能将六次application内的多次launch当成大量独立实验来构造强统计结论。

## 有效线索：Vector缩短没有转化为端到端收益

下面每个字段先取application内后20次中位数，再平均两次application。字段会重叠，不能相加或相减推导关键路径、总线字节数或可回收时间。

| 版本 | Vector | Scalar | MTE2 | MTE3 | AIV |
| --- | ---: | ---: | ---: | ---: | ---: |
| OFF | 85.417 | 43.004 | 219.822 | 84.031 | 279.659 |
| ARENA | 85.376 | 37.734 | 221.452 | 85.060 | 281.785 |
| COLOR | 75.732 | 37.903 | 222.805 | 87.439 | 279.957 |

两次ARENA的Vector均为85.376us，两次COLOR均为75.732us；相差9.644us，约11.3%。两者使用相同显式UB、初始化长度、M4096、panel16和DMA几何。这支持scratch地址改变对计算阶段有效，但没有采集逐指令trace或UB资源冲突计数，不能严格证明全部差异都来自EQ bank冲突。

ARENA自身相对OFF还减少了约5.27us Scalar时间，却没有Task收益，也说明必须保留同分配控制。COLOR的MTE2/MTE3字段并未下降。

当前证据更支持：在这个OWNER代理和调度下，进一步缩短Vector有较多部分被其他流水覆盖，不能直接从Vector少9.6us推导Task少9.6us。不据此宣称HBM/L2已达物理上限，也不宣称所有UB布局、原生比较或其他schedule优化都无效。

后续若有能改变搬运字节数、批次数或关键等待关系的新结构，可再考虑复用本轮地址技巧；本轮不继续padding扫描、不追加OJ探针。

## 正确性、身份与环境

- 物理Ascend910B4，NPU0/chip0，driver25.5.1，固定CANN/ops8.5.0。首个域名连接超时后，经该域名解析出的地址连接恢复。机器本轮启动后`/cache`为空，源码与两个冻结原ZIP均从本地上传，未使用GitHub。
- OFF五个dtype object与冻结OWNER原ZIP逐字节一致。ARENA/COLOR只有INT32 object改变，其他四种dtype保持一致；Host/API/proto由既有审计校验相同。
- 三个版本各10项准确性，覆盖G1/2/4/8、尾批、全大于、全相等、row==tile回退、key11回退、FP32控制；含INT32全范围随机数及边界值。6个profile application也通过输出校验。
- 准确性检查原wrapper最终返回结果，不声称逐个检查了所有中间launch。G8准确性已覆盖，但未执行G8性能比较。
- OFF显式UB181664B，ARENA/COLOR181920B。未另外获得compiler峰值UB报告。
- 会话正常结束，退出码0。结束时设备健康、无NPU进程；没有关闭服务器，没有留下本轮后台实验。

冻结OWNER ZIP SHA256：`923064fef316ddcd047e0d448609d22d07fe0f8d64de9290ff97f0c3d15fe163`。

## 本地证据

目录：`/Users/neo/Downloads/greater-scratch-bank-b4-20260911`。

- `verified-summary.json`：本地独立复算的30项准确性、6次计时和对象身份校验。
- `evidence/measurements/`：原始CSV、官方调用顺序、worker输出、运行时对象选择记录。
- `evidence/build/`：OFF/ARENA/COLOR与两个原包的RUN、安装树、构建manifest和日志。
- `analyze-local.py`与`collect-remote.py`：归档和独立复算脚本。
- `greater-scratch-bank-b4-evidence-20260911.tar.gz`：25,306,215字节，708个证据文件已逐一核验。

证据包SHA256：`18109a20aab020c1b8e50cb9afc4888f3a1e59f055b254e00d4292947a2e94d8`。

远端工作目录：`/cache/greater-scratch-bank-20260911`。保存的实验RUN仅供复现，不是推荐OJ提交包。
