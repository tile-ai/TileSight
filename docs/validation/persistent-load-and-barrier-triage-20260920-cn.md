# Persistent 输入的 CTA 负载与 named-barrier 初步排查

范围：旧 TileOps `95ba6cae` 的 `_gqa_fwd_ws_persistent_causal_kernel`，冻结测例 `attention_persistent_b1_h32_s2048_d128_fp16`。本轮只读排查，不修改 adapter、kernel 或测试预期。

## 1. 负载分布

源码/高层 TIR 给出 132 个物理 CTA、256 个逻辑任务；任务编号为 `w * 132 + bx`，超出 256 时退出。
每个任务处理一对 query tile：`m = pair_idx` 和 `15 - pair_idx`，其 KV 循环分别为 `m + 1` 和 `16 - m`，合计恒为 17。

由这些源表达式推导（不是全 CTA 同步图运行结果）：

| CTA 编号 | 数量 | 每 CTA 任务数 | 每 CTA 的逻辑 KV 迭代 |
|---|---:|---:|---:|
| 0…123 | 124 | 2 | 34 |
| 124…131 | 8 | 1 | 17 |

总次数 4352，平均 32.969697，最大 34；`max/mean - 1 = 3.125%`。最大/最小为 2，但只有 8/132 的 CTA 半载，不能仅凭该比值判为严重整体不均衡。
配对消除了不同 query 行因 causal 长度产生的大部分工作量差异，剩余差异来自任务数不能被 CTA 数整除。两个代表 CTA 的真实 walker 结果 34/17 已独立验证。
这是主要工作量的分布，不是已算出的 CTA latency，更不是 SM 实测利用率。

### 阈值方案（用户已同意，尚未实现）

保留两种检查，不能混合：

1. 解析完整性：每个上下文是否能确定次数、路径及工作量。不能靠放宽阈值让未知值通过。
2. 负载差异：建议以 `max/mean - 1` 对完整 CTA 预测时间评价，配置阈值（首版建议 10%）；现阶段仅有工作量时明确标为 workload 指标。保留分布和最大/最小值，阈值不将近似均衡改写为严格相等。

已知的非均匀工作量不应仅因超过诊断阈值而拒绝分析；继续按获批的最大完整 CTA 时间估计，并披露适用域。此例按 workload 指标低于建议阈值。

## 2. 同步排查：启动通知属于谁

固定版本 Python 源码 `tileops/kernels/attention/gqa_fwd_ws.py` 第 233–260 行及第 335–365 行，与捕获的高层 TIR 一致：

| 执行组 | 首次 named-barrier 操作顺序 |
|---|---|
| tx=128…255，consumer 1 | `arrive(1,256)` → `sync(1,256)` → 计算/`arrive(2,256)` |
| tx=256…383，consumer 2 | `sync(2,256)` → 计算/`arrive(1,256)` |

TileLang 0.1.12 的 `language/builtin.py:974` 明确说明 `named_barrier_arrive` 只到达、不等待；`sync_threads` 到达并等待。这里检查的是源码接口语义，不读取生成 CUDA 或二进制。

当前模型按各参与线程的到达序号区分 barrier generation：consumer 1 的 bootstrap 占用 barrier 1 的 generation 0，其首个 sync 因而进入 generation 1；consumer 2 的首个 arrive(1) 仍进入 generation 0。真实 CTA 0 结果显示 barrier 1 有 35 代、barrier 2 有 34 代；最后一代前者只有 128/256 到达，并形成依赖环。

相比之下，当前正式 `examples/kernels/gqa.py` 在另一个 consumer（`my_bar=2`）中 `arrive(1)`，用于启动等待 barrier 1 的 consumer。这与上述旧输入不同，不能把该差异归因于本轮循环求值。

NVIDIA 的 [barrier 语义](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-bar-barrier) 也要求防止 warp 在 barrier 重置前执行超出预期的同一 barrier 操作。现有证据支持优先核查旧输入的启动协议，尚不据此声称真实 GPU 必然死锁，也不认为按线程到达序号建模对所有合法 named-barrier 写法均已证明完备。

已有最小对照 `test_named_barrier_bootstrap_must_come_from_the_other_participant` 覆盖通知来自同一/另一参与组：前者被拒绝，后者完整。连同 named-cycle 测试本轮定向复跑 3 passed。该测试证明当前规则行为一致，不单独构成对硬件行为的验证。

下一步应明确旧输入协议是否合法，再决定修 adapter 同步语义或更正验证输入；不删除 generation、依赖环检查，不补造 arrive。

### GPU 运行证据：修正初步怀疑

随后按用户要求，在 183 的空闲 H200 GPU 7 上实际 fresh compile 并执行同一冻结 kernel 一次，成功完成且结果正确。**因此不能继续以旧 kernel 协议有误作为工作前提，更不能据此更换正向测试输入。** 需要解释真实执行与当前同步图为何不一致，再决定通用解析修复。

- TileOps 源码路径、构造参数与固定测例相同；高层 TIR SHA256 严格等于冻结值 `d636eb7b89fc69285fc8f0e4589133e71d4f5d0ee6d2ef5a47d0502fd397721d`。
- TileLang 0.1.12，PyTorch 2.10.0+cu129；设备 H200、132 SM，GPU UUID `GPU-160d0aba-9b26-a565-59df-5389abc56d51`。
- 原 builder 自带编译选项、输出参数设置保持不变；关闭 TileLang cache，没有改 barrier、源 kernel 或 adapter。实际执行必需 CUDA 编译，但不将编译产物输入模型分析。
- 输入 q/k/v 均为 `(1,2048,32,128)` FP16，`torch.manual_seed(1234)`，标准正态；causal、softcap=0、block_m=block_n=128。
- 参考为 PyTorch SDPA 的 MATH 后端，输入转 FP32，causal=True、dropout=0。
- kernel launch 后 `torch.cuda.synchronize()` 正常返回；输出全部有限，最大绝对误差 `0.0009703636169433594`，RMS 误差 `0.000023449903892469592`，`atol=rtol=0.01` 比较通过。
- 单次运行成功不证明所有调度/输入下均安全，但已否定“当前输入必然无法完成”的判断。当前源层事件图的 cycle 不能被当作已验证的 GPU 死锁。
- 使用独立进程、launch 阶段 20 秒看门狗；没有触发超时，无 GPU reset、无锁频调整。首次调用及同步的主机耗时包含初始化，**不是 CUPTI kernel latency**，不用于精度比较。

脚本及原始 `result.json`/`worker.log` 保存在仓库同级 `contextual-loop-validation-20260920/` 的 `run_persistent_gpu_probe.py` 和 `persistent-gpu-probe-20260920/`。这轮只增加诊断证据，不修改产品实现。

### 最小 GPU 对照与修正方向

2026-09-20 又在同一 GPU 做了两个 fresh-compile 双线程组握手实验：两组各 128 线程，named count=256，4 轮；区别仅是启动的 `arrive(1)` 来自等待 barrier 1 的组，还是等待 barrier 2 的另一组。
两个 kernel 均正常返回，输出均为 `[1,2,3,4,1,2,3,4]`。原始记录见同级验证目录 `named-barrier-minimal-20260920/result.json`，脚本为 `run_named_barrier_probe.py`。
此最小脚本的 adapter 同步探针停在 `explicit_thread_partitions_not_proved`，所以它只是 GPU 协议对照，不计作 adapter 已通过的正向回归。

独立核查认为：当前“各线程第 n 次到达就是 barrier 第 n 代”的规则需修正；不能以 contributor domain 重复为由一律拒绝两个不同的动态 named 到达事件。
但也不能按任意 actor 顺序累计事件来宣称证明完成。新的有限求解必须保留等待门和其他异步依赖，只有代次匹配唯一才生成正式同步边。
详见[独立修正方案](../plans/named-barrier-generation-20260920-cn.md)。本阶段尚未修改正式实现，旧 persistent 正式 latency 仍未打通。

## 3. 原 13 条失败必须闭合

仍作为本轮后续验收目标：10 个测试函数、13 条 failure 均需逐项解释并恢复有效测试职责，不能长期只标记“已知失败”。
先核清源协议，再接逐 CTA 执行到 Work/依赖/官方 DAG，最后处理旧 topology/helper 断言与当前正式入口的对应。
若证明旧成功测例自身协议无效，应单独设计和审阅正确的正向输入，保留原错误协议为反例；不能私自改 kernel 后仍声称验证的是相同冻结输入，也不能仅将成功预期改为 unsupported/skip。
