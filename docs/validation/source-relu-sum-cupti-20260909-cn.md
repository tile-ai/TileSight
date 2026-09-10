# ReLU 与按行 Sum：正式模型和 CUPTI 对比

日期：2026-09-09。本轮只新增实验脚本和记录，不修改解析、cost 或 TileSight 接线，不拟合测量值。

## 1. 结论

四个测例都成功得到正式模型的完整 kernel-body latency，正确性通过，三组 CUPTI 采样稳定。但全部超过 10% 误差目标，且模型一致偏慢。

| TileOps kernel | 输入形状（FP16） | 模型 µs | CUPTI µs | 误差 |
|---|---|---:|---:|---:|
| ReluFwdKernel | 67,108,864 元素 | 75.164 | 64.768 | +16.05% |
| ReluFwdKernel | 134,217,728 元素 | 150.026 | 126.415 | +18.68% |
| ReduceKernel，sum | 8192 × 8192，沿末轴归约 | 43.821 | 34.304 | +27.74% |
| ReduceKernel，sum | 16384 × 8192，沿末轴归约 | 86.272 | 65.183 | +32.35% |

误差为 `模型 / 实测 - 1`。实测列是三个独立会话中位数的中位数。
ReLU 的 rows × columns 仅用于实验参数描述，实际 kernel 输入是展平的一维 tensor；没有将二维循环强加给它。
结论仅覆盖这两个 kernel 的四个参数点，不代表全部 elementwise/reduction。

## 2. 条件与身份

- 183.166.183.33 的 H200，物理 GPU 1，UUID `GPU-3a3112ff-837c-3b87-38d1-cb203d656589`。
- SM 1500 MHz，显存 3201 MHz；每个会话以约 0.5 秒间隔记录频率，所有采样均符合条件。这是离散监控，不声称排除采样间隔内的瞬态变化。
- TileLang 0.1.12；TileOps `95ba6cae78856ec2f610535fde3d44df198d39e8`；TileSight `48e4158459bee5df830ae4ab7dda541edaa3dc4d`；官方 `H200_SXM.microbench` 数据。
- adapter 为当前未提交工作树，分支 `feature/ir-python-tilesight-h200`，HEAD `62201aad51c7bc5651879e8d7aad7e1d063a7bee`。JSON 保存全部 src Python 文件 SHA256，而非仅记录不能代表工作树的 HEAD。
- 每个模型与对应 runtime 的 PrimFunc SHA256、config、specialization 和 adapter 文件散列严格相等；汇总器也检查模型散列与当前源码相等。
- ReLU 默认 `register_copy / threads=256 / num_per_thread=8`；每 CTA 2048 元素。没有沿用之前 unary 非默认配置的闭包失配问题。
- Sum 默认 `block_m=2 / threads=128`；每 CTA 处理两行，每行 8192 元素。
- 不开启 autotune，设置 `TILELANG_DISABLE_CACHE=1`；runtime 日志保留 fresh compile 记录。TileOps 构造可能触发编译，但模型只消费取出的 PrimFunc 和 Python 参数，不读取编译产物。

| kernel | 两档 grid.x | CUPTI block.x | CUPTI dynamic shared memory |
|---|---|---:|---:|
| ReLU | 32768 / 65536 | 256 | 0 |
| Sum | 4096 / 8192 | 128 | 32768 B |

CUPTI 中的资源字段仅用于本轮身份/结果核对，没有回填模型。

## 3. 计时与正确性

每个参数点启动三个独立进程；每次正确性校验后 warmup 5 次，再采集 20 次同一 kernel 的 launch。
Nsight Systems 通过 CUPTI Activity 记录 `end-start`，不使用 CUDA Event，不扣减固定成本，不测 host dispatch。
输入 seed=20260909；同一会话复用输入地址，不刷新 L2。输入本身分别为 128 / 256 MiB，仍大于 H200 L2，但这不能替代对命中率的实际证据。
捕获区间只调用 TileOps kernel，不经过 Op.forward，也不包含 PyTorch reference、输入生成或正确性运算。

汇总器要求每组恰好 20 个 kernel activity、一个 kernel 名和一个 stream；没有按耗时过滤活动或去掉慢样本。
稳定条件为组内 `(p90-p10)/median ≤ 5%`，组间中位数跨度不超过 5%，且频率采样符合上述值。

| case | 三组中位数 µs | 最大组内 p90–p10 / median |
|---|---|---:|
| ReLU 小档 | 65.024 / 64.7195 / 64.7675 | 4.10% |
| ReLU 大档 | 126.415 / 126.383 / 126.431 | 2.07% |
| Sum 小档 | 34.432 / 34.048 / 34.304 | 4.11% |
| Sum 大档 | 65.1835 / 65.183 / 65.008 | 3.16% |

ReLU 与 `torch.relu` 逐元素精确相等。
Sum 与 `x.float().sum(-1).half()` 比较，rtol=0.002、atol=0.125；小档观测到的最大绝对差为 0.001953125，具体每组结果保存在 JSON。

## 4. 模型实际组合了什么

正式入口为 `profile_source_primfunc`，完整延迟由官方 `native_executor.model_native` 返回。
两个 kernel 都没有周期循环，所以 periodic II 是“不适用”，不是建图失败；按有限阶段依赖完成组合。
它们不匹配 GEMM/Attention 专用 composite provider，这不妨碍正式通用路径返回 complete。

以下是单 CTA 的模型 local completion，不是实测 phase latency：

| ReLU 阶段 | ns | 资源 |
|---|---:|---|
| global → fragment | 143.035 | DDR、L2、L1.5 |
| 比较与选择 | 15.793 | CUDA |
| fragment → global | 143.035 | DDR、L2、L1.5 |
| 串行合计 | 301.863 | |

| Sum 阶段 | ns | 资源 |
|---|---:|---|
| global → shared | 1144.279 | DDR、L2、SMEM |
| shared 读取和 FP32 转换 | 176.400 | CUDA、SMEM |
| reduce_sum | 48.569 | CUDA |
| 输出转换 | 0.005936 | CUDA |
| 写回两项 FP16 | 0.139683 | DDR、L2 |
| 串行合计 | 1369.394 | |

当前报告的组合策略为 `source_program_order_serial`，并明确假设 `one resident CTA per H200 SM`。
ReLU 两档分别使用 249 / 497 waves；Sum 两档使用 32 / 63 waves。非空尾波按完整一波计时。
阶段内部可以带多个资源，阶段之间在这里按源程序顺序串行；这不是对硬件实际重叠状况的测量。

## 5. 目前能确定的问题和未确定的原因

已确定：

1. 误差不是只有很小输入才出现。128 / 256 MiB 输入下，两种 kernel 都偏慢，而且扩大规模后相对误差没有消失。
2. Sum 并非没有解析到归约。当前模型有五个阶段，显式包含转换、归约和 shared-memory 读取。
3. 这两个非周期 kernel 的完整延迟仍走单 CTA/SM、源顺序串行的组合策略；它没有在此组合中表达跨 CTA 的计算和搬运重叠。
4. 四组结果的稳定性和正确性满足本次标准；不能简单用 launch 噪声解释 16%–32% 的系统性偏差。

待验证的原因，不在本轮修改：

- 官方带宽数值与这两个实现的有效访存服务之间存在差异。按逻辑字节/实测时间，ReLU 约为 4.14 / 4.25 TB/s，Sum 约为 3.91 / 4.12 TB/s；这里是逻辑有效带宽，不是测得的 DDR 物理流量。
- 单 CTA/SM 下逐阶段相加可能把跨 CTA 可重叠的计算、SMEM 与全局搬运全部累加。Sum 的 SMEM/归约额外成本因此尤其值得检查。
- 尾波计时是保守边界，但大档相对误差反而更高，因此尾波不能独立解释主趋势。
- 缓存命中、实际 DRAM 流量、硬件重叠未用 NCU 测量；不能据 CUPTI 总时间唯一分离这些因素。

下一步应先讨论非周期多 CTA 的通用组合方式，以及官方访存服务的适用假设。不能按 ReLU/Sum 名称调系数，也不能直接删除归约或 shared-memory 成本来对齐实测。

## 6. 文件与复算

- [结构化结果](../manifests/source-relu-sum-cupti-20260909.json)：全部 240 个原始时长、配置、频率、源码散列和误差。
- [原始模型与 CUPTI 归档](../manifests/source-relu-sum-cupti-raw-20260909.tar.gz)：四个模型、十二组 nsys-rep/SQLite、日志和元数据。
- 实验入口：`experiments/drivers/source_relu_sum_comparison.py`。
- 执行器：`experiments/drivers/run_source_relu_sum_comparison.py`。
- 汇总器：`experiments/drivers/summarize_source_relu_sum_comparison.py`。

归档 SHA256：`f909382468ad5f75079d2981738aa7b6fc639a1c2fc040c8f6c9c61e9e0f81d2`。
服务器原始目录：`/home/ang.gao/tilesight-variable-table-T6m5l0/relu-sum`。

```powershell
python experiments/drivers/summarize_source_relu_sum_comparison.py --input RAW_DIRECTORY --output SUMMARY.json
```

本轮没有新增生产模型、修改官方定标或改动已有失败测试；没有 commit/push。
