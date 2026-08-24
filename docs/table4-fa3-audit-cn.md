# TileSight Table 4 的 FA3 复现审计

## 结论

论文 Table 4 不能由公开仓库中的 `fa_prefill_wrapper.py` 原样、唯一地复现。

主要原因有两个：

1. Table 4 只给出 batch=1、64 Q heads 和 head-dim=128，没有给 sequence length、KV-head 数、数据类型、tile 配置和具体 FA3 kernel commit。
2. 公开的四阶段 FA-prefill wrapper 不是论文所描述的通用 tile-action DAG + cache/pipeline 路径，而且它对第一个 GEMM 的 FLOPs 计数存在明显缺项。

因此，下面的扫描是“根据 5.73 ms 反推可能参数”，不是对 Table 4 的独立复现。

## 执行方法

审计脚本直接导入 DeepStack `ae` 分支的原始实现：

- `mosaic/op_dtype/fa_prefill_wrapper.py`
- `mosaic/arch/h100.py`
- `tilesight/fusion_support/*`

固定输入为：

- batch = 1
- Q heads = 64
- head-dim = 128
- BF16
- TP/SP/CP/DP = 1
- 默认 tile = 128 × 128 × 32
- software stages = 2
- H100 架构参数使用仓库原值

由于 Qwen2.5-72B、Qwen3-32B 和 Qwen3-235B 都符合论文给出的 64 heads / head-dim 128，扫描同时覆盖 4、8 和 64 个 KV heads。

复跑命令：

```bash
python examples/audit_table4_fa3.py \
  --deepstack-root /path/to/DeepStack \
  --seq 8192 10240 10944 11000 11008 12288 16384 \
  --kv-heads 4 8 64 \
  --json artifacts/table4-fa3-candidate-sweep.json
```

## 最接近 Table 4 的候选

以 `seq=10944, num_kv_heads=8` 为例：

| 指标 | 论文 TileSight | 公开 wrapper | 备注 |
|---|---:|---:|---|
| Time | 5.73 ms | 5.72895 ms | sequence length 是按目标时间反推的 |
| L2 hit | 95.26% | 99.27% | 明显不一致 |
| L2 util | 35.72% | 55.34% | 明显不一致 |
| SMEM | 43.13% | 43.68% | 接近 |
| TC | 70.30% | 34.89% | 公开 wrapper 少计了第一个 GEMM |
| SFU | 35.42% | 35.16% | 接近 |

四个串行阶段分别为：

```text
load Q       0.0623 ms
load K+Q@K   1.7659 ms
softmax+P@V  3.8385 ms
store O      0.0623 ms
```

## TC 利用率为何恰好少一半

FA3 包含两个规模相当的 Tensor Core GEMM：

```text
Q @ K -> attention scores
P @ V -> output
```

公开 wrapper 在 stage 2 中使用：

```python
compute_flops += prod(grids) * head_dim * shard_seq_kv * 2
```

这里 `grids` 统计的是 query tile 数，而不是 query element 数，因此还应包含 `tb_m`。stage 3 的 `P@V` 公式包含了 `tb_m`，stage 2 的 `Q@K` 却没有。

若不修改运行时间，只独立按两个 GEMM 的算法 FLOPs 复核 TC 利用率：

```text
two_gemm_flops = 4 * batch * heads * seq^2 * head_dim
TC util = two_gemm_flops / H100_BF16_peak / predicted_time
```

`seq=10944` 时得到 69.24%，与 Table 4 的 70.30% 很接近。这个结果说明论文表格计入了两个 GEMM，而公开四阶段 wrapper 的统计只有效计入了一个。

这只是计数审计，不应把它当成修正 wrapper 的经验 patch。正确做法是把两个 GEMM 都表示为 tile-action DAG 节点，再由 pipeline envelope 计算它们与 load、softmax 和 store 的重叠。

## Cache 指标为何仍然不一致

公开 wrapper 使用下面的简化命中率：

```python
KV_l2_hit_rate = 1 - tb_m / shard_grouped_seq_q
```

它没有实现论文描述的、基于 tile schedule 和 reuse distance 的 cache traffic 分析。在约 11K tokens 的 GQA 候选上，它给出约 99% L2 hit，而论文给出 95.26%。L2 utilization 也从论文的 35.72% 偏到约 55%。

因此，Table 4 很可能来自另一条更完整的建模链：

```text
FA3 tile-action DAG
-> cache traffic/reuse-distance model
-> resource vectors
-> dependency-constrained pipeline envelope
-> wave aggregation
-> time and utilization metrics
```

公开仓库包含这条通用引擎的组件，但没有发布 Table 4 对应的 FA3 DAG builder、完整输入或一键复现 driver。

## 对 TileLang adapter 的影响

这次审计支持我们原先的架构选择：adapter 应生成通用 `KernelPlan`，而不是调用 `fa_prefill_wrapper.py` 这类按算子手写、且可能与论文主模型分叉的 wrapper。

FA3/融合算子的 `KernelPlan` 至少要表达：

- 每个 tile action 的操作类型、shape、dtype 和 resource usage；
- `Q/K/V` load、两个 GEMM、reduce、exp、rescale、store 的依赖边；
- 中间值位于 register、SMEM 或其他 scratchpad 的位置；
- 循环次数、software pipeline depth 和 tile grid；
- CTA/warp-group 结构、SMEM/register footprint 与由此得到的 residency；
- tile traversal/rasterization，以便 cache 模型推导 reuse distance。

只有这条路径才适合成为 TileLang 与 TileSight 之间稳定、可审计的接口。
