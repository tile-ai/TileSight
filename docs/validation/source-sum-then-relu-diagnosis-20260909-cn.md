# 先 Sum、后 ReLU：工作量和 TileSight 参数诊断

日期：2026-09-09。接续[四点 CUPTI 比较](source-relu-sum-cupti-20260909-cn.md)。
本轮不修改生产模型，不重新采 CUPTI，也不改变官方 H200 定标数值。

## 1. 结论

在这四个参数点上，未发现工作量重复计数或少解析归约。主要可定位的偏差来自两项参数/组合选择：

1. 官方 H200 microbench 表给 DDR 4.2 TB/s，但 adapter 调用 `make_op_group` 时未显式传入 `max_util`，使用其默认值 0.9，实际得到 3.78 TB/s；SMEM/L2 同样额外乘 0.9。
2. 对这两个非周期 kernel，adapter 显式设置 `resident_ctas_per_sm=1` 和 `multi_cta_policy='reject'`。完整时间因而按每 CTA 各阶段串行，再乘波数；没有使用官方已有的多 CTA 资源下界接口。

分别变化这两项能够量化其影响。两者同时变化时，四个试算值与 CUPTI 的差异为 −3.92% 至 +1.23%。
这是有力的定位证据，不是已提交的修复，也不是对实际重叠或实际驻留数的证明。

## 2. Sum：先核对工作量

normalized TIR 明确包含：

```text
一个 CTA 处理 2 × 8192 元素
global → shared：32768 B
shared 读取：32768 B，FP16 → FP32 转换 16384 次
逐行 sum：2 × (8192 - 1) = 16382 次加法
FP32 → FP16 转换：2 次
global 写回：4 B
```

源码中的 `serial(2)` 和 `parallel(8192)` 已计入 Work 的 `[2,8192]` 域，没有在完整时间组合中再次乘 16384。
shared 写入与 shared 读取是两个不同的语义访问，不是同一流量的重复记账。
归约注册为官方 `reduce/sum` workload，使用 FP32 CUDA 吞吐；没有本地 calibration fallback。
上述转换按算子等价工作计数，不应把 16384 次转换称为 16384 次数学浮点运算。

两档 grid 分别为 4096 / 8192 CTA。官方 cache 分析返回 approximate，L1.5/L2 命中率均为 0、DDR miss rate=1；输入 global 字节分别为 128 / 256 MiB，未发现多乘形状维度。
这里是模型的无复用预测，不是实测 cache 命中率。

## 3. Sum：原始时间如何得到

访存调用链：

```text
bind_source_memory_costs
→ _phase_memory_timing
→ TileSight make_op_group(max_util 默认 0.9)
→ hw_usage_from_resources
```

官方函数公式为：

```text
DDR service / CTA = bytes / arch.ddr_bandwidth × sm_count / max_util
                 = 32768 / 4.2e12 × 132 / 0.9
                 = 1144.279 ns
```

虽然 `H200_SXM.set_to_microbench()` 设置 `ddr_max_util=1.0`，该 helper 的公式读取的是独立参数 `max_util`，不是这个架构字段。
因此“使用官方 microbench”并不等价于“直接使用其全部带宽、不另行打折”。
当前计算 workload 也会通过 `inspect.signature(make_op_group)` 读取默认 0.9，计算 `per_sm_scale=132/0.9`。本轮试算保持计算侧这一点不变，只改变访存调用参数。

原始每 CTA 合计：

```text
1144.279 ns（global → shared）
+176.400 ns（shared 读取，与转换按 max 组合）
+ 48.569 ns（reduce_sum）
+  0.005936 ns（输出转换）
+  0.139683 ns（写回）
=1369.394 ns
```

完整时间：`ceil(4096/132) × 1369.394 ns = 43.821 µs`；大档 `63 × 1369.394 ns = 86.272 µs`。

## 4. Sum：只变化官方参数的试算

两项相互独立变化：

- 访存 `max_util`：默认 0.9 或显式 1.0；不改 H200 带宽表，不缩放计算侧 service。
- `resident_ctas_per_sm`：1 或 2；大于 1 时使用官方 `multi_cta_policy='resource_bound'`。另外试算 4、7，用于判断是否在挑选特定驻留数来对齐结果。

| 试算条件 | Sum 8192×8192 µs | 误差 | Sum 16384×8192 µs | 误差 |
|---|---:|---:|---:|---:|
| 原始：0.9、1 CTA | 43.821 | +27.74% | 86.272 | +32.35% |
| 仅访存设为 1.0 | 39.594 | +15.42% | 77.951 | +19.59% |
| 仅使用 2 CTA resource_bound | 36.621 | +6.76% | 72.323 | +10.95% |
| 访存 1.0 + 2 CTA resource_bound | 32.959 | −3.92% | 65.096 | −0.13% |
| CUPTI，保持原样 | 34.304 | — | 65.183 | — |

官方多 CTA 资源下界计算的是：

```text
resident_group_time = max(
    单 CTA 依赖链完成时间,
    各资源单 CTA service 总量 × resident_CTA_count 的最大值
)
```

它没有删除归约或 SMEM 工作，也不是将整个 latency 生硬除以 CTA 数；同一种资源的 service 仍然累加。
本例 DDR 主导跨 CTA 的资源下界，SMEM/计算不必再完全追加在 DDR 后面。
Sum 在 2、4、7 CTA 的小档试算结果一致；大档只因尾波发生约 0.21 µs 的差异。
因此不是恰好把某个复杂 occupancy 参数调到最佳值才匹配。

但这个接口明确标记 `resident_group_resource_bound_nonconstructive`：它是资源下界，不产生证明该时间可达的完整调度。
2/4/7 是敏感性试算参数，不声称它们都是编译后真实 occupancy。本轮没有读取寄存器或编译产物来断言实际驻留数。

## 5. 然后检查 ReLU

每 CTA 的 Work 为：读取 4096 B、2048 次比较与 2048 次条件选择、写回 4096 B；并行域 `[256,8]`，总计 2048 元素。
没有重复计算线性索引，也没有把 grid 再计入单 CTA 工作量。
同样经过官方 cache 分析，预测 DDR miss rate=1；不是缓存分析失败后进入本地 cost。

原始每 CTA 为 `143.035 + 15.793 + 143.035 = 301.863 ns`。
相同的两项接口参数给出：

| 试算条件 | ReLU 2²⁶ µs | 误差 | ReLU 2²⁷ µs | 误差 |
|---|---:|---:|---:|---:|
| 原始：0.9、1 CTA | 75.164 | +16.05% | 150.026 | +18.68% |
| 仅访存设为 1.0 | 68.041 | +5.05% | 135.808 | +7.43% |
| 仅使用 2 CTA resource_bound | 71.247 | +10.00% | 142.193 | +12.48% |
| 访存 1.0 + 2 CTA resource_bound | 64.124 | −0.99% | 127.975 | +1.23% |
| CUPTI，保持原样 | 64.768 | — | 126.415 | — |

第一档“仅 2 CTA”的未四舍五入误差是 +10.0045%，仍略高于 10% 标准。
ReLU 在 2/4/8 CTA 下试算结果相同；不需要为它选择不同的 cost 系数。
与 Sum 相比，ReLU 的计算部分更小，所以只消除访存的额外折扣就已降到 10% 内。

## 6. 对后续修改的启示与限制

建议讨论两项通用接口策略，而不是改 Sum 或 ReLU 的专门规则：

1. 明确 workload cost 的利用率参数与所选官方架构数据的关系，不能一边说使用 microbench 实测容量，一边不披露 helper 另行打折。是否取消额外折扣是待确认的政策选择，不能因四点更接近就宣布 0.9 一定错误。
2. 非周期路径也应从 source-level thread/shared-memory 信息形成 residency 约束，并显式选择官方多 CTA 分析政策，不能始终硬编码 1 CTA。不要把本轮试算的 2 CTA 直接写死成正式策略。

当前证据支持“参数/组合选择能够解释主要差异”；不能证明实际 DDR hit、实际 overlap 或所有 kernel 的可实现性。
共享的访存利用率改动可能影响 GEMM/Attention，若实施必须回归，而不能只看本表。
正式预测值仍是原始四点，没有把这些试算写入正式报告或覆盖此前结果。

## 7. 证据与复现

- [工作量、cache、operation cost 及全部 32 项试算](../manifests/source-sum-relu-diagnosis-20260909.tar.gz)。
- 脚本：`experiments/drivers/diagnose_source_sum_relu.py`。只在独立实验进程临时包装官方调用以变化参数，finally 恢复；不修改 adapter/TileSight 源文件。
- 四个 PrimFunc SHA256、参数与上一轮一致；参数为 0.9/1 CTA 时，四个原始模型值均精确复现（核对相对容差 1e-12）。
- 原始 CUPTI 和源码散列见前一份比较报告。
- 183 输出目录：`/home/ang.gao/tilesight-variable-table-T6m5l0/sum-relu-diagnosis`。
- 归档 SHA256：`8016faaa0931a5872cada4a5b15b83e1c984d98f2c3970fb27b925dcb83ef1ee`。

关键代码位置：

- adapter `backends/tilesight_h200/memory_costs.py::_phase_memory_timing`。
- adapter `backends/tilesight_h200/operation_costs.py::_bind_operation`。
- adapter `backends/tilesight_h200/native.py::model_source_native_latency`。
- TileSight `arch/h200_sxm.py::set_to_microbench`。
- TileSight `fused_op_pipeline_wave/overlap_analysis.py::make_op_group / hw_usage_from_resources`。
- TileSight `tilesight_new_api/native_executor.py::_resident_group_bound / model_native`。
