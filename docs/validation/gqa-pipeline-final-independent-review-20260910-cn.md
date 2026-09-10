# GQA 显式异步流水目标最终独立审计

日期：2026-09-10。

最终结论：**CODE PASS**。

本轮目标已在约定边界内达成：官方 TileOps `GQADenseWsKernel`
可以从 Python 文件的 `get_tir` 结果出发，经通用显式异步语义、有限实例图和周期图，
使用官方 TileSight H200 计算/访存成本、周期调度和 native grid/wave 组合，
输出 II、有限 CTA 完成时间和完整 kernel-body 预测。路由不依赖 GQA/Attention
分类、固定 phase 编号或编译产物；新路径失败时也不用旧串行时间补值。

## 1. 审计范围与判定标准

审计使用：

- TileOps `7435f7411ec797075a9f08c3b6d08f41feb01071`；
- TileSight `48e4158459bee5df830ae4ab7dda541edaa3dc4d`；
- Stage 3 冻结源码 `artifacts/gqa-dense-ws-20260910/stage3-src-final.tar.gz`
  作为实现差异基线，不使用含大量旧改动的 Git HEAD 推断本轮范围；
- 最终四例证据 `artifacts/gqa-dense-ws-20260910/stage4-reviewed-final/`；
- 最终源码快照 `stage4-src-reviewed-working.tar.gz`、五例回归和机器可读清单。

直接阻断条件为：使用 CUDA/PTX/SASS/二进制反推；自建成本或用完整
Attention 专用时间代替 DAG；按 GQA 名称猜流水结构；新路径失败后隐藏退回串行；
官方 TileSight 实际输入与公开证据不一致；或正式四例/旧回归验证失败。
未发现上述阻断。

本审计不比较 CUPTI，不运行 GPU kernel，不声称对真实硬件可达性或全局最优已经验证。

## 2. 源码路径审计

Stage 3 到最终源码的差异仅包含 6 个接线文件和 2 个新后端模块：

- 接线：`native.py`、`periodic.py`、`source_dag.py`、`source_profile.py`、
  `source_value_analysis.py`、`workload_values.py`；
- 新模块：`source_pipeline_costs.py`、`source_pipeline_grid.py`。

没有删除 Stage 3 文件，也没有在通用 source-pipeline 源码中发现
`GQA`、`Attention`、`softcap`、`causal` 或类似 kernel-family 路由。
这些名称只出现在正式测例 driver 的文件与参数选择中。

实际路径为：

```text
profile_source_file -> resolve_kernel_entry -> get_tir
  -> build_source_dag / prepare_source_values
  -> schedule_source_dag
     -> bind_official_pipeline_costs
        -> project_source_work
        -> bind_source_operation_costs
        -> bind_source_memory_costs
        -> official OpGroup -> per-phase Timing
     -> official schedule_periodic_dag(extra_orderings=source candidate)
     -> official finite boundary helper
  -> model_source_native_latency
     -> model_source_pipeline_grid
     -> official model_native(resource_bound)
```

路由条件是显式异步/同步事实是否尚未被原周期注解覆盖，而不是 kernel 类别。
`periodic` 和 `native` 使用同一 source/context digest；身份不一致或通用新路径不完整时，
native 返回 `unsupported`，不会继续调用旧 `_model_serial_official_bound`。
独立反例测试已对该边界置为失败陷阱。

计算和访存 binder 接收同一个 `SourceWorkProjection`，合并前会检查同一
phase 中的资源 owner 不重复。同步端点只表达依赖，元数据 phase
只有在无 Work、官方 binder 无服务且 Timing 为零时才允许不收费。

源拓扑顺序仅作为 `extra_orderings` 中的候选者；它仍须通过官方依赖、token
和资源约束。无有限可行 witness 时明确失败，不会制造串行候选。
有限图保留启动和收尾，没有用 `II * iterations` 代替有限 CTA 完成。

grid 层把有限 CTA makespan 和全部有限实例的逐资源服务总量组成一个摘要
`Timing`，只用于调用官方 `model_native`。摘要不冒充原 phase、cache、liveness
或 trace 证据，也没有复制 TileSight 的 wave/tail 公式。

## 3. 正式证据和独立复算

重新运行 `summarize_gqa_source_pipeline_gate.py` 对最终四例的完整公开 JSON 做了以下检查：

- 源码快照中 167 个 `src/**/*.py` 与当前源码逐字节相同；
- original/model bundle 与 quantity context digest 闭合，本轮通过的数量选择全部为
  `exact` 或 `inactive_region`；
- 16 个 metadata phase 严格无 Work、无服务且为零 Timing；
- 工作实例与 Timing 一对一，phase 资源无重复 owner；
- 有限资源顺序完整覆盖实际资源用户且无重复，逐资源服务不超过 makespan；
- grid 摘要的逐资源时间与有限实例累加值一致。

重建的清单 SHA256 为
`1b9f6d23587455ccd679b9df62d943c28be52cf3e8958747ada95fc0615fa6c8`，
与已发布 `docs/manifests/gqa-dense-ws-source-pipeline-20260910.json` 完全相同。

便携归档 `docs/manifests/gqa-dense-ws-source-pipeline-20260910.tar.gz` 的 SHA256 为
`c65055a692bb035f0cedb5d4c8b73272a4ccb15a4b508bdbc00f7adfb45fe4ab`；
归档内 24/24 个文件与正式结果、源码快照和回归文件逐字节相同。

对三个完整场景中的全部静态周期成本上下文重新计算
Work、domain ownership、operation evidence、memory evidence 和 Timing digest：

| 场景 | 静态成本上下文 | digest 失配 |
|---|---:|---:|
| 8192 / noncausal | 56 | 0 |
| 16384 / noncausal | 56 | 0 |
| 8192 / noncausal / softcap=50 | 64 | 0 |

另外，从公开 JSON 取出实际 CTA 摘要 `Timing`、grid、block 和 residency，
在本地固定官方 TileSight checkout 中独立调用 `model_native`；三个 kernel-body
结果与发布值差值均为 0。

五个旧冻结 case 的完整 `tilesight_periodic` 和 `tilesight_native_latency`
JSON 与 Stage 2 基线逐对象完全相同，不只是延迟字段相等。

## 4. 结果闭合

| 场景 | 源 phase | 有限实例 | Timing owner | 每逻辑轮 II | 有限 CTA | kernel-body | 状态 |
|---|---:|---:|---:|---:|---:|---:|---|
| 8192 / noncausal | 172 | 4,255 | 1,812 | 0.940563 µs | 61.220502 µs | 339.491146 µs | complete |
| 16384 / noncausal | 172 | 8,479 | 3,604 | 0.940563 µs | 121.318809 µs | 1,357.964583 µs | complete |
| 8192 / noncausal / softcap=50 | 184 | 4,511 | 2,068 | 1.599237 µs | 103.539296 µs | 603.448555 µs | complete |
| 8192 / causal | — | — | — | — | — | — | `SOURCE_VALUE_UNSUPPORTED` |

三个完整场景都有 2 个 finite witness、0 个拒绝候选。双缓冲组合周期包含
2 个逻辑轮，所以表中 II 是组合 II 除以 2。搜索均为 `search_complete=False`，
best=worst 只说明已找到的候选结果相同，不证明全局最优。

8192 非 causal 的有限图共包含 256 次 contraction；每次 1,048,576 FLOPs，
合计 268,435,456 tensor FLOPs/CTA，与源结构的
`2 consumer * (64 QK + 64 PV)` 一致，没有重复乘线程数或循环数。

causal 场景在数量求值时拒绝非精确的循环起点 `axis:0058` / `expr:0377`，
完整保留 `SOURCE_VALUE_UNSUPPORTED`，没有用最大工作量冒充所有 CTA，
也没有输出伪延迟。目标允许未能证明的变体明确 `unsupported`，因此这是如实的支持边界，不是本轮阻断。

## 5. 独立测试

本 session 本地运行了：

```text
tests/test_source_pipeline.py
tests/test_source_pipeline_contracts.py
tests/test_source_pipeline_periodic.py
tests/test_source_pipeline_quantity_context.py
tests/test_source_pipeline_cost_entry.py

34 passed
```

这组抽验包含通用实例/边投影、地址图像反例、周期平移、非均匀 CTA 数量，
以及成本缺失、metadata 非零、重复 owner、无可行官方候选与无串行回退。
它不重复运行已由 Stage 4 独立代码审阅完成的远程大图 gate。

## 6. 非阻断的后续问题

下列内容不应被解读为本轮已解决：

- 当前复用每个静态 phase 的官方 nominal/approximate cache/service 输入，
  没有预测启动、稳态和收尾的逐轮 cache 状态演化；
- residency 仅使用源声明的 threads/shared/barrier 容量，未使用寄存器或 lowering
  后 shared reuse，因此 2 CTA/SM 是源层容量估计，不是实测 occupancy；
- CTA 间 `resource_bound` 是官方非构造性空间下界，不是已构造的精确跨 CTA 排程；
- 周期搜索没有完全枚举所有资源顺序，有限边界使用固定 TileSight revision
  的内部 helper；后续若升级 TileSight，需重验该合同；
- 更复杂的分支、非矩形地址图像、非均匀 CTA 次数与 causal 循环起点
  需要新的可证明语义，不应通过分类特例或最大值补齐；
- 本轮没有 CUPTI/ncu 比较、kernel launch/host dispatch 计费，
  也没有验证硬件实际执行对官方可实现上界的接近程度。

以上问题已在正式证据的 assumptions/scope 中披露，没有被包装成已经证明的事实。
