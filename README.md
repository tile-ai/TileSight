# tilesight-for-tilelang

`tilesight-for-tilelang` 将 TileLang semantic TIRX 解码为与 kernel family
无关的 primitive graph，再把 graph 交给 TileSight new API 做周期调度和执行时间建模。

当前唯一主路径是：

```text
TileLang PrimFunc
  -> census
  -> KernelPlan (primitive operations + semantic dependencies)
  -> generic PrimitiveGraphBuilder
  -> AnalysisPlanBundle
  -> primitive cost binding
  -> TileSight PeriodicDAG / RegionIR
  -> model result
```

不再维护旧的 `calculate_matmul_pipeline_wave -> ProfileOutcome` whole-GEMM
执行链。GEMM 只保留为通用 DAG 上的一种 cost-binding view。

## 当前实现

- TileLang v0.1.12 semantic TIRX 全树 census；
- registry-driven `copy`、`fill`、`gemm`、`reduce` decoder；
- `BufferStore` expression-tree elementwise decoder，保留 scalar/SFU 指令组合；
- buffer-level RAW/WAR/WAW 与 opaque barrier；
- 通用 phase/actor/dependency/pipeline-buffer/state-carry graph builder；
- mutable TileLang buffer 到 TileSight single-producer graph buffer 的 SSA versioning；
- TileSight new API lowering、PeriodicDAG II search 与 RegionIR/grid composition；
- generated CUDA 中的 physical block、warp specialization、非均匀寄存器与
  occupancy enrichment；
- general-GEMM oracle binding 与 H200 workload calibration 接口。

未知 TileLang tile-op 会保留为 `OpaqueOp` 并生成 diagnostic，不会从图中静默丢失。

## 已验证切片

### GEMM

真实 TileLang Hopper GEMM 已打通 semantic TIR -> generic graph -> general-GEMM
cost binding -> TileSight new API。锁频 H200 的最终验证结果为：

- 模型 steady slope：`381.954 ns/K-tile`；
- CUPTI steady slope：`387.409 ns/K-tile`；
- steady slope 低估 `1.41%`；
- K=8192 kernel body：模型 `99.219 us`，CUPTI `105.019 us`；
- 尚未建模的固定边界差约 `4.565 us`，当前只记录，不注入经验 patch。

详见 [H200 GEMM DAG 验证](docs/h200-gemm-workload-dag-validation-cn.md)。

### Elementwise / reduction

真实 TileLang v0.1.12 TIR 已验证：

```text
copy -> divide/tanh/multiply -> reduce_max -> copy
```

4/4 primitive 被识别，0 opaque，依赖完整；同一 graph contract 已经通过
TileSight new API 调度测试。

### Softcap Attention

真实 TileLang softcap Attention semantic TIR 已抽取为 23 个 primitive，其中 KV
mainloop 包含 16 个 phase、27 条显式依赖、2 个 pipeline buffer，以及
`scores_max`、`logsum`、`acc_o` 三个 loop-carried state。softcap 只增加局部
`divide -> tanh -> multiply` 节点，不依赖 Attention 分类器。

自动抽取的 semantic graph 已成功 lower 到 TileSight，并通过公共入口得到带 coverage、
witness 和 model-feasible order envelope 的 outcome；当前这条自动路径使用显式标注的
capacity-bound cost，尚未自动恢复双 consumer-WG actor 分工。

作为独立的数值验证，锁频 H200 上已经定标 QK SS、PV RS、单/双 consumer-WG softmax
和 TMA tile service，并把人工审计出的真实双 consumer-WG 16-phase DAG 交给同一套
TileSight lowering/search。`S=2048/4096/8192` 的 CUPTI body 均落在静态 order envelope
内；model-best 只标作乐观模型界，不声称物理可达。该实验说明 DAG/cost/scheduler
链条可用，但不能替代从 TileLang 编译产物自动恢复 actor/order 的 extractor。详见
[H200 Attention 双 WG 验证](docs/h200-attention-dual-wg-validation-cn.md)。

## 公共入口

```python
from tilesight_for_tilelang import profile_tilelang_kernel

report = profile_tilelang_kernel(
    prim_func,
    kernel_id="kernel",
    target_arch="sm_90a",
    arch=arch,
    cost_oracle=oracle,  # 可省略；省略时使用明确标注的 TileSight capacity bound
)

assert report.outcome.status in {"complete", "incomplete"}
```

唯一带 `num_stages` 的软件流水 loop 会自动成为 periodic region；没有软件流水的
elementwise/reduction kernel 会按一次 finite CTA body 建模。多条候选流水不会猜测，
而是返回需要显式 region selection 的诊断。公开 outcome 同时给出 model-best/model-worst
及 witness，不默认取区间中点，也不把 model-best 自动标为物理可达。

GEMM 的完整 GPU runner 是
[`examples/profile_official_gemm_new_api.py`](examples/profile_official_gemm_new_api.py)。
softcap Attention 图抽取和 TileSight contract run 是
[`experiments/analyze_tilelang_softcap_attention_plan.py`](experiments/analyze_tilelang_softcap_attention_plan.py)。

## 依赖与测试

TileLang 和 TileSight 不 vendoring。当前验证基线：

- TileLang v0.1.12；
- [Hamerlate/TileSight](https://github.com/Hamerlate/TileSight) commit
  `48e4158459bee5df830ae4ab7dda541edaa3dc4d`。

将两个项目和本仓库的 `src` 放入 `PYTHONPATH` 后运行：

```bash
python -m unittest discover -s tests -v
```

本地没有 TileLang 时，真实 TIR vertical tests 会显式 skip；正式回归还必须在 TileLang
环境运行一次。性能 ground truth 只采用 CUPTI CUDA kernel activity，不使用 CUDA
event。当前回归为本地 33 项（4 项真实 TileLang case skip），远端真实 TileLang 与
TileSight 环境 33/33 通过。

## 文档

- [Graph-first adapter v1 实施 contract](docs/graph-first-adapter-design-cn.md)
- [Adapter v1 交付状态](docs/adapter-v1-delivery-status-cn.md)
- [DAG microbenchmark 计划](docs/dag-microbenchmark-plan-cn.md)
- [TileSight new API 输入审计](docs/tilesight-new-api-input-audit-cn.md)
- [H200 GEMM workload-DAG 验证](docs/h200-gemm-workload-dag-validation-cn.md)
- [H200 Attention 双 consumer-WG DAG 验证](docs/h200-attention-dual-wg-validation-cn.md)
- [早期 adapter 设计与决策历史](docs/adapter-design-cn.md)

最后一项是历史记录，不是当前 API 说明。

当前开发顺序以 v1 contract 中的七阶段计划为准：先定稿 Plan 形式和 semantic/physical
抽取边界，再用 GEMM、elementwise/reduction、Attention 三个 case 完成统一入口闭环。
TileOps 全仓 census 与完整 decoder/lowering coverage 是紧随其后的独立阶段；在完成该
扫描前，本项目只声明 v1 vertical-slice coverage，不声明 TileOps-complete。

## 已知边界

- graph dependency 目前按 buffer ID 保守分析，尚未做 region-overlap 精化；
- reduction execution scope 仍需从 layout/lowering enrichment；
- 自动 Attention 路径尚未把编译产物中的双 consumer-WG actor/order 还原到 Plan；当前
  公共入口完成结构与调度 contract，校准后的双-WG 数值验证仍使用显式审计事实；
- TileLang v0.1.12 在部分独立脚本退出时可能在 TVM FFI object 析构阶段崩溃；JSON
  已在崩溃前完整写出，但该上游问题仍需隔离处理。
