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

最简 CLI：

```bash
tilesight-tilelang profile examples/official_gemm_kernel.py:build_kernel \
  --gpu h200 \
  --factory-args @examples/configs/gemm-h200-shape.json \
  --specialization @examples/configs/gemm-h200-schedule.json \
  --device 0
```

CLI 只是下面 Python API 的短生命周期 worker 入口。`--format json` 的 stdout 只包含完整
`AdapterProfileReport`；用户代码和外部库日志不会混入。默认 `capacity` 模式会明确显示
exact/mixed/capacity/unresolved fidelity；`--fallback-policy strict` 在 cost 缺失时返回 partial，
不会填伪 timing。退出码、错误边界、迁移和排障见
[CLI 使用指南](docs/cli-user-guide-cn.md)。

```python
from tilesight_for_tilelang import profile

report = profile(
    file="kernels/gemm.py",
    function="build_kernel",
    factory_args={"m": 128, "n": 16896, "k": 1024},
    specialization={
        "block_M": 128,
        "block_N": 128,
        "block_K": 32,
        "num_stages": 3,
        "thread_num": 128,
    },
    prim_func="kernel",  # 仅 IRModule 含多个 PrimFunc 时必填
    gpu="h200",
    device=0,
    cache_dir=".tilesight-cache",
)

assert report.outcome.status in {"complete", "incomplete"}
```

高层入口只加载用户点名的 `file:function`，不会扫描文件猜 kernel。`factory_args` 只传给
Python factory，`specialization` 只传给 `get_tir`。多 PrimFunc 必须用 `prim_func` 指定
GlobalVar；单 PrimFunc 的隐式选择会记录在 provenance。

另有两层 API：`profile_tilelang_kernel(kernel, gpu=...)` 接收已有 TileLang kernel 对象，
`profile_primfunc(prim_func, ...)` 是显式的低层入口。v0.2.x 仍兼容旧的
`profile_tilelang_kernel(PrimFunc, ...)`，但会发出 v0.3.0 removal warning。

默认行为是 semantic analysis + 内部 TileLang CUDA 编译 + generated-CUDA physical
extraction + capacity fallback modeling。`ir_only=True` 明确跳过编译；
`fallback_policy="strict"` 在 calibration 尚未绑定到全部 workload timing component 时返回
incomplete，不会偷偷使用 capacity。H200 v2 calibration pack 已能自动加载并进行 exact
key matching；可扩展 workload component registry、calibration binding、component-level
cost composition 和 TileSight backend registry 已进入公共路径。每个 phase 的匹配状态、
evidence、payload digest 与 facts digest 都保留在审计输出中。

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
event。Phase 6 权威回归在 183 的 TileLang、TileSight 与锁频 H200 环境中为 118/118 通过；
隔离 venv 的 wheel 安装 gate 同时验证 console entry、真实 GEMM 和 v2 calibration pack 的
`sys.prefix/share` 发现。

## 文档

- [Graph-first adapter v1 实施 contract](docs/graph-first-adapter-design-cn.md)
- [架构、工作流程、组件职责与接口边界](docs/architecture-workflow-cn.md)
- [Adapter v1 交付状态](docs/adapter-v1-delivery-status-cn.md)
- [用户入口、自动编译与 Calibration Registry 实施计划](docs/user-entry-compilation-calibration-plan-cn.md)
- [阶段 0–4 实现与 Claude 审计交接](docs/phase0-4-implementation-audit-cn.md)
- [Phase 5 实现与数值 gate 审计](docs/phase5-implementation-audit-cn.md)
- [CLI 使用、迁移与排障](docs/cli-user-guide-cn.md)
- [Phase 6 CLI 与 vertical regression 设计](docs/phase6-cli-and-vertical-regression-design-cn.md)
- [Phase 6 实现与 Claude 审计交接](docs/phase6-implementation-audit-cn.md)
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
- report serializer 不再调用会 deepcopy TVM FFI leaf 的 `dataclasses.asdict`；真实 H200
  report 已验证可完整 JSON 序列化并正常退出。其他直接持有 TVM runtime object 的独立
  上游脚本若仍出现析构问题，应在进程边界隔离，不能把 runtime object 放入 report。
