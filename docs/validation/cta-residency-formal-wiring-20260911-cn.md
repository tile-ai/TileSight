# 源层 CTA 驻留正式接线与限定验证

> 后续变更：用户已批准对源层预期 WGMMA 路径采用 1 CTA/SM 假设，见 [后续策略与验证 (frozen history)](https://aisw.aigcic.com/aisw/infra/kt-tilelang/kt-tilesight/-/blob/5fe53208f260e3da1734a34519745f552832474b/docs/validation/h200-wgmma-residency-policy-20260911-cn.md)。本文数值保留为修改前历史记录，不代表当前实验分支采用值。

2026-09-11。实验目录 `tilesight-for-tilelang-cta-dependency-experiment`，分支 `experiment/cta-dependency-composition`，基线 `2357b769`。保留前轮已审 GELU operation-local CSE，不改主目录、refactor 副本或官方 TileSight；未 commit/push。

## 本轮实现

`source_launch_residency` 是共同容量入口。`native.py` 的普通有限区域、互斥 whole-kernel scenario、递归周期/有限区域、静态复合周期入口，以及 `source_pipeline_grid.py` 的已调度 CTA 汇总桥，均将同一源估计传给官方 `resource_bound`。正式入口无需覆盖 `model_native`、CSE 或驻留参数。

容量只读取 Python/TIR 的 launch、shared/dynamic_shared/barrier 声明、已有 H200 threads/warps/blocks 容量与官方 `configurable_smem_capacity`。shared 预算为声明总和加每 CTA 1024 B 固定保留；即使声明为零，也保存该保留量。Sum 的 32768 B 声明因此成为 33792 B 分配假设，228 KiB 容量给出 6；代码没有引用 NCU 观测值。

`resource_bound` 直接消费源容量，包括 6、16 等超过 4 的值；本轮没有启用 constructive。4 是官方构造式调度规模限制，不是硬件 occupancy 上限。源估计忽略未知寄存器限制，不声称是实际 occupancy。

现有 `source_pipeline` evidence 容器复用于各静态 grid 路径，保留：

- `source_residency.source_capacity_ctas_per_sm` 与 `modeled_ctas_per_sm`；
- threads/warps/blocks/shared 各容量及 `limiting_resources`；
- 声明量、固定保留、最大 carveout、声明计一次的 staging 和不推断 lifetime reuse 的假设；
- `analysis_method`、per-CTA/per-SM resource scope、tail 复用名义 service 的政策；
- `grid_summaries` 中官方实际 grid 与 provenance，包括 configured/effective residency、实际 multi-CTA policy、full/tail 上下文及空间 scope。

旧的 “one resident CTA per H200 SM” 正式报告假设已替换。`_model_persistent_class` 的 1 仍是内部单 work-unit 计时合同，后续 persistent assignment composer 已要求物理 CTA 数不超过 SM 数；它没有被当作静态 grid 的统一 occupancy，也没有把其 class 工作重复乘除驻留数。本轮不扩展该专门 assignment composer 到超额物理 CTA。

## 数值与守恒

新入口 `tools/check_source_residency_regression.py` 调用官方 TileOps builder 的 `get_tir` 或已有示例 builder，再调用正式 `profile_source_primfunc`。只把 `JITImpl.compile` 替换成抛错保护，未覆盖模型/CSE/驻留入口，未运行 GPU。GELU/ReLU 对比冻结 TIR SHA；Sum 同时严格比较冻结 TIR 文本与 SHA。前四例旧版本也在独立进程用相同重放脚本运行；其余四例复用前轮归档中的历史 before/after。

| 案例（既定配置） | 旧正式入口 µs | 新正式入口 µs | 源容量/提交 CTA 每 SM | 主限制 |
|---|---:|---:|---:|---|
| GELU BF16，67108864，128 threads × 16 | 122.637101 | 71.231390 | 16 / 16 | threads/warps |
| ReLU FP16，67108864，128 threads × 8 | 75.012902 | 71.096252 | 16 / 16 | threads/warps |
| Sum FP16，8192×8192 | 43.820607 | 36.621410 | 6 / 6 | shared |
| Sum FP16，16384×8192 | 86.271821 | 72.098400 | 6 / 6 | shared |
| GEMM 示例，8192³，128×128×64，stages=3 | 2615.295347 | 1555.028838 | 3 / 3 | shared |
| softcap Attention 示例，B1/H16/S8192 | 1176.696156 | 605.833437 | 6 / 6 | shared |
| elementwise+reduction 示例，128×128，单 CTA | 2.941681 | 2.941681 | 16 / 16 | threads/warps |
| GQA Dense WS，B1/H16/Hkv4/D64/S8192 | 339.491146 | 339.491146 | 2 / 2 | shared |

这不是“全部时间不变”的回归：GEMM 与 Attention 原有限 grid 固定 1 已被去除，时间确实变化。GQA 原来就走容量估计的周期汇总桥，加入固定保留后容量仍为 2，因此本例时间不变。单 CTA 即使提交容量 16，官方 underfilled 上下文仍只消费一个 work unit，没有把 completion 除以 16。

两项大变化可以直接核对官方返回值：GEMM 每 CTA completion 仍为 81.727980 µs，3 CTA 组为 145.783954 µs，10 个完整波加 136 个尾部 CTA 的 97.189302 µs，合计 1555.028838 µs。Attention 每 CTA completion 仍为 73.543510 µs，6 CTA 组为 227.187539 µs，2 个完整波加 464 个尾部 CTA 的 151.458359 µs，合计 605.833437 µs。这些是官方 `max(CTA completion, residency × 各资源 service)` 的非构造资源下界组合，不是将 CTA completion 整体除以驻留数；源容量假设可能偏乐观，不能把降幅当实际加速或精度通过。

独立审查还按保存的 RegionIR 中 `trip_count=128` 递归累计原 phase service：GEMM 最大资源为 L1.5，48.59465119924753 µs/CTA；Attention 最大资源为 SFU，37.86458979708501 µs/CTA。分别乘 3/6 得到上述完整组耗时，尾波有效驻留 2/4 亦精确复现尾时；用同一 CTA completion 和旧 1 CTA grid 则重现旧总时间。该检查支持变化来自官方资源 bound，未发现额外 SM/CTA 缩放或工作消失；不证明这个源容量下的调度可达。

八例的正式 `phase_timings` 全部与旧记录相同，含 latency、每资源 service、offset 和 phase/occurrence 身份。GELU/ReLU/两组 Sum 的完整 `SourceWorkProjection`（含计数、执行域和 CSE 映射）逐项相同。其余四个历史示例未归档完整 raw workload，不能扩大为该层的字节相等证明。

跨进程重建产生不同的 `stable_id`，所以 `bundle_digest` 不同；DAG assessment 除该 digest 外一致，semantic summary 的阶段/依赖等数量一致。比较工具明确保留这个差异，不将 assessment 比较描述为完整 raw DAG 字节相等。

固定 CTA 保留量仅影响容量，不加入访存 workload。官方成本、缓存命中、带宽模型及默认 0.9 参数均未修改。新增合同测试用相同 per-CTA Timing 比较 1/6 CTA，检查单 CTA、underfilled、完整多波和尾波、资源 service 总量、超过 4 的官方 bound 和实际 provenance；不把 completion 全除以 CTA 数。

原 CUPTI 仅用于事后比较：GELU 84.623 µs，新结果低约 15.83%；Sum 34.304 / 65.183 µs，新结果高约 6.76% / 10.61%。没有新测 CUPTI 或调系数，不能宣称全部达到 10%。这里不拿其他配置的 GEMM/Attention/ReLU CUPTI 混作同例基线。

## 验证记录与证据

- 本地限定合同集：64 passed、9 skipped；跳过是本地可选 TileLang/TVM 条件，不计通过。
- 183 八例 source-only 正式重放全部 complete；`audit_source_residency_results.py` 的逐例比较通过。
- 183 本轮核心合同集：72 passed、1 skipped（`tests-core.log`）；本地相同集合为上述 64/9。
- 扩展远端集合首跑 86 passed、4 failed、1 skipped。三项来自精简传输包漏带历史 ledger/experiment fixture，补齐后 ledger 两项通过。排除已确认的旧 GEMM 断言后复验为 88 passed、1 failed、1 skipped、1 deselected，另有 19 subtests 通过（`tests-final.log`），并非全绿。
- 旧 GEMM workload 断言仅预期 tensor，实际还有既有 CUDA FP16 写回 16384；旧实验源码独立进程同样失败（`baseline-test.log`）。补依赖后 persistent Attention 旧 fixture 到达已存在的 `async_projection_pending / nonuniform_source_pipeline_quantity:axis:0008.extent` 边界；旧源码相同输入亦复现（`baseline-persistent-test.log`）。两者都不是本轮驻留接线产生的问题，未改 expected，也未为了它们扩展成本/同步模型；本轮正式 GQA Dense WS 案例已 complete。
- [独立审查](cta-residency-formal-independent-review-20260911-cn.md)完成，无未解决的实现阻断；独立本地复跑 64 passed、9 skipped，独立复算上述 GEMM/Attention service 与 grid。接受本轮接线和限定回归，不把扩展集合的历史失败隐藏成全部通过。

证据目录：`artifacts/cta-residency-20260911/`；远端独立目录 `/home/ang.gao/cta-residency-formal-20260911-mNTVhq/`。只读复用历史目录 `/home/ang.gao/cta-expression-probe-20260911-H8ofg6/`，没有覆盖它。正式新证据为 `formal.json`、`baseline.json`、`comparison.json`、运行与测试日志；历史 reference 与原 CUPTI 仍保留各自身份。

归档：`docs/manifests/cta-residency-formal-wiring-20260911.tar.gz`，包含上述证据、重放源码包、最终实现快照、校验值与设计/独立审查记录。原表达式实验和 r2 归档保持不变。

## 限制与 open questions

资源 bound 不是已经构造出的多 CTA 执行。当前 tail 仍复用名义 per-SM memory service，缺少按波重定价；因此时间更接近测量不能证明 tail 模型精确。shared staging/lifetime/carveout 仍为已公开的源层假设，寄存器和 lowering allocation reuse 未知。上述限制不通过按 kernel 家族分类、读编译产物或新的拟合项解决。

独立代码审查已完成，结论为限定接受且无未解决实现阻断，详见[完整独立记录](cta-residency-formal-independent-review-20260911-cn.md)。不表示真实 occupancy、可达调度、全仓精度或全部扩展测试已通过。
