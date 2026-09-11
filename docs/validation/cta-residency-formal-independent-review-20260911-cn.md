# CTA 驻留正式接线独立审查

2026-09-11。对象为 `experiment/cta-dependency-composition`、HEAD `2357b7691f130e8fe62515c1b67d3db6470d9521` 之上的驻留接线改动。由独立审查代理完成；只新增本报告，未修改实现、主工作目录、refactor 或官方 TileSight，未 commit/push，未运行 GPU、编译器或读取 CUDA/PTX/SASS/binary 产物。

结论：在本轮限定范围内未发现未解决的实现阻断，可以接受源层容量估计接入正式 `resource_bound` grid 组合。GEMM/Attention 的明显时间下降可从不变的单 CTA 完成时间和资源 service 解释，没有发现额外 SM/CTA 缩放或工作量消失。该结论不证明多 CTA 调度可达性、真实 occupancy 或全仓精度。

## 接线与官方合同

已阅读设计文档、前轮表达式独立审查、正式接线记录，检查 `native.py`、`source_pipeline_grid.py` 相对 HEAD 的差异，以及新增合同测试、重放和结果比较脚本。前轮 CSE 属于已有已审改动，未将它与本轮 grid 变化混为一项。

- 普通有限区域、互斥 whole-kernel scenario、递归有限/周期区域、静态周期构造以及已调度 CTA 汇总桥，均使用 `source_launch_residency`；launch residency 与 `NativeModelOptions.resident_ctas_per_sm` 一致，策略为 `resource_bound`。没有把容量无条件截到 4。
- 容量按源 launch 的 threads/warps/blocks 和 shared/dynamic_shared/barrier 声明计算。每 CTA 增加 1024 B 固定保留，零声明也保留该项。Sum 的 32768 B 声明变为 33792 B 分配假设，官方 228 KiB shared 容量得到 6。该固定保留没有加入访存工作量。
- 记录包含 source capacity、modeled residency、各容量限制、limiting resources、声明/保留/staging/lifetime/carveout 假设、service scope 和 tail policy；每个官方结果另保留实际 configured/effective residency、policy、grid 与 wave context。单 CTA 示例配置容量 16，但官方 effective residency 为 1，完成时间没有除以 16。
- `_model_persistent_class` 保留 singleton work-grid/physical-grid 和 resident 1；其调用侧仍拒绝 `physical_cta_count > arch.sm_count`。这里是 class work-unit 计时与后续 assignment 组合的已有专用合同，不是遗漏修改的普通静态 grid occupancy。

只读核对官方 `TileSight_author/tilesight/tilesight_new_api/native_executor.py`：`_resident_group_bound` 使用 `max(CTA completion, max_resource_service × residency)`，没有 4 CTA 上限；4 的限制位于构造式 scheduler。官方 grid 按 `SM数 × residency` 分解 full wave，再按 tail 实际工作数计算有效驻留数；没有把 CTA completion 整体除以 residency。本轮没有启用 constructive。

成本 scope 也一致：现有 `operation_costs.py` 将官方整机吞吐成本按 `SM数 / 默认max_util` 转为 per-SM service；`memory_costs.py` 调用官方 `make_op_group`，官方 `overlap_analysis.py` 已包含相同 SM 与默认 0.9 换算。本轮差异没有修改这些成本适配，也未在新 grid 接线处再做一次 SM 缩放。

## GEMM/Attention 的独立数值复算

除核对官方返回值外，本审查从 `formal.json` 保存的 region 树递归遍历，沿 `trip_count=128` 累计各 phase 的每资源 service。该累计保留全部循环工作；CTA completion 使用官方既有周期/依赖结果，不能替换成所有 phase latency 的串行总和。

| 项目 | GEMM | softcap Attention |
|---|---:|---:|
| grid CTA 数 | 4096 | 2048 |
| SM 数 / 提交 residency | 132 / 3 | 132 / 6 |
| 不变的单 CTA completion µs | 81.727979594 | 73.543509758 |
| 递归累计的主资源 | L1.5 | SFU |
| 主资源 service µs/CTA | 48.594651199 | 37.864589797 |
| full group µs | 145.783953598 | 227.187538783 |
| full waves | 10 | 2 |
| tail CTA 数 / 有效 residency | 136 / 2 | 464 / 4 |
| tail µs | 97.189302398 | 151.458359188 |
| 新总时间 µs | 1555.028838376 | 605.833436753 |

递归累计 service 经官方 bound 公式后，group、tail 和总时间均以 `rel_tol=1e-12` 复算相等。用同一个单 CTA completion 改回 resident 1，分别乘 `ceil(4096/132)=32` 与 `ceil(2048/132)=16`，精确重现历史 2615.295347008 / 1176.696156122 µs。降幅来自驻留组允许不同 CTA 隐藏单 CTA 中资源未持续占用的时间；保留的每资源工作并未减少。这是资源下界组合的变化，不是已经证明的可达加速。

## 证据与验证范围

独立本地运行，`TILESIGHT_SOURCE_ROOT=../TileSight_author`、`CUDA_VISIBLE_DEVICES=''`：

```text
python -m pytest tests/test_source_residency_grid.py tests/test_source_pipeline_cost_entry.py tests/test_source_pipeline_contracts.py tests/test_compute_expression_graph.py tests/test_semantic_values.py -q
64 passed, 9 skipped in 4.64s
```

跳过项来自本地可选 TileLang/TVM 条件，不计为通过。新增 grid 合同测试覆盖 1/6 CTA 配置、单 CTA、underfilled、完整多波及 tail，检查不变 per-CTA service、工作数分解和实际 provenance；容量 6 没有被截断。

独立只读解析 `formal.json`、`baseline.json`、`historical-regression.json`：八例均 complete，逐项比较的全部 phase Timing 相等；GELU/ReLU/两组 Sum 的完整 workload 与 TIR SHA 相等。八例 semantic summary 及排除 bundle digest 的 DAG assessment 相等，八例 bundle digest 均不同。后四例历史记录没有完整 raw workload，不能据此宣称它们的 raw workload/raw DAG 字节相等。本审查没有覆盖原 `comparison.json`。

重放脚本经审查确实调用正式 `profile_source_primfunc`，没有覆盖 native/CSE/residency。它只用 `JITImpl.compile` 抛错保护，不应将这个局部保护解释成所有可能编译 API 的全局监控。本次未独立重新执行八例完整 source-profile 或昂贵 GQA，八例结论结合脚本审查与保存结果比较，不冒充新的 GPU 测量。

远端日志独立读取结果为：核心 `72 passed, 1 skipped`；扩展 `88 passed, 1 failed, 1 skipped, 1 deselected`，另有 19 subtests passed。扩展集合不是全绿。`baseline-test.log` 记录旧 GEMM tensor-only 断言在旧适配器也失败；`baseline-persistent-test.log` 记录旧 persistent Attention fixture 同样到达 `async_projection_pending / nonuniform_source_pipeline_quantity:axis:0008.extent`。这些是已披露的旧边界证据，本审查未重新执行其远端旧版本测试，也未要求为本轮接线扩大实现范围。

## 非阻断限制

源 shared 声明求和、最大 carveout、声明计一次且不推断 lowering stage/lifetime reuse，仍是公开假设；寄存器限制未知。tail 静态 Timing 仍复用名义 per-SM service，官方 wave context 没有使其自动重新定价。`resource_bound` 不构造具体跨 CTA 执行。这些限制已在正式证据中呈现，不因时间更接近 CUPTI 而消失，也不构成引入案例系数、读取编译产物或继续扩大本轮任务的依据。

接受范围是本次正式容量接线与上述限定回归；不接受将其表述为全仓测试全绿、GELU/Sum 全部达到 10% 精度，或已实现可达的硬件多 CTA 调度。
