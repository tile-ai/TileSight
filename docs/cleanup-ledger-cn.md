# 待统一清理项

本文件是验证过程中累计的 issue ledger，不是当前执行顺序。Phase 7 前的分类、删除边界、验证 gate
以 [`pre-phase7-repository-cleanup-plan-cn.md`](pre-phase7-repository-cleanup-plan-cn.md) 为准。任何整理
commit 都不得同时改变模型公式、graph dependency、calibration 数值或报告 schema 语义。

## Phase 6 CLI 与 vertical gate

- **已处理：** controller 与 worker 已独立成纯入口组件；controller 不导入 TileLang、TileSight 或
  adapter 分析层，AST gate 防止边界回退。
- **已处理：** `report.json` 是唯一成功数据通道；corrupt/truncated report、report+failure 双产物、
  artifact log 不可写和 1 MiB 最终文件上界均有 contract test。
- **已处理：** cost coverage 已改为 unique-phase/cross-wave fidelity；exact/capacity 跨 context 差异
  归为 mixed，不再掩盖 tail fallback。
- **已处理：** Phase 6 已独立冻结为 `a77fef3`；文档导航、experiment inventory 和 tracked-artifact
  provenance 在后续独立 cleanup commit 中维护。

## Attention 验证轮

- `experiments/analyze_tilelang_softcap_attention_plan.py` 当前同时包含 kernel
  specimen、IR/physical 审计、TileSight 调用和 CUPTI capture。闭环后拆成共享
  kernel definition、纯分析入口、纯测量入口。
- `synthetic_contract` phase-cost 分支已经从 Attention 主分析入口删除；统一审计时确认
  archive/旧 artifact 中的同名结果不会被 README 或正式报告引用。
- `artifacts/attention-cupti-formal` 的单点 formal 记录将并入 size sweep；重复产物
  在结果核对后删除。
- 远端 `attention-cupti-smoke` 仅用于验证 capture range；formal sweep 完成后删除或
  只保留一份最小 provenance。
- TileLang v0.1.12 在脚本输出完成后可能于 `TVMFFIObjectDecRef` 退出段错误。
  runner 中的容错仅是实验基础设施 workaround，不应进入 adapter/model library。
- `.cache/tilesight-author` 是只读上游源码审计副本，不能提交进项目。
- `artifacts/attention-size-sweep` 当前包含五个尺寸的完整 `.nsys-rep`、生成 CUDA、
  临时 cubin/SASS 与汇总。验证闭环后只保留可复核所需的最小 CUPTI 结果、模型输入和
  provenance；手工重编译产生的 cubin/SASS 属于诊断临时文件。
- `artifacts/attention-bound-sweep` 是 roofline fallback 的五点趋势诊断，不是校准后
  正式预测；后续生成 primitive-calibrated sweep 后应归档或替换，避免两套结果混用。

## Adapter v1 交付审计新增项

- **已处理：** `experiments/model_gemm_wave_scan.py` 是无调用方的 legacy GEMM wave
  诊断脚本，已删除；v1 不再暴露旧 whole-GEMM 入口。
- **已处理：** `experiments/compose_tileops_prefill_dag_grid.py` 的 JSON key 已从旧的
  `achievable_best` 改为 `model_optimistic_best`，避免把求解器最优解误写成物理可达。
- `GemmModelInput.raster_axis="legacy"` 与 `gemm_input.py` 仍服务 general-GEMM cost
  adapter；在该 adapter 完成 primitive-cost 迁移前不能直接删除，但必须保持在可选
  cost-binding boundary，不能回到公共 Plan。
- `EventDependencyPlan.lag_s`、`StateCarryPlan.lag_s` 和
  `PipelineBufferPlan.minimum_residence_s` 是 new API 早期兼容字段。v1 validator 已禁止
  非零 timing 进入 Plan；下一次 schema major bump 直接移除这些字段。
- `profile_official_gemm_new_api.py` 的 `--dynamic-smem-bytes` 仍是实验 runner 输入。
  公共 API 已允许缺省；最终应由 binary/runtime metadata extractor 填充，不将 CLI
  数值当作 semantic fact。

## Phase 5 统一事实与 component 架构审计

- **已处理：** Phase 5 新增的临时 GEMM 报告比对目录已删除，没有进入工作树；正式 gate
  只保留最小 JSON artifact 和可重跑脚本。
- **已确认保留：** `model_gemm_analysis_bundle`、`gemm_input.py`、
  `bind_general_gemm_analysis_plan` 不在公共默认 component 路径上，但仍有两个显式 GEMM
  实验 runner 调用，用作历史数值比较和高级入口；当前不是死代码。
- **已确认保留：** Attention primitive calibration、直接 TileSight DAG runner 与新增 adapter
  generic-DAG gate 职责不同：前者生成/复现 measurement 与参考 DAG，后者验证统一 facts 和
  backend bridge，不应为了文件数量而合并。
- **已处理：** README、架构文档和实施计划中“Phase 5 尚未实现”的旧状态均已更新；新的
  审计入口为 `phase5-implementation-audit-cn.md`。
