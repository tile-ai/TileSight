# 用户入口重构：阶段 0 实施 Checklist

本清单从 [`user-entry-compilation-calibration-plan-cn.md`](user-entry-compilation-calibration-plan-cn.md)
提取阶段 0 的可交付项。阶段 0 只冻结横切 contract 和建立测量基线，不实现 file loader、
自动 CUDA 编译或 calibration router。

> 2026-08-25 更新：Phase 0 的实现 gate 已完成。下列仍未勾选项分别依赖 Phase 6 CLI、
> Phase 7 corpus 统计或后续 GPU override 设计，不作为本轮 0–4 的完成声明。

## A. Schema

- [x] `StageStatus = complete | partial | skipped | failed`；
- [x] `StageResult` 包含 stage、status、coverage、diagnostics、duration 和 artifact hashes；
- [x] `AdapterProfileReport.overall_status` 可由各 stage 确定性计算；
- [x] `KernelEntry` 分开 factory args、specialization 和 optional PrimFunc name；
- [x] `ResolvedPrimFunc` 保存入口/参数/PrimFunc structural hashes；
- [x] `CompilationArtifact` 不包含 runtime module 或临时路径；
- [x] `CalibrationManifest`/entry 同时具备稳定 ID 与 content digest；
- [x] 全部新增对象能 JSON round-trip。

## B. Diagnostic

- [x] code 使用稳定名称，例如 `ENTRY_SYMBOL_NOT_FOUND`；
- [x] category 覆盖 user/environment/compilation/unsupported/internal；
- [x] 每条 diagnostic 绑定 stage，并可选提供 suggestion；
- [ ] Python 和 CLI 对同一错误产生同一 code；
- [x] `KeyboardInterrupt` 不被转换；
- [x] strict fallback 不会吞掉 internal invariant failure。

## C. Provenance

- [x] 入口 file/function/args/specialization/hash；
- [x] TileLang/TVM/CUDA/TileSight/adapter version 与 commit；
- [x] compile target、source hash、binary hash；
- [x] calibration pack/manifest/entry digest；
- [ ] GPUProfile 默认值及用户 override；
- [x] timestamp/duration 与各 stage artifact link；
- [x] 不复制或覆盖 Plan 内已有 `FactSource`。

## D. Cache contract

- [x] target 在计算 key 前规范化；
- [x] 默认 target 与显式同值 target 命中同一 key；
- [x] key 包含 PrimFunc、TileLang、TVM、CUDA toolkit 和 compile options identity；
- [x] driver version 暂不进入 cubin compile key；若以后采用 PTX driver JIT，另建 key；
- [x] cache miss/hit/corrupt 都有 diagnostic/metric；
- [x] content hash 不匹配时拒绝复用。

## E. 性能与阶段依赖

- [x] 为 entry、semantic、compile、physical、calibration、lowering、model 分别计时；
- [x] 记录 cold/warm cache，避免混成一个平均值；
- [ ] 输出 p50/p95/p99 所需原始样本，不先承诺固定阈值；
- [x] 固化 `0 -> 1 -> 2 -> 3 -> 4b -> 5 -> 6 -> 7` 依赖；
- [x] 允许 `4a pack manifest/loader` 与 1–3 并行，但不提前冻结 execution key。

## F. Compatibility 与文档

- [x] v0.2.x 旧 PrimFunc 入口产生清晰 deprecation warning；
- [x] warning 指向 `profile_primfunc` 和高层 `profile`；
- [x] removal version 明确为 v0.3.0；
- [ ] 建立 migration guide 占位；
- [ ] 建立 quickstart/troubleshooting/API reference 占位；
- [ ] 当前 examples/experiments 的入口使用清单完成。

## 阶段 0 Exit Gate

只有满足以下条件才进入 EntryLoader 实现：

1. schema 和 diagnostic round-trip/golden tests 通过；
2. `overall_status` 的 complete/partial/failed 组合表无歧义；
3. provenance 没有把 model estimate 写成 program/physical fact；
4. cache key 的显式/默认 target 等价测试通过；
5. 计时 instrumentation 对现有三个 vertical slice 不改变模型结果；
6. 阶段 1–7 的输入/输出依赖已经写成可测试的 API contract。
