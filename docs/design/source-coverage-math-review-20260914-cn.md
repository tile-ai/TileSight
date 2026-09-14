# 基础数学调用独立设计审阅

结论：**DESIGN PASS**。可按 [基础数学调用补齐方案](source-coverage-math-20260914-cn.md) 与本次确认的接口细化实施。本结论不代表22个测例已经恢复完整时间；完成后仍按计划核对正式入口与官方绑定，并独立审阅代码。

审阅基线 `039d86a`，分支 `fix/source-coverage-math-20260914`，工作目录 `tilesight-for-tilelang-legacy-cleanup-20260914`。本次仅新增此文档，未修改生产代码。

## 范围和事实

数学范围为22个测例，分别涉及精确 extern `__fdividef`、`tl.max_nan/min_nan`、`tirx.copysign/round/fmod`、`tl.__log`、`tirx.log1p`。审阅者读取了本地冻结 TIR、builder 恢复脚本与官方 throughput 固定副本；原样保留的 Pow 展开中确实同时出现 copysign、round、fmod，不能额外计一个整项 pow。

真实 `Call.op.name` 和22/22原始 TIR SHA 一致的重建结论复用主会话的只读 probe：

`/home/ang.gao/codex_runs/tileops-full-101-20260911-Hk7Av5/history-cleanup-integrated-i3BZFH/math-probe.jsonl`

本审阅未声称再次执行22个 builder 或远端 probe。打印为 `T.__log`、`T.max_nan` 的调用实际 identity 为 `tl.__log`、`tl.max_nan`，实现须以真实 Call identity 为准。

shuffle 的跨 lane 值关系以及两个依赖问题不属于这22项；保持各自的设计和验收范围。

## 接口与单一规则来源

现有 `CallSurface` 已有 `semantic_opcode`、`effect_set`、`operation_category`、`result_semantics_id` 等字段，允许由一张小型规则表生成注册项。规则表可以同时保存 operator/callee、参数数量、输入/结果 dtype、语义身份、类别和成本近似说明；无需另写注册名单或另一份 opcode→category 映射。

当前提取器的表达式处理、`_record_call`、Evaluate 路径会各自解析 CallSurface。三处必须共享同一签名判断，避免表达式为 unknown 而 Call 事实仍为 exact。限定 FP32 的规则不扩大到其他 dtype；NaN min/max 仅额外接受原计划的同型 FP16/BF16。错参数、错结果 dtype、未知 extern 均保持 unknown/opaque。

当前 `_expression_histogram` 先将下划线替换成点，再按 SFU 子串分类。因此新规则必须优先按原始唯一 semantic opcode 查询类别，并让该唯一 opcode 沿 Work signature 到官方 `op_class` 保持一致，之后才允许旧规则继续处理其他操作。`copysign` 含 `cos`，是必须使用显式类别的实际反例。

既有 `build_compute_expression_graph` 的纯调用复用键保留 opcode、dtype 和有序 operand 关系，并检查 exact Call effects。沿用此入口可保持操作内去重和定义归属，无需修改依赖顺序或扩大复用范围。

## 语义与成本解释

- NaN min/max 保留独立身份和传播语义，使用 compare/CUDA 类别不意味着改写为普通 min/max。
- log1p 保留独立身份，不能以 `log(1+x)` 数值替代；源 builder 已展开的 `tl.__log(1+x)` 则按其实际调用树计数，两者不混同。
- copysign、round、fmod 分别保留复制符号、舍入与浮点余数身份。类别只是当前 workload 的成本投影，不是新的数值求值器；未知数值若影响工作量，继续走现有明确输入或失败协议。
- 官方 `48e4158` 的 `resolve_throughput` 常规分支按 engine/dtype 使用 `arch.*` 容量；`op_class` 仅保留操作身份，不提供每种新函数的专用耗时。`bind_work_throughputs` 使用 issue-equivalent 数量除以该容量。因此一调用一 issue-equivalent 的方案可以实施，但必须报告为沿用现有架构吞吐近似，不能写成精确微指令数量或各函数专用校准。现有通用 pointwise 的 FLOPs 字段约定也不构成本轮新函数物理浮点指令数的证明。
- `ScalarWorkSpec.attrs` 的内容不会自动出现在本仓库 `ThroughputBindingEvidence.provenance`。主会话已确认显式把近似说明传入 Work、官方 attrs 和输出 binding provenance；这落实了计划要求。SFU 的 `dtype_agnostic_sfu`、BF16 的已声明 dtype alias 仍保留，禁止新增 explicit capacity 或比例系数。

## 实施后验收

沿用原计划即可：每条规则的合法签名与错误签名、独立 opcode 和 JSON 往返；真实 TIR→语义→Work→官方 binding 的 count/category/dtype/engine/容量来源；22个冻结原配置的完整时间与剩余缺口逐项报告；collective、访问范围、表达式复用和计数的定向回归及既有代表配置比较。

需要区分新增注册导致的全局 catalog 摘要变化与 Work、结构、时间的实际变化。通过条件是原身份输入取得可追溯结果，并保留拒绝反例；恢复完整时间本身不代表误差门槛达标。上述设计已覆盖本轮必要边界，无需先扩展全部旧 SFU 分类或跨 lane 模型。
