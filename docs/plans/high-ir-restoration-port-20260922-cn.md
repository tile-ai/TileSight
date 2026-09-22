# 高级 IR 恢复：历史盘点、最小移植与覆盖计划

日期：2026-09-22。状态：待独立设计审阅，未实施。
工作区 `tilesight-high-coverage-20260922`，分支 `feat/high-ir-coverage-20260922`；冻结 cc51c9f（产品 bd19a9e）。遵守 `parallel-ir-coverage-freeze-20260922-cn.md`。主会话负责公共路由/身份/报告，本任务不另加 evidence_mode 或 auto 策略。

## 1. 历史成果与取舍

只读核查 `tilesight-progressive-ir-20260921` HEAD ce30cbd 及停止的 `tilesight-middle-ir-recovery-20260922`，未修改其文件。

| 来源 | 已验证事实 | 本次用途 |
|---|---|---|
| 413cf9b，显式 source_only | S1 独立 CODE/EVIDENCE PASS；独立 source snapshot、目标来源、高层准备及 runtime 排除 | 主要代码来源，逐文件最小迁移，不整提交 cherry-pick |
| 0cb57c8，恢复证据 | 原240成功ID/输入逐项相同，240/240 complete，240项 latency 与原参考完全相同 | 恢复验收基准，不冒充当前 bd19a9e 已跑通 |
| ce30cbd 内 S4 | CODE PASS，但最终全套与272扫描未闭合；中断时177 complete，仍有未完成项 | 不迁入 progressive 层级、copy overlay、默认路由；只参考后续 snapshot 原始JSON检查 |
| S5 多 launch | 仅 DESIGN PASS，未实施 | 不作为已有能力；需要覆盖扩张时另列有界设计 |
| 9dd8b13 model-only guard | 独立 CODE PASS 的工具侧禁止意外 JIT/codegen/GPU 调用 | 请求复用独立guard及测试保障验证；不迁入旧工具的证据模式路由 |
| 停止的 recovery dirty 树 | 仅限定 DESIGN PASS，未见独立 CODE PASS | 参考 module/root/raw snapshot 校验；不迁入其错误分类、公共模式和自动回退实现 |

历史正式账表：旧树 `docs/validation/progressive-ir-l0-recovery-20260921.{csv,json}`；实现/审阅 `progressive-ir-l0-entry-review-20260921-cn.md`。原272参考摘要为 `250dcf70d95f18b4ced0c03296bdf154770b84fcc3eca89bb11924238d5bb643`，240账表摘要 `ff25b7b6ee5aeef5053a2881b89f75457de10a3803360457d83036b7b574d583`。

历史240运行初轮有39项部署Git元数据错误，保留失败后正式重试39项通过；不是人工改状态。S1新增四项中有高层容量估计失败，不混入240。S4意外触发JIT的扫描中断也不称纯IR完成。本轮不重用历史成功状态替代重放。

## 2. 所有权与共享边界

本任务拥有：

- `model/frontend/high_ir.py`、`source_snapshot.py`，高层来源中央合同及高层测试。
- `model/input_preparation.py`：从当前 api 原样提取共同输入绑定，不改变输入语义。
- 最小共享增量：`SourceDAG.source_evidence`；normalization 的 FFI String→普通字符串；transfer 合同/查询标记 high-level 来源；device 执行验证的高层未关联观测拒绝。每个共享文件仅最小diff，与中间IR会话提前协调。

主会话拥有：`api.py` 调用接线、`preparation.py`/PreparedAnalysis、请求/analysis_path/routing、manifest/runtime/report/joint。此任务不编辑这些文件。高层来源与 source snapshot 是事实，不是另一份选路记录；公共路径selection以主会话中央合同为准。

### 共同输入接口

```python
prepare_source_inputs(
    source, prim_func, *, model_parameters,
    scalar_parameters=None, construction_parameters=False,
    runtime_arguments=(), input_values=None, progress=None,
) -> PreparedSourceInputs
```

内部 frozen 结果字段：`source_dag, original_source_dag, binding_context, value_analysis, parameters, buffer_shapes, input_values, binding_sources, model_parameters, explicit_scalar_parameters`。这里的 frozen 不承诺 TVM 对象深不可变，源对象完整性另校验。

原样提取当前 api 从 `original_source = source` 到输入/shape 校验、`prepare_source_values`、禁止绑定内部轴的部分；共同 JSON 参数规范化在此模块管理。无 capture、设备选择、请求注册、成本、runtime manifest。中间路径随后附 device selection 时，仍由原公共流程重绑定 quantity_context.model_digest；高层没有 device 的情况保持同一数量上下文。

## 3. 高层源快照与准备接口

```python
snapshot_source_ir(
    prim_func, *, target=None, builder=None,
    ir_module=None, prim_func_name=None,
) -> SourceIRSnapshot

prepare_high_ir_source(
    snapshot, *, kernel_id, specialization=None, source_ref=None,
) -> SourceDAG

validate_high_ir_source(source, snapshot) -> None
```

复用413cf9b的目标声明解析、冲突拒绝与默认H200来源，不查询GPU。单根module必须与选定PrimFunc一致，保留原root名称与module属性；多root未证明调用闭包时继续拒绝，不假装支持S5。

snapshot在lowering之前建立：保存原module JSON及校验后的**独立证据对象**，保留source script、raw module摘要及目标来源，verify核对活对象/文本/JSON/root。JSON对象只用于证据和高层语义遍历，不再作为TileLang compiler输入；原生对象可按S0d交lowering且发生原地修改，不能影响高层快照。高层仅运行已有纯语义Simplify，不运行目标lowering/codegen/JIT。

历史413cf9b快照仅保持live PrimFunc+script；ce30cbd增加raw JSON身份但未深隔离；停止的recovery增加module校验但仍持原对象。因此本次必须按当前S0d经验做证据对象隔离，不能照抄旧浅frozen实现就声称抵抗compiler mutation。真实Layout/同名轴/定义引用测试证明该证据对象足以供高层解析；若某种形式尚不支持，报错，不用JSON对象重新编译。

中央高层来源记录放 `contracts/source/high_ir.py`，保留source script/raw module SHA、目标及声明来源，明确 `analysis_layer=high-ir`、无编译证据采用。它不宣称整个auto尝试没有发生lowering，只说明**本高层准备分支**没有采用编译证据；尝试历史归主会话selection。

`prepare_high_ir_source` 复用当前 `build_source_dag`，添加来源，不改Work/依赖/成本。`validate_high_ir_source`核snapshot与来源一致、normalization原文摘要一致、无借入device selection/context与observed inputs；通用请求/绑定输入/quantity_context一致性由主会话公共validator负责，不循环import Prepared/API。

高层未关联模型通过既有 device 验证入口时明确拒绝 runtime feedback；来源进入同进程证据摘要。低层未登记/正常中间路径不得因新增可选字段改变原校验；默认无来源字段的旧摘要尽可能不变。

## 4. 访存来源与不迁入事项

复用已有 transfer transport/completion 选择，不改队列/同步语义。高层记录 basis 为 `high_level_ir_assumption`，不能标 middle 或 compiler确认；source没有编译selection，不能产生现有 compiler wait-publication policy。新来源字段进入同一合同的序列化/摘要，不新建另一套transfer查询。

不移植旧 evidence_mode/max_evidence_level、SourceEvidence链的L1–L5、copyoverlay、自动路由或新版manifest；不改官方TileSight DAG/native，不恢复旧定标成本。不将假定的高层shared容量冲突直接升级为“真实kernel非法”：只有配置/设备确证足够时才跳过，纯源估计不足仍记能力/证据缺口。

## 5. 实施顺序与验收

1. 主会话独立审阅本文，通过后仅实现快照/来源/共同输入及必要消费小增量。
2. 本地CPU合同测试：目标与module冲突、快照mutation、输入绑定等价、层级来源、无device反馈、旧中间wire/摘要不回退。无TileLang的skip不计实证。
3. 在183独立新目录部署，禁止覆盖共享/运行代码。真实get_tir测试禁止lowering/JIT/compiler/GPU，测试缺输入/显式输入与source_only历史负例；先四example完成官方DAG/native及结构/Work对账。此阶段可用内部准备函数+正式后端，不伪称公共路由已经完成。
4. 主会话统一入口接线后，同一冻结代码用原中央表跑一次全集，分别派生原240恢复账本与固定54覆盖账本，不重跑相交项；每case保存源/输入/代码/官方revision/阶段时间/状态。若尚未接线，先暂停全扫，避免另造工具公共入口。
5. 对未完成项按真实根因提出后续有界补充计划，每步独立review后修改。S5多launch等不能凭历史DESIGN PASS直接实施。四例与240数值变化必须解释到通用结构/Work/成本来源，不改expected掩盖。
6. 实现完成由另一独立session代码审阅；本任务不审自己的最终实现。主会话审公共路由身份；本任务可只读复审其不属于自己实现的部分。

用户最新边界：不修改kernel，不新增替代或补充case。确证kernel/配置非法则保留证据并跳过，跳过不是成功；缺输入、解析能力不足、未知错误不是kernel错误。旧54和全集分母分开，high成功不改写middle失败台账。不采NCU/CUPTI。

## 6. 待主会话确认的轻量接线

- 上述 `PreparedSourceInputs` 字段与快照/helper签名。
- 是否允许单独迁入已审9dd8b13的 `tools/tileops_cases/model_guard.py` 和测试；本任务只在隔离验证脚本调用，不改ncu/run的路径参数，公共工具接线留主会话。
- 该恢复设计不表示公共fallback草案R1–R3已通过；两边只通过明确接口交接，不相互借用未完成验收。

## 7. 实施进度

主会话已独立批准第 1–3 步；公共 fallback v0.2 的 R1–R3 也由本会话另行复审通过（仅公共设计，不是本实现自审）。
准备组件及最小共享改动已落地，产品文件冻结供另一独立代码审阅；验证见
`../validation/high-ir-restoration-port-validation-20260922-cn.md`。
独立 JSON 对象改变旧自由变量结构哈希生成的 stable_id，已单列身份边界，没有修改全仓算法或放宽正式校验。
全扫仍等待主会话统一入口，不新增替代测例。
