# 中心契约设计

“中心”指每种语义只有一个权威定义与 codec，允许多个按领域拆分的文件，禁止下游重定义近似同名结构。生产迁移优先搬现有类型；S2 新 study 类型仅验证边界，不能作为另一份生产事实。

| 契约 | 内容与唯一来源 | 谁生产/消费 |
|---|---|---|
| KernelIdentity / Provenance | factory/source digest、PrimFunc digest、specialization、输入值证据 digest、adapter/TileLang/TileSight revision；kernel_id 只用于展示 | frontend/runtime / 全部 |
| SemanticMapping | surface/operator/callee/version、operand roles、effects/opcode、handler symbol；表项 ID、catalog digest | model catalog / extractor；report 只展示 ID |
| SemanticFacts | KernelPlan 树、operations/buffers/access/expressions/definitions、control/domains/source spans 与 unresolved 状态 | model semantics / queries/graph |
| PhaseGraph | actors、phase→fact 引用、依赖种类、carry distance、regions/pipeline buffers；finite instance 另用 instance→phase 引用 | graph builder / backend/report |
| ModelInput | identity、bundle/graph digest、事实/数量引用、work、模型设备参数、timing/resource 及选择政策；实际 TileSight 对象私有 | model lowering / backend |
| ModelResult | schema_version、identity、target、status/diagnostics、assumptions、latency(metric/unit/scope/value)、phase/resource timing、selection/scenario、input/graph/catalog/backend provenance | backend result adapter / report/tools |
| RuntimeRequest（预留） | identity、case/capture ID、输入 artifact 引用、device、requested timing scope、warmup/repeat/capture config | tools / future runtime |
| RuntimeResult（预留） | status(not_run/complete/failed/unsupported)、identity、环境(设备/时钟/软件)、timing scope、CUPTI方法、原始样本及 session IDs、launch 数/相关性证据、统计方法、artifact refs、失败原因 | future runtime 或显式历史捕获 adapter / report/tools |
| ReportDocument | schema_version、input digests、总体状态、表单/表格、timeline、诊断、原始 evidence refs；每个 cell 对应结果字段 | report adapters / HTML/CSV |

现有 source-profile/v1 的字段和 seconds 单位首先原样保留；新增统一结果使用独立版本，显式 adapter，不把新 envelope 假装成旧格式。schema 模块声明版本，codec 完成 encode/decode/类型和引用校验，consumers 不散落版本常量。unknown/partial/failed/not_run 与 null 保持区别；结果中的模型预测与真实测量必须区分 producer/kind。

只允许基本 JSON 数据跨进程/文件：活 TVM PrimFunc、SourceDAG.quantity_context、backend schedule 对象保留在 model 内，通过 artifact 引用或原有分析 bundle 编码传出。语义表达式和变量仍由原 ID 关联，无法恢复数据时明确要求重新捕获，不按名字补事实。

注册算法位于 model：先加载一份版本化 catalog，再向注入的 Registry 注册 handler；重复 key 报错，freeze 后不可变，输出排序 snapshot/digest。schema 仅描述 registration 数据，不 import 函数、执行装饰器或在 import 时自动发现插件。registry 不按 kernel 类/名字选择模型。catalog/inventory 生成覆盖清单，不拥有第二份 callee→effect 规则。

runtime 比较规则也只有一份定义（contracts/comparison.py 的结构/单位/范围规范，report 或 tools 做确定性匹配）：同一 canonical identity、相同计时范围（kernel_body 与含 launch 的 wall time 不混用）、设备模型配置可对齐、样本质量满足明确政策才算 relative_error = (model - measured) / measured。measured<=0、not_run、不匹配或缺证据时比较值为 null 并给原因；绝不据模型结果生成“实测”。runtime 未实施阶段统一表格可展示 model 行和 runtime not_run 行。

已有实验采集合同来自 `tools/tileops_cupti_validation.py`：trace 为 canonical 样本集合，summary 只核验身份和计数；单 kernel 身份与实例数必须匹配，`seal_identity_payload` 提供摘要。迁移保留这些事实，不从 nsys 舍入后的 summary 重新创造样本。批次清单冻结代码revision、case参数（当前主线8K+规则）、输入证据、模型输出与capture session关联；重复session不能充数，缺模型时间不能填零。

## Call 语义权威与派生闭包

| canonical row 字段 | 现有唯一来源 | 派生与对账 |
|---|---|---|
| surface_id/operator/external_callee/schema_version/effect_set/semantic_opcode/semantic_kind/work_kind/operation_category/result_semantics_id/synchronization_protocol | semantic_callees.CallSurface及其_SURFACES | 原值机械搬迁，surface_id和(operator,callee,version)均唯一 |
| matcher/context/version | call_match_catalog.CALL_MATCH_CONTEXT_PAYLOADS | 通过surface_id引用，无独立effects/work；原上下文version/digest保留 |
| descriptor_id/disposition/matching及result/histogram projector binding | call_semantics._surface_descriptor/_descriptor | 默认运行时从canonical row+context派生；外部快照允许denormalized但必须含catalog digest且逐字段reconcile |
| handler call_identity/implementation_symbol | semantic_handler_registry真实注册表 | 只绑定行为，不复制effects/work；surface→handler链接按真实身份映射明确列出，允许不需要专用handler的surface显式标注generic |
| 旧decoder name/handler | decoder_registry/tilelang_decoder | legacy独立空间，不能提升为正式semantic权威；按source可达性和M0白名单退役 |
| capability/hardening/test/provider证据 | maintenance catalog (`catalog/tilelang`, inventory) | 只引用semantic catalog的surface_id/digest；语义效果不能由覆盖元数据倒推 |

M0冻结至少一个具备surface、context、descriptor、handler链接的fixture；M2 closure gate遍历所有启用surface：唯一key/ID、descriptor复制字段与surface一致、context引用闭合、专用handler或明确generic disposition、maintenance evidence或明确unsupported缺口均可确定性检查。重复、未声明缺失、悬空引用或字段漂移失败；显式unsupported项可保留，不把当前未覆盖能力伪装已支持。descriptor快照的catalog digest不匹配直接拒绝。该gate验证semantic catalog与maintenance catalog的关联，不合并两者职责。

具体派生不能简单比较所有原字段相等：`_descriptor` 对 CallSurface 中为空的 work/category/result 字段通过 `_category_for_effects` 填默认值；该函数是唯一派生规则，版本化后保留在model semantics，gate应比较其派生结果。明确给出的surface值必须保持；effect_set/operator/callee则直接核对。matcher/projector的ID与version常量来自call_semantics，match_context表仅拥有实际accepted payload，不能误把matcher实现版本归给context表。

operand roles 当前没有一个完整的CallSurface列可直接搬：真实参数角色由semantic_extractor中的具体handler解码，call_match_catalog保存的是观察到的argument_fact_roles上下文。迁移需从被启用handler的角色合同提取版本化role-policy并以surface_id引用；context仍为匹配证据，不能当权威operand定义。此项属于M2，S2不宣称已自动完成角色数据化。

contracts validation只验证数据的类型/枚举/单位/有限数值/唯一ID/引用/无环/内部一致性。需要重新运行phase/region/periodic/actor/branch/access/dependency/state/hint projector的校验属于model后置条件；model聚合入口调用两层，contracts禁止反向import。report/tools统一调用`report.comparison`实现可比性join与relative_error，contracts/comparison只定义输入/输出/政策，禁止双方各写一份计算。

版本政策：同一主版本可增加带缺省语义的可选字段；字段删除/改单位/改语义或 required 字段新增提升主版本。codec 拒绝未知主版本，报告保留无法映射字段的原始证据；迁移只支持明确列出的版本。bundle 的稳定 ID/digest 算法迁移期间不改，若算法确需变化单独版本化并记录 old/new digest。
