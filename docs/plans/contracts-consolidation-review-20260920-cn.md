# Contracts 重构计划独立设计审阅

日期：2026-09-20。审阅对象：`contracts-consolidation-20260920-cn.md` 初稿；源码基线 `95d0ab38980a1e486abeb60d3acd348198359cbd`。本审阅只读源码及 Git 历史，没有修改实现，也未运行完整测试。

最终结论：**DESIGN PASS**（2026-09-20 修订稿复审通过）。初审结论为 CHANGES REQUESTED，以下保留初审发现与关闭记录。整体职责划分、摘要协议、冻结上游版本和完整验收方向成立；无需增加通用 schema 框架或新的精细模型。

## 阻断项 R1：明确旧报告的完整摘要链及重编码规则

计划第 5 节目前说明了旧缓存摘要验证，但没有说明外层摘要和引用在规范化后如何继续成立。

源码证据：

- `contracts/cache/inputs.py:168` 的 `CacheTraversalSnapshot` 包含 `coordinate_bindings`；`contracts/results/memory.py:197` 的 `CacheTraversalProvenance` 没有该字段，`:291` 起手工重建缓存证据摘要。
- `contracts/results/validation.py:367` 的 `_decode_hierarchy` 手工构造公开对象；`:210` 起的通用 decoder 根据现行 dataclass 精确字段解码并执行构造校验。仅给字段加默认值不会自动建立旧格式读取能力。
- `contracts/results/performance.py:1343` 校验 `model_evidence_digest` 与 `report_digest`；`:1351` 起的 `_contract_payload` 递归包括全部 dataclass 字段。即使补入的是空绑定，外层摘要也会变化。
- `contracts/results/memory.py:709` 起按缓存摘要关联 findings；`contracts/results/performance.py:1330` 起核对 evidence inventory 与引用；`diagnosis.py:179` 使用缓存摘要同时作为 evidence ID 和 digest。迁移缓存摘要可能影响整条关联关系。
- `contracts/results/validation.py:725` 起还要求 numeric 与 model 中的 memory 相等，两个副本必须采用同一迁移路径。

请在方案中选择并写明一个具体策略：先完整验证旧 wire 的缓存摘要、模型摘要和引用，再统一迁移并重算受影响的摘要/引用；或通过显式版本化投影保留旧 wire 身份，而规范对象仅暴露补齐字段。两者均可，但必须明确原版本/原摘要来源信息存放位置、旧对象重新编码输出哪个版本，以及旧版本禁止携带非空新字段的规则。不能先重算摘要再判断旧输入是否可信，也不能跳过外层摘要校验。实现可保持为少量版本分支和纯函数。

S1 验收补上完整旧报告 fixture，而非只有独立缓存节点：旧报告读取→规范对象→编码→再次读取；分别篡改缓存内容、缓存摘要、外层模型摘要和引用，均应拒绝。无缓存报告也应保持兼容。新版本空/非空绑定必须严格解码。

S4 同步声明：由合法 schema 演进引起的缓存/模型/报告摘要及其引用变化，须逐字段记录并验证派生关系。第 6 节第 5 项当前只允许“新增字段或版本展示”的渲染差异，但报表已经展示 evidence digest，这个限制与字段补齐后摘要必然变化不一致。允许有证据的派生摘要变化，不允许忽略全部 digest。

## 阻断项 R2：历史 artifacts 恢复来源不能预设存在于 Git

计划将四份缺失 artifacts 称为“已删除”，并只给出从已知提交恢复的路线。当前仓库对以下四条路径执行 `git log --all -- <paths>` 无记录，`.gitignore` 也明确忽略 `artifacts/`：

- `artifacts/elementwise-reduce-tir.txt`
- `artifacts/elementwise-reduce-plan.json`
- `artifacts/softcap-attention-plan.json`
- `artifacts/softcap-attention.cu`

`tests/test_vnext_phase0_contracts.py:3689` 中，四者目前只参加路径存在性和 raw SHA256 校验；后续实际合同正反例校验来自已跟踪的 `generated/vnext-*.json`。因此不能直接推断它们曾被 Git 删除，也不能假设在提交中可以恢复。

请补充可执行分支：先确认是否存在已跟踪历史或既有归档/外部冻结资料；后者须按旧清单摘要核对来源与内容，才能作为历史 fixture 恢复。若无可信来源，记录“历史未跟踪输出、来源不可恢复”，明确四个 case 原本承担的有效覆盖及当前对应测试；已退出实现的纯历史产物可以退出现行清单，有效语义则由明确的当前合同测试承接。不得生成新文件却冒充历史原件，也不得为凑全绿直接删掉缺失记录。这里需要的是明确来源和覆盖，不要求恢复旧执行器。

## 已认可的设计与实施检查点

1. 缓存证据字段集中到 `contracts/cache`，公开名称通过同类型别名/薄入口兼容，符合现有 `test_refactor_contract_boundaries.py` 的依赖和对象身份约束。`MemoryTrafficReport` 包含派生放大率及未知 dirty attribution，内部 `MemoryTrafficEvidence` 是完整数值证据；应集中真正共享的字段和投影，不强行将不同语义的整体对象等同。
2. `content_digest` 已是确定性 JSON 摘要，`text_digest` 当前直接对 UTF-8 字节取 SHA256；新增文件内容协议而保持身份摘要函数语义不变，范围正确。重复键、非有限数、字符串内容、数组顺序、末尾换行和 raw/规范字节数都已有明确约束。历史清单迁移须保留逐文件来源证明，不覆盖原始证据。
3. `PeriodicEstimate` 定义于 `results/profile.py:30`，而该模块导入 `results/performance.py`；后者直接使用该类却未导入。计划已经正确要求明确归属及单向依赖，不能只加相互顶层导入。
4. S4 明确要求两平台完整 `tests/`、collection/skip 清单、Linux 核心依赖和实际代表用例，足以防止只修 19 项便结束。当前 `runtime/` 下未见独立测试目录，其测试在根目录 `tests/` 内；发布验证应覆盖 adapter 与 runtime 两个 wheel，因为两者都有独立 `pyproject.toml`。
5. 四个固定规模案例、同版本同参数精确数值比较、原始 runtime 观测不改、JSON/CSV/HTML/Perfetto 联合验收的要求正确。实施前冻结资料必须落实每个案例的输入路径、完整参数、调用入口、版本和原始结果摘要；如果基线的公开报告构造已失败，应单独冻结其已有合法数值/模型结果并记录该失败，不能用修复后产物反向生成“旧基线”。这属于 S0 的执行检查，不要求扩大模型范围。

## 复审与关闭记录

已完整复读修订计划，并核对职责清单 `contracts-responsibility-inventory-20260920-cn.md`。R1 已关闭：方案明确由 hierarchy 版本控制统一投影，v1 wire 严格维持旧字段及原 evidence/model/report 摘要链，v2 必须显式携带绑定，全部 wire 出口与摘要入口共享投影，完整旧报告 fixture 验证引用及重编码，不修改通用 `content_digest`。S4 已允许经逐字段登记、验证派生关系的摘要/引用变化，且旧报告仍保持原链。

R2 已关闭：方案不再假设 Git 中存在原件；可信归档必须经原摘要验证，无法恢复时提交用途与替代覆盖表供审阅，不伪造历史 fixture，也不静默删除有效覆盖。

设计现已可执行，结论为 **DESIGN PASS**。允许完成 S0 冻结后进入 S1–S4；本结论不代表实现或全套测试已验收。完整基线冻结、最终全套零失败、两个发布包验证、同版本数值和 runtime/联合结果比较仍须交付。审阅期间未修改实现。

## 用户追加清理要求后的范围复审

复审对象：计划新增 3.0 / S0.5 清理与测试评估边界，以及 `current-function-test-strategy-20260920-cn.md`。结论：**DESIGN PASS（清理优先的范围原则及测试评估策略）**。原有 S1 的 v1/v2 细节不构成必须实施的工作量；先根据真实交付用途决定保留范围。具体删除清单仍在 S0.5 逐项审阅，本次不授权未列明的整文件/整报告族删除。

审阅者已只读追踪 source/model、report、runtime/joint、扫描工具及 wheel 入口，具体证据与候选见 [清理候选与具体测试处置](contracts-exit-test-matrix-20260920-cn.md)。主要结论：

1. `contracts/cache` 的内部证据由正式 source memory cost 和 runtime/joint 消费，应保留并整理；旧公开 `CacheHierarchyReport` 没有现行模型生产构造，但公开离线报告入口及 `docs/reporting.md` 仍承诺读取。可以冻结最小 v1 读取边界，不能仅因缺生产者删读取，也无需为了修旧合成测试自动建设 v2。
2. 无调用的 `numeric_progress` 类型、扫描插件 `_numeric_summary/_renderer_probe`、core 中仅旧测试使用的影子报告类，以及只查历史文件存在性的四个 artifact 清单项，已提出具体退役候选。旧诊断全族、公开 facade、runtime v1、R0/R1 工具仍有各自消费者或公开范围，须按候选清单的边界处理，不能一刀切。
3. 测试责任矩阵以主 session 的现有功能测试策略为唯一清单。只保护已退出功能的用例允许无替代退役；真实功能仍有监测价值的场景才需要承接。不要求逐历史格式迁移，不以保留旧测试数为目标。当前 schema 的完整性/环/引用、内部缓存数值、source/joint 报告及身份摘要仍需保留关键正反例。
4. catalog 静态身份检查必须区分真实的 handler/投影绑定监测与历史名称快照。当前 graph.resolve 仍消费依赖、周期等 projector，因此这类声明闭环有价值；修正 canonical 模块身份/调用识别即可，不为旧 facade 拼写重建框架，也不删除 required IDs 隐藏当前漏报告。
5. 仅在 S0.5 决定保留的文件清单上实施摘要迁移；已退役历史清单没有必要为跨平台通过而新增协议和版本兼容。原 `content_digest/text_digest/byte_digest` 身份含义不变，仍为明确边界。
6. S4 全仓通过以独立审定的有效支持范围为准，附实际 test/node 退出与场景映射。183 archive 基线的 46 个失败不能直接判为产品缺陷；Git 身份/属性/跟踪测试在 checkout 中运行，wheel/archive 在无 `.git` 环境验证其自身交付合同。不能以测试载体错误作为退役理由。

文档落地检查：将 `test_refactor_runtime_contracts` 从正式 joint 覆盖中分出为旧 CUPTI v1 兼容测试；具体公共读取承诺引用 `docs/reporting.md`。更新 S0.5 清单后再决定是否需要原 S1 v2、S2 两清单迁移，不预先为旧路径扩建兼容。审阅仍未修改实现或执行删除。

## 第一批精确清理复审

审阅对象：`contracts-cleanup-batch1-20260920-cn.md` 八项清单及其补充的 probe 测试 ID。结论：**DESIGN PASS**。已重新搜索生产、工具、测试和 fixture 生成器引用；允许按该八项精确范围实施，未扩大到公开旧报告族、正式缓存、runtime 或 R0/R1 工具退出。

复审发现并已由计划补齐：`_renderer_probe` 并非全仓只有定义，它有 `tests/test_report_renderers.py::ReportRendererTest::test_tileops_probe_exercises_both_product_renderers` 这一旧测试调用，但无生产调用。该测试随 probe 退出，同文件公开渲染器测试保留。此前清理候选文档已更正这一事实。

core 影子类只由所列两个 user-entry 测试构造；现行根包及 public_contracts 导出的是 results/profile 中另一个类，删除影子类不应改成签名不同的 alias。十二份 1.23–1.34 快照引用局限于 Phase0 混合清单测试和生成器，参数化拒绝可替代；参数应改变实际语义树的 `schema_version`，保留 1.22 的独立语义诊断和其余九份有效/不同负例。当前 bundle decode、facts_digest 篡改及原诊断必须继续执行。

后续旧缓存边界也合理：公共纯数据基类拥有五个旧遍历字段和共同校验；内部 Snapshot 扩展 `coordinate_bindings`，旧 Provenance 复用公共部分，公开 wire 和旧 evidence/model/report 摘要不引入扩展字段。此处不需要 v2 生产路径。实现检查须保证公开 source 值域不被缩小、旧 wire 拒绝未知 bindings、非空内部 Snapshot 不经隐式降级丢证据、正式内部数据/摘要及 source 输出保持。旧合成报告应使用明确旧字段证据投影生成摘要，不混用含新字段的内部摘要来伪装旧报告。

后续实现复审关注精确删除集合、剩余活跃引用、测试数量与场景映射，以及定向回归。183 的 archive/Git 载体和不同 TileOps checkout 模块污染属于测试环境归因，不能据此削弱身份检查或把 46 项全部当作产品缺陷。

## 第一批实现初审与十份 fixture 刷新补充

已核对第一批八项实际 diff，删除及测试收敛范围与审定清单一致；尚未给最终 CODE PASS。原 manifest 的 raw hash 失败遮住了其后的现行 codec 场景：保留 fixture 是 1.35，现行合同已为 1.36。

受控 fixture 刷新结论：**DESIGN PASS**。审阅者拦截现有生成器 `_write`，仅在内存生成十份 payload，与磁盘原件递归逐字段比较；确认除下列内容之外无变化：

- physical_overlay / resolved_schedule / semantic 的 schema_version 从 1.35 到 1.36；1.22 反例的 semantic 版本保留 1.22。
- 新增 `semantic.variable_definitions=[]`。
- 新增 `semantic.expressions[0].definition_id=null`。
- 上述变化派生的 facts_digest。

有效 decode 和全部九个原诊断反例在内存生成数据上验证通过，场景、操作和依赖未变。因此可用现有生成器刷新这十份固定样例，不修改 decoder、不弱化断言，也无需保留不能代表当前格式的 1.35 正例。

新增参数版本测试有一个须修复的问题：直接改 JSON 的 semantic.schema_version 却沿用旧 facts_digest，会先触发摘要不一致，无法到达 SCHEMA_MISMATCH。审阅者已复现该失败。应将已解码有效 bundle 的 semantic 版本通过 dataclass replace 变异，再用既有底层 `_encode` 生成自洽摘要的非法版本样例（与旧 fixture 生成器一致）；独立保留原始 JSON 篡改的 facts_digest 拒绝测试。该做法对 1.23/1.34/1.35/999.0 的版本拒绝已只读验证通过。第一批最终验收须等待刷新、该参数测试修复及定向结果。

## 第一批最终代码复审

结论：**CODE PASS（仅第一批八项清理及批准的十份 fixture 刷新）**。不包含同期 S1 共享类型、S3 修复或最终全仓验收。

审阅确认：

- 实际删除集合与八项清单一致；core 仅移除影子报告类，正式公开报告导出保留；插件 source hook 保留，仅删除两项无生产调用的 helper。
- 三项专属旧测试按清单退役；原混合 Phase0 测试拆成两个有效责任测试，九个既有诊断、有效 decode 和原 JSON facts_digest 篡改断言全部保留。
- 版本参数测试已用 `replace + _encode`，对 1.23/1.34/1.35/999.0 检查 SCHEMA_MISMATCH，不再被无关摘要失败遮住。
- 审阅者逐文件比较磁盘十份 fixture、当前生成器内存输出与基线 `95d0ab3`：磁盘与生成器一致；相对基线仅发生已批准的六类字段变化（1.22 负例为五类），无操作、依赖或场景变化。
- 活跃 Python 源码搜索未发现已删 progress、probe、十二份旧版本快照或旧 manifest 的遗留引用；新 README 解释用途和退役原因。

主 session 报告该批定向为 44 passed / 4 subtests。审阅者另外独立执行 user-entry 与 `Phase0SerializedFixtureTest`，结果为 6 passed / 4 subtests。此次代码复审无未关闭阻断项；完整模型、runtime/joint、wheel 和全仓回归仍按总计划执行。

## Pointwise 元数据声明同步的独立设计审阅

结论：**DESIGN PASS**，仅允许 `tilelang.pointwise.cuda.v1` 与 `tilelang.pointwise.cuda_sfu.v1` 的 `accepted_attrs` 增加 `tl.work.expression_reuse_policy`、`tl.work.expression_reuse_map`、`tl.work.expression_reuse_assumption`。

证据：`model/lowering/work.py:1112` 已产生这三项证据，`:1790` 附入 pointwise Work；`components.py:145` 拒绝 accepted_attrs 以外的字段，当前两个 descriptor 的声明未同步。该 descriptor 仍被 `model/semantics/resolution.py:69` 的 maintenance impact、`calibration_contract_for_component` 和 `tools/summarize_work_facet_gate.py:113` 消费，不是仅为旧测试复活一个已退出模块。`registry.select` 并非当前 source operation_costs 的主执行入口，本变更不应描述为正式成本算法修复。

实施边界：保留原 required_attrs、required_attr_values、calibration_key_attrs、资源和数值计算。当前 `pointwise_attrs` 同时赋给 required/accepted，不能直接扩充该共用元组使三个元数据突然变为必需。验证真实 interpreter 输出在 CUDA/SFU 两类均被接受，三项元数据不改变校准 key，未声明属性仍拒绝。只同步这三项，不顺带扩大其他元数据接受域。

S1 当前采用共享公共字段基类、内部 Snapshot 扩展 coordinate_bindings、旧公开 Provenance 复用公共类，并由显式 legacy 投影拒绝非空绑定；方向与此前冻结 v1、不建 v2 的批准一致。这里只确认方向，待其最终测试后独立代码审阅。

## S1 独立代码审阅

结论：**CODE PASS（S1 共享缓存字段、冻结 v1 投影与 PeriodicEstimate 归属修复）**。审阅范围为 cache/shared.py、inputs.py、legacy.py，results/memory.py、timing.py、profile.py、performance.py、validation.py，以及 test_memory_analysis_contracts.py；不包含同期其他修复或全仓最终验收。

共享字段只有一处定义，内部 Snapshot 的 coordinate_bindings 仍存在并进入其既有 content_digest；旧公开 Provenance 是共享五字段类型的别名，保留原 source 值域和校验。模型假设保留两端不同的数值/输入归一化校验，不把内部完整证据与用户报告强行等同。新增代码为两个小型数据定义和一个显式 v1 投影，没有引入 schema 注册框架。

审阅者从 `95d0ab3:contracts/results/memory.py` 的 AST 提取原 evidence_payload 表达式，与当前公开对象和空绑定内部证据的投影逐字段比较，结果完全相同；摘要为 `204f5a110df2efd7863430148ec6c0349980d1acbf3d001d545969cf5be4f5af`。直接调用新 helper 对两个不同非空 coordinate_bindings 均拒绝，内部 asdict/content_digest 仍包含坐标字段。通用摘要函数、正式 source memory 成本消费和内部 evidence 定义未修改。

旧 v1 decoder 新增遍历对象精确字段检查，空/非空 coordinate_bindings 都不能混入冻结 wire；未知 evidence schema 明确拒绝。合法旧字段的报告、模型及证据摘要计算不改变。该收紧拒绝的是新字段伪装旧格式，不是对旧合法数据静默降级。

PeriodicEstimate 迁至 results/timing.py 后，profile/performance 单向导入同一个类；审阅者比较新旧 class AST 完全一致，并验证旧公开导入仍指向同一对象。纯合同导入/依赖检查通过，无模型/GPU 依赖和循环导入问题。

验证：主 session 报告相关 46 passed / 11 subtests；审阅者独立执行 memory analysis 与 contract boundaries 为 **27 passed / 4 subtests**，另执行上述旧投影、非空坐标拒绝和 timing AST/身份检查通过。首次独立命令未指定 PYTHONPATH 时误导入本机其他安装版本，指定当前工作树 src 后通过；这是运行环境记录，不作为产品缺陷或弱化检查依据。本次无未关闭阻断项。

## S3 独立代码审阅

结论：**CODE PASS（仅 S3 接口及声明同步）**。不包含第二批测试整理或最终全仓验收。

- source pipeline 的非均匀 CTA 分支与两种 periodic folding capability gap 改为专用 ValueError 子类；原触发条件、异常文字和 fallback 算法保持。捕获按类型/枚举 reason 路由，不再按普通 ValueError 文本决定继续估算。测试包括专用异常改变文字仍路由、同文字普通异常仍传播，未放宽数值拒绝条件。
- bundle 校验先完成 semantic 结构检查，非法结构不进入依赖有效表达式图的 query；合法结构调用原 graph completeness 主体。identity、topology、separation 检查仍存在，不以“避免崩溃”为由将非法 bundle 标为 valid。原环和坏引用负例独立运行通过。
- catalog scanner 将已声明 projector 的真实 callable module/qualname 映射回既有 component ID，旧声明与 required IDs 均保留。未将漏报变成忽略规则；当前别名映射没有不同 component 争用同一 canonical callable 的情况，真实源码扫描通过。
- 两个 pointwise descriptor 仅增加获批的三项 reuse 元数据 accepted_attrs。required_attrs、required_attr_values、校准 key、资源及成本公式未变。真实 add/exp interpreter 正例覆盖 CUDA/SFU；元数据变化不改 key，未知 attr 仍 unsupported。原 stub 补 buffers 与 stage2 当前诊断文字同步均在原责任范围。

审阅者独立执行异常路由、真实 nested-coordinate gap、PointwiseAddressProjectionContractTest 和 SymbolProjectorInventoryTest，结果 **14 passed / 9 subtests**；另执行原 expression graph 环/类型与坏 access predicate 引用场景，结果 **2 passed**。本次未重跑全仓，无未关闭阻断项。

## 第二批测试维护的限定设计审阅

审阅对象：[第二批调查](contracts-test-triage-20260920-cn.md)。结论：**DESIGN PASS，仅限以下四组测试载体/故障注入维护**。该文对历史快照替换的总体建议不是本次实施批准；R0/R1、stage3/4 数值及 persistent 分类仍未决。

1. 三项 Git 属性/历史 AST/固定 NCU 字节检查保留，不删断言。主 session 已报告在 183 真实 Git checkout 重验三项全部通过（6.99s）；不再把 archive 的 Git 失败记为产品缺陷，也不因此改变 wheel/archive 合同。
2. `test_pinned_tileops_parameter_identity_and_uncompiled_runtime_abi` 的三个 case 每项独立子进程。保留 mhc-pre 参数位置 `{5,6,7,11,12}`、两个 decode `{3:8192}`、逐表达式求值和移除自动输出后的 ABI 位置断言。子进程须使用当前源码/固定 fixtures，传回失败退出码与诊断；不得清理异源 sys.modules、修改 prepare_imports 或弱化路径身份。已有异源导入拒绝反例保留，并用 anchor 后运行这些案例的顺序验证隔离有效。
3. stage1/phase1 的 handler 与 RNG 故障注入改用当前 registry。源码 `extract.py` 明确区分已注册 surface 的 generic 路径、surface/handler 均缺失的 opaque 路径、handler 抛错；测试应分别覆盖三者，不恢复“缺 handler 必 opaque”的旧假设。可对 `catalog/surfaces.py` 的 `_BY_KEY` 作作用域隔离快照并仅撤销目标项，测试后恢复。保留真实提取的 buffer/buffer_region fact 引用闭包、partial/opaque 和原对应诊断；RNG 撤销 `tl.rng_init`/`tl.rng_rand_float` surface 后必须实际执行嵌套表达式提取，不能只测 registry lookup。
4. 三个 source capability 测试的失效探针更新。只读核对确认已删除的不仅是 compiler，physical_overlay、physical_extractor、device 和 lowering.costs 旧模块也不存在。移除这些退役符号专属 patch，保留现行 `JITImpl.compile`，在实际存在且可能被调用的 TileLang lower/设备访问边界设置禁止调用探针；不得用 `create=True` 制造不监测任何真实调用的假探针。`source_profile` 是 `model.api` alias，其中 `model_source_composite` 仍存在，相关禁止调用监测继续保留。现行正式入口、native 路径与有效 timing 断言必须执行；后续旧 persistent_grid/class_timings 失败不得在本授权下改 expected。

暂不批准：65536/131072 对 16384/32768 的工作量预期替换、CUDA conversion 数量归因未证实前修改 compute bindings 预期、旧 attention persistent 结构断言退役，以及 R0/R1 历史快照替换。R0/R1 仍需给出能通过真实 revision/source/row-count/lineage 闭包的具体小 fixture 或明确退出旧命令的方案，不能通过放宽 validator 得到小样例。所有数值争议须在同版本、同参数正式 source 路径和独立手算上归因后另审。

本批准不涉及产品代码修改；维护完成后需提交精确 diff 和有效正反例结果，再给 CODE PASS。

## R0/R1 完整流程退出的补充设计审阅

审阅对象：第二批台账更新后的第 4、6 节。结论：**DESIGN PASS（仅精确列出的 R0/R1 历史流程退出）**。此结论替代上一节对“保留旧 CLI、改造小 fixture”方案的暂不批准；方案已改为闭合退出无现行消费的旧流程，不再要求为旧协议制造 231 行或小型替代实现。

审阅者独立搜索八个工具名、六份 manifest 路径、协议名称及 Python 导入，核对 README、docs/tools.md、pyproject.toml 和现行 suite/provider 实现。动态消费者局限于拟退出集合及 R1 文件最后两项测试；其余命中为历史环境文件 hash、baseline 清单或 stagef 来源 label。现行 source/model/runtime/joint、固定 suite 和公开 wheel 入口未发现这些旧工具/发布物的消费者。docs/tools.md 对既有批次桥接的保留说明不等于这条一次性发布流程永久支持，但实施时须明确写出退休范围，避免留下模糊承诺。

允许删除第 6.1 节的 **15 个完整文件**（八工具、六 manifest、R0 测试文件），并仅从 R1 测试文件删除两项冻结观测/重建测试及其专属 import/常量。按台账对应退出 33 个基线 collected nodes，不是只删除失败项。保留前 17 个 provider 合同；审阅者已独立运行，结果 **17 passed / 2 deselected**。不能扩大到同名相近的 source-only/scan/CUPTI 插件、正式 provider/facade、现行 bridge、八份 Stage7 源资料或旧合法报告读取。

第 6.3 节当前功能承接可实现且范围适当：`core.identity` 已直接包含 case、snapshot 内容/commit、adapter revision、工具字节与 TIR 摘要；可用临时工具根和冻结 revision 测试变化与 mapping 顺序稳定性。`verify_snapshot` 已独立检查文件集和字节，适合 1–2 文件的临时正例后删/加/改单因素反例。`load_suite` 的重复 case 与 snapshot identity 检查、`fresh_process` 的非空输出拒绝和 batch 的 exist_ok=False 均有真实当前入口，不需要改产品 validator。新增测试必须先有可通过的最小有效资料，再分别引入目标故障；输出保护须断言原标记字节不变且未启动执行，不只断言任意异常。

旧 R0 receipt、parent/child promotion、重复发布相同内容与 hardlink 并发语义随流程退休，不映射成当前没有的功能。历史环境 hash/来源 label 保留原记录，不伪造重新冻结；退休文档指向 Git 历史和现行 suite 即可。新测试收集数量另记，完成后再独立 CODE review。此批准不覆盖 stage3/4 数值、persistent 分类或全仓最终验收。

## R0/R1 退出代码复审

结论：**CODE PASS（R0/R1 精确退出及当前 suite 完整性测试）**。核对实际删除集合与第 6.1 节一致；R1 文件只删末两测试及专属导入/路径常量，前 17 项没有改写。docs/tools.md 明确退休与恢复方式，并保留正式桥接说明。对 src/tools/tests 活跃 Python 搜索八工具及六 manifest 名称无遗留引用。

新增 test_tileops_suite_integrity.py 的临时单文件资料先通过真实 load_suite；14 个节点覆盖快照缺/增/改字节、六类身份输入、映射顺序稳定、重复 case/快照 mismatch、两种输出防覆盖。异常断言针对相应边界；非空输出案例核对原字节及文件集不变、未执行 worker。无产品 validator 变更，也没有重建 R0 协议。独立运行新文件与保留 R1 文件，**31 passed**；实施者相关范围报告 **74 passed**。旧退出 33、新增 14、净 -19 的记录合理。本结论不包含并行测试维护或全仓验收。

## Source capability 的 comparison-only 合同补充

结论：**DESIGN PASS（只改测试，不改 model.api）**。此前要求对 `model_source_composite` 保留禁止调用断言不符合当前实现，应纠正。源码在 native 计算后无条件调用 composite，捕获其第三方异常并生成 comparison.unavailable；profile status 由 semantic/native 决定，主 results.kernel_body_latency 取 native 选中结果。此分支可调用且可失败，不能用 assert_not_called 作为 source-only 合同。

保留 composite side_effect 模拟比较失败，改为确认被调用、unsupported 及原因；新增同一合法输入下比较分支成功/失败对照，证明 native、periodic、execution plan 和主结果一致。可对比较分支使用小型确定性投影 stub，但不能 stub 掉被保护的主数据流。JITImpl.compile、TileLang lower 和实际 CUDA 访问探针继续 assert_not_called。已将该批准直接通知实施者。旧 persistent 成功断言不在此次批准范围。

## wheel 现行打包一致性设计审阅

审阅对象：[wheel 验证脚本方案](contracts-wheel-check-update-20260920-cn.md)。结论：**DESIGN PASS**。审阅者独立使用保存的 95d0ab3 源码副本和五份冻结输入运行报告 view：五份 payload 摘要均与旧 oracle 一致，complete view 为 `7794f96e039e11203a80e391ccb7fdd70405adf86555c85a40797377d57b887f`，旧 oracle 为 `8acd2354f7b73fbccb36bb30cc722948df447b72c2a9d3abfcc5013c7b37d4f9`。因此并非仅候选产生呈现字节差异；现行 report boundary 测试已明确保留数据/确定性/数值来源而不锁旧呈现。

允许仅修改 wheel 工具及其测试：本次构建源码副本独立进程生成参考，隔离安装 wheel 独立进程逐项比较 payload/view/HTML/全部 CSV 摘要与完整表集合，不硬编码旧 51。两侧必须核验并记录模块来源，安装侧不得回落到源码、editable checkout 或 tests；保留五份冻结输入 hash 与已有后端缺席、纯导入、alias、distribution/README、CLI、旧 CUPTI not_run 等全部合同。新增篡改参考摘要及缺失/额外表集合拒绝测试，避免比较器变成只查交集。

不得更新历史 oracle 或模型 expected；该对照证明包装与构建源码一致，不证明模型正确性或重构前后无退化，后两者保留独立测试和同版本结果比较。实施后再 CODE review。

附：主 session 已确认旧 attention 回放实际 TileOps revision 与 manifest 不同，original TIR hash 亦不等；实际 checkout 缺少 manifest 的历史对象。现有同名 anchor 的 unsupported 结果不能据此改写原冻结成功合同。先解决输入归属再审定该批测试，当前仍未批准 persistent/工作量 expected 变更。

## 第二批四个测试文件代码复审

结论：**CODE PASS（仅批准的测试维护代码，不等于该组或全仓全绿）**。范围为 test_scalar_parameter_identity.py、test_dag_lowering_stage1_semantics.py、test_vnext_phase1_semantic.py、test_tilesight_h200_capability_contract.py。

独立 AST 比较确认原固定参数/逐表达式求值/移除输出 ABI 断言逐语句移入子进程 helper，未改变内容；当前 src/runtime/src/repo 路径明确，失败退出码与 stdout/stderr 回传。registry 故障注入先完成 builtin 注册再做作用域快照，避免首次提取注册被 patch.dict 恢复丢弃；generic、真正缺 surface/handler、handler 抛错分开测试，buffer 引用闭包保留。小型无 GPU RNG PrimFunc 的随机调用确实嵌套于加法，明确要求 rng_rand_float opaque 及未知表达式效果诊断。

source capability 使用真实 JIT compile、TileLang lower 和 CUDA 初始化/设备探针，无 create=True；即便产品捕获探针异常，退出正常上下文时仍检查调用数。comparison 独立失败注入并检查实际调用及 unavailable 原因；成功 stub 仅替换比较投影，同一真实 GEMM 的完整 native/periodic payload、execution plan 和主 latency 与失败路径相等。旧 persistent status/结构成功预期未改。

独立 Windows 选集为 **24 passed / 10 环境 skipped**；读取 183 实施证据 XML 确认为 **10 passed / 1 failed、无 skipped**，唯一失败仍为旧 persistent 成功预期；反顺序 registry 验证为 **3 passed**。上述 CODE PASS 只表示维护实现符合批准边界，不关闭旧 anchor 输入/数量证明争议，也不代表最终验收通过。

## wheel 工具代码复审

结论：**CODE PASS（tools/refactor/check_wheel.py 与 test_refactor_wheel_check.py）**。冻结输入仍逐份对照未修改的历史 oracle payload 摘要；只有陈旧的呈现摘要和 51 表常数退出打包判据。源码参考从本次构建目录 s/src 显式导入，在独立 -I 进程校验所有 package 模块来源与纯导入边界；wheel 侧使用新 venv 的另一解释器、-I、清理后的环境，并排除 s 路径、核验所有 report 与兼容模块均来自安装前缀。现有 distribution/README/CLI/backend 缺席/not_run 检查保留。

比较函数先要求报告集合、每报告 CSV 表集合相等，再比较包含 payload/view/HTML/CSV 的完整字典，不只检查交集。render_reports 另核对实际 CSV 集合与 view.tables 相符、导出的 report.json 等于输入。负例实际篡改四类摘要、两侧增/删表、缺报告和冻结输入，均应拒绝；没有自动更新 oracle 或“以失败结果生成 expected”的回写。

审阅者独立执行 wheel 工具与 report boundary 测试：**14 passed**。独立读取 `tilesight-preview-validation-20260920/m6-rma7j0ki/result.json` 和 `source-reference.json`：完整运行 status=pass，五份报告完整摘要字典完全一致、**71 张 CSV**；源码 origins 全在 s/src，安装 report/canonical origins 全在 venv，两次 -I probe 使用不同解释器且退出 0，CLI 失败用例仍为 `[2,2]`。这是核验既有完整运行证据，审阅者未重复新建 venv。

验收边界更新：主 session 后续找回真 TileOps 95ba 并复现与 manifest 完全相等的 TIR hash，但 pinned stage3/4 仍报告 14 failed / 26 passed / 24 subtests，正式 profile 仍 projection_unsupported。输入版本错配已被证实，却不是全部失败原因。上述 wheel 和局部 CODE PASS 均不能代表全仓最终 PASS；旧 anchor 数值/支持预期仍未经批准修改，后续须另审其当前功能责任和失败归因。

## 固定 anchor 下一批测试处置的设计意见

审阅对象：`contracts-anchor-test-disposition-20260920-cn.md`，含 Stage3/4 的 11 个失败函数（14 个 failure 记录）、旧正式 persistent 支持预期和 GEMM typed-copy binding。结论：**CHANGES REQUESTED / 支持范围待用户确认；本节不批准实施**。证据分类和轻量清理方向合理，但不能将下一批整理完成或最终全仓 PASS 提前记账。

认可的范围：无当前消费者的旧 derive 调度、固定 region/class 名称、16 类和 14 middle 等历史表示锁定可以退出，无需逐项重建等价 legacy fixture。Work 的逻辑请求字节与 cache 唯一地址流量必须分开；现有 PointwiseAddressProjectionContractTest、source_read_broadcast 已覆盖相应机制。typed math-call/SFU、有限次数缩放、cache 不重复乘、before-state clear flag、quantity 上界拒绝等可复用计划列出的现行测试，不要求为了旧测试数量重复加固。有效的 S3 依赖/carry 反例和 S4 mirror 测试前半继续保留。

实施前需收口的事项：

1. **旧 attention 支持范围须由用户决定。** 真 95ba TIR 下正式入口仍拒绝非均匀数量，这是既有支持缺口，不是新测试 expected 已获批准。第 5 节的 unsupported 测试可以准确监测当前边界，却不能代替原成功功能的验收。须明确询问本轮是否接受“contracts 整理交付，记录并暂不恢复该历史 case 的完整模型支持”；若用户要求维持成功能力，则仍阻断交付，另立模型语义任务，不能放宽 quantity guard 或添加家族捷径。本次设计审阅不替用户作此决定。
2. **九类 mutation 按当前职责分流，不照搬九个新用例。** `prove_branches` 的源码说明明确不负责生成 dependencies/carries/pipeline/regions/persistent partitions，因此不应把 loop extent/assignment guard 等全部塞入它。现有 quantity-context、finite-state 和 clear-flag 反例可承担对应当前风险；旧固定两槽/旧 class 推导意图可退出。仅对仍由 guarded-equivalence 证明承担、尚无具体等价覆盖的 effect/value、access、work payload、carry/重汇合风险，给出一个可通过的最小现行 baseline 与参数化破坏项/拒绝结果即可。台账需逐项标记“已有测试承接、确需补充或旧职责退出”，不要求重造整个旧 attention。
3. **修正四手算公式的字节口径冲突。** 原 score-rescale expected 将 row broadcast 读量按 `64×4` 去重；当前 Work 是每逻辑点请求，而文档另一行已正确退出 unique-address 假设。不能原样保留四个旧 byte expected。保留有现行价值的独立 compute/domain scaling 算式；读写按实际访问条数和执行域手算，unique/cache 另用现有 read-region 测试。已有通用表达式测试能承接的算式不必重复四份 fixture。
4. **两个仍需明确的小见证不能仅换 expected。** conv 单次有限循环允许 semantic recurrence 记录，但应先证明没有实际第二次执行边；identity mirror 尾段需由最小正 Work、无未提升 domain 因素的 fixture 实际生成 identity=1，再删/改镜像拒绝。其余 mirror 反例原样保留，不重建全套 anchor。
5. **旧 multiplicity helper 的责任写清。** 正式 source ownership 与旧 builder/validator 是两条不同合同；迁移正式守恒检查合理，但不能顺手宣称仍导出的旧 helper 已正确。若无当前消费者且未承诺该旧调度流程，可明确退出其旧 anchor 成功门禁并登记遗留边界；如仍保留受支持用途，就需另审具体退出或修复。单有内部导出不要求为它补通用兼容框架，但缺陷不能被新全套数字掩盖。

GEMM CUDA cast 的处置方向认可：源码 K loop 外 fp32→fp16 的 128×128 copy 与已有 typed-copy 合同一致。实施方案应只补来源绑定/每 CTA 一次/semantic FLOPs=0/issue count=16384/generic proxy 的精确断言，保留 tensor 与原官方 service 检查；不是简单追加 tuple 或过滤 CUDA 项。无需改产品算法。它与旧 attention 支持决策可拆分后单独批准。

分项最终结论：**DESIGN PASS** 适用于上述 GEMM cast 监测更新，以及仅锁定 `schedule.persistent.class_*` 等内部命名/固定历史 class 数的断言退出；独立 src/tools/runtime 调用检索确认现行消费者只调用 `prove_branches`，未调用旧 `derive`。该分项批准不允许删除混合函数中仍有效的依赖/证明/计数断言，不批准整个函数或文件整体退出。**CHANGES REQUESTED** 仍适用于缺少具体归属的 mutation/计数/conv/mirror 迁移；**待用户确认** 适用于第 5 节旧真实 case 从成功支持到拒绝边界的范围决定。主 session 当前决定暂不实施下一批，本分项评定不替代该暂停。

主 session 汇总的 Windows 1286 passed / 211 skipped，以及 183 1517 passed / 17 failed / 7 skipped / 312 subtests，尚不满足有效范围全套通过。远端缺文档项补齐后相关四项通过，仅关闭运行资料遗漏；其余失败即使也出现在基线，仍必须依以上职责和用户支持范围决定处理。审阅没有修改产品或测试。
