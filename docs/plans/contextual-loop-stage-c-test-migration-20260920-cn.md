# 上下文循环 Stage C：旧 persistent 测试职责迁移

日期：2026-09-20。状态：**C 测试迁移完成，原十函数十三条失败已分批通过，独立 CODE REVIEW PASS；旧 helper 问题单列未关闭**。本篇只规划测试迁移，不授权修改产品、修改成功预期、删除旧 helper 或运行新的全套/GPU gate。实际运行及未关闭问题见 [Stage C 验证记录](../validation/contextual-loop-stage-c-20260920-cn.md)。

上位约束及源程序全域手算见[主方案 §8](contextual-loop-execution-20260920-cn.md#8-c-的旧测试迁移清单独立只读盘点)。最新执行策略以[按计算量选择一个代表 CTA](max-compute-cta-20260920-cn.md)为准：轻量统计全部 CTA，选择最大 FLOPs 的真实 CTA，只为它构建 DAG。它替代旧 [B2/B3](contextual-loop-stage-b2-cost-binding-20260920-cn.md) 的全 CTA 建图/调度/max 完成时间；[Stage B](contextual-loop-stage-b-integration-20260920-cn.md) 的覆盖/data 正确性仍用于选中 CTA。本篇细化十个函数的迁移位置，不重复定义执行模型。

## 1. 范围、前置条件与运行次数

基线证据为仓库外 `../tilesight-preview-validation-20260920/contracts-candidate-final.xml`：S3 三函数、S4 六函数、capability 一函数，共十函数；四公式函数包含四个失败子项，因此合计十三条 failure。本篇不是本轮新测试结果。

开始实施 C 的三个前提均已满足：新代表策略的正式入口成功、独立代码审阅 CODE PASS、本文修订后的独立设计复审通过，见[本次验证](../validation/max-compute-cta-20260920-cn.md)。旧 183 全 132 CTA 建图/调度批次已停止、未完成；保留其实际日志，不计为完整验收通过。不能将代表方案通过写成 C 的十三条旧测试已经通过。

运行预算和职责如下：

- S3/S4 共享一次真实 PrimFunc/source preparation、单次 Work 和轻量 census。全 CTA census 不创建同步事件、barrier 代次、访问版本证明或 DAG；小测试中 monkeypatch 禁止同步建图及 TileSight 调用。仅选中 CTA 对账真实同步/覆盖/data/owner 实例；边界 1/2/4 等反例用小 fixture，不给其它真实 CTA 补建图。
- 正式入口本轮只消费正在进行的新代表策略一次真实验证：全域轻量计数、一个选中 CTA 的 DAG、一次官方成本绑定和有限调度。C 优先核对同版本证据，不因十个函数分别触发十遍成本。若后续另需 integration 运行，明确一个入口、一个 session-scoped 结果，所有断言消费同一次真实调用。
- 证据复用必须匹配生产源码版本及未提交源码摘要、冻结 TIR hash、TileOps/TileLang/TileSight 版本、参数和成本环境；源码变化使其不匹配时报告失效并由主 session 决定是否重跑，不静默接受旧结果。
- 复用证据是本轮验收方式，不是把正式 capability 测试改成读取历史 JSON 并宣称执行了 API。保留可执行的正式 integration 成功测试；常规单元测试不隐式触发它。
- 此前本地全产品测试已完成（1352 passed、212 dependency skips、278 subtests passed），仅属于其当时源码版本，不自动覆盖后续代表策略改动；不为同一冻结代码重复运行。C 实施后的必要定向检查、完整依赖环境测试及最终发布复验由主 session 统一安排，本地依赖跳过不能算完整验收。不跑 GPU/CUPTI，不调整成本数值或 latency 常数。

## 2. 十个函数的精确映射

下表 S3 为 `tests/test_dag_lowering_stage3_topology.py::DagLoweringStage3AnchorTopologyTest`，S4 为 `tests/test_dag_lowering_stage4_work.py::DagLoweringStage4WorkTest`，capability 为 `tests/test_tilesight_h200_capability_contract.py::SourceOnlyEntryContractTest`。

| 原失败函数 | 保留的监测合同 | 最小迁移与退出的旧表示 |
| --- | --- | --- |
| S3 `test_attention_preserves_all_classes_and_only_requests_steady_middle` | 计数执行域完整、分支互斥、首尾/finalize 未漏、Work 唯一 owner；选中 CTA 的 buffer release/reuse 安全 | 全域接 census 独立计数，选中 CTA 接同步计划、有限实例和 data proof，不要求全 CTA 图。退役固定 persistent region 名、14 个 periodic descriptor、`actor_0/1/2`、11 个合并 phase、固定 release-policy 字符串；不恢复 family 分类器。16 种长度及各 32 次仍是计数手算事实。 |
| S3 `test_attention_first_and_last_predicates_are_concretely_specialized` | first/last 按实际坐标求值；L=1 重合不重计，L=2 是两个不同 occurrence | 使用 loop visits、动作坐标、workload-owner 实例；不再索引 `schedule.persistent.class_0.first`，也不以显示变量名作为身份。 |
| S3 `test_attention_proofs_fail_closed_under_independent_mutations` | 结构不一致拒绝、旧证明不可套新语义、真实访问/依赖错误不可进成本 | 九项 mutation 按第 5 节分配到现行验证边界；不查 `loop.persistent`，不把所有变更交给 `prove_branches`，不要求合法变更一律 partial。 |
| S4 `test_four_supported_anchors_have_exact_operation_and_phase_work` | 四个目标的实际 Work 完整、计数守恒及选中 CTA 的 phase 覆盖 | attention setup 改走正式 source normalization/value preparation/Work；支持成功目标不变，不过滤 attention。全域由 census 对账；选中 CTA 的实际实例、未选分支、零次、break 后缀各有正面覆盖证据，不把缺失动作补成一次。其余三个 anchor 不弱化。 |
| S4 `test_attention_tma_gemm_and_reduction_work_match_manual_formula` | 原单次 primitive 形状、FLOPs/bytes 和 reduction combine 公式 | 所有时间轴外置后验证单次量；全域累计量由 census 发生次数与单次 Work 对账，选中 CTA 再核对实际 owner 实例。禁止将 raw 外层乘数 4 直接写入 expected。 |
| S4 `test_pointwise_histogram_is_typed_and_domain_scaled` | 四元组 expression signature、dtype/category、SFU、直方图与 domain scaling | 接正式完整单次 Work，保留 `flops = sum(histogram) - assignment`；typed signature 仍被官方 cost projector 消费，不作为旧 family 字段删除。 |
| S4 `test_attention_pointwise_bytes_use_unique_address_projection` | footprint 求和、read/write、dtype 与 compute/access 分离 | 逻辑请求 bytes 与 unique/cache bytes 分开。保留 `Work.bytes=0` 和访问侧计数；退役「广播必使逻辑请求小于 elements×dtype」断言，唯一地址/重用由 read-region/cache 测试承接。 |
| S4 `test_attention_pointwise_work_matches_independent_manual_formulas` | 四个独立计算公式、发生域、类型和来源证据 | 在选定真实单次表达式/分支上核对第 4 节公式；按表达式、目标 buffer 和控制上下文定位并断言定位唯一，不锁 normalization 后的 operation 序号。广播访问按逻辑请求手算，不复制生产输出。 |
| S4 `test_multiplicity_closes_periodic_and_persistent_boundaries` | 每因素唯一 owner、发生次数与边界守恒；GEMM 32 次 periodic 合同 | attention 接 source ownership/ledger、全 CTA census 和选中 CTA owner 实例对账；operation→phase 多对一不能重复计整 phase。旧 class ledger 的 16/14 项列表不再是执行格式；旧 helper 导出合同另列第 6 节调查，不因迁测视为修复。 |
| capability `test_persistent_attention_reaches_official_native_dag_path` | public API/native complete、官方模型有限正 latency、禁编译/设备、composite 失败隔离、payload/digest/JSON | 保留成功预期，按第 3 节检查最大计算量代表 CTA 的单份 finite 结果及近似假设；不称最大实际 latency。迁出旧 `persistent_assignment`/`persistent_class_timings`、`class2.*` 前缀及周期搜索假设，不伪造旧格式。旧报告解码合同不随新路线迁移而删除。 |

## 3. 新结果的断言接点

这些是最大计算量代表策略的待验收合同，不是本文宣称它们已通过。不再使用 132 个 singleton execution classes 作为本路径验收形状：

| 结果接点 | 应检查的事实 |
| --- | --- |
| `SourceCTAWorkCensus.ctas` / 身份摘要 | 恰有 132 条轻量统计，坐标完整覆盖 launch/block-binding 域且无重复；source、schedule、quantity、Work 身份绑定。不把 assignment 或最外层 loop 当 CTA，不要求为每条统计生成图证明。 |
| `externally_iterated_axis_ids` | 所有时间轴，包括零次和未进入轴，由 census/选中 CTA 实例拥有发生次数；空间域由单次 Work 拥有，不再乘线程数。 |
| `CTAWorkCount.phase_counts/compute_flops/logical_read_bytes/logical_write_bytes` | 单次 Work 只投影一次；全域计数和累计量对独立源公式守恒；多 operation phase 不重复计整 phase，source-entry 初始化计一次。未知 FLOPs/访问量拒绝，不能当零。 |
| `selected_coordinates` | 按现有累计 `LogicalWorkSpec.flops` 取最大，并列按坐标字典序选第一项；全零同规则并显式记录 zero-compute，不改按 bytes。用小 fixture 覆盖 FLOPs 并列但 bytes 不同及全零负载，不把最大 tensor FLOPs 或最大 KV 次数当总计算量评分。 |
| 选中 CTA 的 `projection.instances`、coverage、data proof | 实际 workload-owner 计数与 census 中该坐标的 phase counts 精确对账，包括入口初始化、分支、break；真实 owner 唯一，同步/元数据不计额外 Work。未选/零次/退出有同次 walk 证据，RAW、覆盖、reuse 端点完整。 |
| 单份正式成本和 finite schedule | 仅为选中 CTA 构造同步/data/DAG；官方计算/访存绑定一次、有限调度一次。保留有限 source-order 和无虚构 II/最优搜索的合同，不要求旧 class-schedule payload 形状。 |
| 代表选择与报告 | 报告实际代表坐标、最大计算量及稳定并列规则、全 CTA FLOPs 最小/平均/最大、逻辑读写量；10% 阈值只诊断计算量差异。同流水及计算/访存随负载同向是明确假设，不是全域结构等价证明。 |

`native.phase_timings` 只对应所选 CTA，不与全域 census 总数作等式比较；先将该 CTA 的实例计数与它自己的 census 记录对账，再独立检查全域 census 求和。不得增加其它 CTA 的 DAG 来满足测试。

所有访存量、分支、依赖和循环次数取同一代表 CTA，不能拼接各项最大值；不要求证明它是实际最慢 CTA。报告不得出现伪造的逐 CTA latency、全 CTA 完成时间最小/平均/最大或「已求得最大完整 CTA 时间」；保留原单驻留、单波、独立 CTA 范围及静态近似说明。

同一 occurrence 的 parity 分支必须互斥；不同 occurrence 可以选择不同分支。因此旧「全局 excluded phase 永远不出现在 timing」不再适用，应改成上下文互斥且实际所选操作均有计量。

正式 capability 保留 `_forbid_compilation_and_device_access`、comparison/composite 异常不污染 native、kernel-body latency 状态 complete、有限且大于零，以及编码/digest 断言。若唯一新代表 integration 批次未包含 comparison 注入，隔离行为由小输入定向入口验证，不为该注入再跑一次真实成本。新路线不要求恒等于旧 periodic latency 常数。

## 4. 独立公式及计数单位

全域公式和数值沿用[主方案 §8](contextual-loop-execution-20260920-cn.md#8-c-的旧测试迁移清单独立只读盘点)，实现时从源语义定位相应操作，不把这些常数反向用于产品分类。

- 每 CTA 的有效 assignment 为 `w∈{0,1}` 且 `132w+bx<256`；每 assignment 有两个 subwork。`m=(132w+bx)%8`，两个 KV trip 为 `m+1` 和 `16-m`。全域轻量 census 独立求和得到 256/512/4352；CTA 0 为 `[1,16,5,12]`、CTA 124 为 `[5,12]`。这些计数不意味着为两者或全域都建图，也不预先指定哪个 CTA 的总 FLOPs 最大。
- 对每个长度 L：first=1、非 first 的 last=`int(L>1)`、steady=`max(L-2,0)`、finalize=1。L=1 首尾谓词重合，但互斥计数桶只归 first；不能把两个谓词当两次执行。
- 单次 Q/KV TMA 为 16384/32768 B；WGMMA 为 2097152 FLOPs；reduction 为 `64×(128−1)=8128` combines。时间次数不得改变 intrinsic tile shape。

四个旧 pointwise 手算意图按选定的单次源表达式保留；以下访问量对应旧四式选定分支，不代表所有同名 max/exp 分支共享同一访问式。迁移时须先独立核对该分支的输入叶子、dtype、访问类型与域。

| 单次表达式 | elements | 计算量 | 逻辑访问总 bytes |
| --- | ---: | ---: | ---: |
| 选定 row max：一个 max、一个 fp32 读取与写入 | 64 | 64 | `64×(4+4)=512` |
| exp update：两次乘、一次减、一次 exp2；两读一写 | 64 | `64×4=256` | `64×(4+4+4)=768` |
| score rescale：相同四个计算，64×128 域，包含 row broadcast | 8192 | `64×128×4=32768` | `64×128×(4+4+4)=98304` |
| running-state update：一次乘、一次加；三读一写 | 64 | `64×2=128` | `64×4×4=1024` |

第三项旧式 `64×128×4 + 64×4 + 64×128×4` 混入 row 的唯一地址量，不是当前逻辑请求合同；这是一项明确的口径迁移，必须有独立访问叶子手算及广播/cache 对应测试，不能以观察值替换 expected。compute Work 的 bytes 仍为 0，访问量由 access facet 承载。

## 5. 九项 mutation 的精确职责

| 原 mutation | 现行承接与拒绝/变化条件 |
| --- | --- |
| `guarded_value_or_effect` | branch/Work 证据及源身份；未知 effect 不可沿用旧等价证明或进入成本。 |
| `third_pipeline_slot` | 新增未使用 buffer 本身合法。改测实际访问 slot、容量、状态与复用证明不一致；不规定只能两槽。 |
| `guarded_access_index` | 新地址不能复用旧访问/data/跨 CTA 独立性证明；重新投影后可能合法，也可能因读写依赖不闭合拒绝。 |
| `guarded_access_predicate` | 新谓词须改变实际访问/不活跃证据；常假访问可以合法消失，但旧证明必须失效。 |
| `guarded_work_payload` | clear_accum 等 typed payload 改变须传到 Work、访问及状态依赖；不允许只改 literal 继续消费旧 proof。 |
| `guarded_state_carry` | carry distance/状态版本由实际读写和有限 occurrence 检查；与执行不一致拒绝，不只查旧 carry 列表。 |
| `guarded_successor_reconvergence` | 不一致父子/重汇合关系由结构验证拒绝；有效改图也不得沿用旧 digest/proof。 |
| `persistent_loop_range` | quantity/context、loop visits、owner 次数共同检查。只改一处事实导致不一致应拒绝；一致零次循环应有合法零次覆盖。 |
| `persistent_assignment_guard` | 修改真正控制 break 的条件，检查 tail/action 集变化和旧证明失效；不依赖 persistent 标签或修改不会被执行器读取的字段。 |

已有 contextual coverage 的缺动作/伪 skip/过期证据反例继续用于选中 CTA；变形状、参与线程身份、零次轴归属和实际单次数量无法绑定时的拒绝合同按新策略承接。全域仅要求 census 坐标完整、无重复且数量不未知，不要求缺失/重复全 CTA 图证明的旧门槛。这些测试不自动替代九项独立语义变更。

## 6. 旧 helper 的退出必须单列调查

本篇不批准删除 `SemanticStructuralDeriver`、`TileLangSemanticInterpreter`、`build_work_multiplicity` 或 `validate_work_multiplicity`。旧 derive 调度结构不再被正式路径采用，不等于整个类或解释器无消费者；正式 branch proof 和 Work 仍依赖相关组件。

实施者须另列一份调用/承诺清单：产品 `src/runtime/tools`、导出表面、公开文档/示例、独立 reproducer 和测试调用者；区分旧 derive 的 family/class 布局与仍在使用的 `prove_branches`、Work interpreter。对旧 multiplicity builder/validator 的 execution-factor 不一致，只能选择独立修复或经审阅退出整条无消费者流程；不得仅迁走失败断言后宣称 helper 正确。

若退出决定未获批准，该问题保持显式未关闭，不能把 C 的测试职责迁移写成全仓零失败。原已通过的 clear/write-vs-read_write、显式 dependency、carry 身份、无序多 writer、Conv 单次 carry、identity mirror 及 GEMM ledger mutation 均继续保留。

## 7. 实施与审阅顺序

1. 记录新代表策略正式验证/CODE PASS 及本文修订版独立设计复审结论；未通过不得执行迁移。旧全 132 图批次停止、未完成，不再作为待补跑门槛。
2. 建一个真实 source fixture，S3/S4 只消费共享解析、单次 Work、全域轻量 census 和选中 CTA 的实例对账；补小边界/mutation fixture，不为额外真实 CTA 建图。
3. 按十函数映射迁移断言；旧中间表示逐项说明替代覆盖，不整文件删测，不改 unsupported/skip/xfail，不把全局上界当实际值。
4. 正式 capability 对照同版本的一次新代表 public-success 证据；确认仅一个实际 DAG、一次官方成本/有限调度。保留可执行 integration 入口和成功预期，不将证据读取冒充新执行。
5. 旧 helper 另案调查及审阅；C 实现再独立代码审阅，验证记录分别标明单元定向、同版本 integration 证据、全套结果与仍未关闭项。

审阅历史：独立审阅者 `/root/conv_single_iteration_audit` 先审阅旧全 CTA 方案，随后重新审阅 census/代表验收方案并给出 DESIGN PASS；实施前新代表路径也已 CODE PASS。C 首轮代码审阅要求补齐九类变化的实际消费检查，不能仅验证摘要失效；补充小样例及逐项职责映射后，最终 CODE REVIEW PASS。旧 helper 调查仍单独保留，不因迁测视为已修复。

本阶段只修改测试和文档。定向测试、唯一一次新正式入口调用与先前全套结果分别记录；不将依赖 skip 或历史结果写成当前全仓通过。
