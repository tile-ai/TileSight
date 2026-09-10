# 语义分类覆盖独立审计（2026-09-10）

本审计在独立 agent/session 中执行，只读当前 adapter 实现、冻结 TileOps 源码和已有产物；唯一新增内容为本文。未修改实现、未启动 GPU/CUPTI、未重新提取全仓 TIR、未重新计算 latency。检查了仓库及祖先目录，未发现适用的 AGENTS.md；保留现有未提交修改。

对最初九类提案的结论：九类足以作为导航目录，但当前实现还不能声称所有实际提取信息已有正确、完整、可消费的分类。主要问题不是缺少 GEMM/Attention 或更多 persistent 类型，而是**数据对象与值、原始事实与推导、记录存在与消费者正确性被混用**。最初建议补明确的“存储对象/地址/布局”和“关系/证据/消费状态”子表；后续 v0.2 已纳入 S01–S11，目录层最终复核见第 8 节。保留通用循环、条件和状态更新即可，不要求先识别所有 persistent。是否使用官方专门工作分派组合，是消费者选择，需要针对该选择的关系证据。

## 1. 实际扫描范围及分母

| 层次 | 本次机器扫描 | 能证明什么 / 不能证明什么 |
| --- | --- | --- |
| 固定源码 `tileops-large-only-upstream-source-95ba6cae.tar.gz` | 401 个 Python 文件；对 `src/tileops/kernels/` 下 133 个 Python 文件全部 AST 解析，0 解析失败 | 覆盖固定快照 kernel 源码语法；未执行宏、装饰器、工厂或参数分派 |
| 原始函数定义 | 93 个文件中的 236 个带 `prim_func` 装饰器的函数定义 | 是文本定义数量，不是 236 个可调用 kernel，也不是所有 specialization |
| 定义内语法 | `For` 1238、`If` 628、`IfExp` 31、`With` 283、`AugAssign` 80；未出现 Python AST `While/Break/Continue` | DSL 的 `T.Persistent`、`T.loop_break` 仍是调用；不能据此说没有提前退出/动态分派 |
| 最终归档 `tileops-large-only-final-report-20260910.tar.gz` | 185 份 profile；187 份 `.tir.txt` 按原始字节 SHA256 去重为 180 份；去重 TIR 中发现 89 种 `T.*(...)` 表面调用 | TIR 调用按正则作库存，不是 89 种语义已全部解释；普通运算符、注解和间接 lowering 不能靠该库存覆盖 |
| profile 身份 | 185 个不同 `source_dag.bundle_digest`，182 个不同 `entry.source_ref` | bundle 与捕获入口身份不同；不能把重复 source_ref 当作新 PrimFunc 覆盖；TIR 文本 SHA 也不等于语义等价 |
| 完整语义 bundle | `source-work-count-initial-capture-20260910.tar.gz` 中 12 份 reference，按完整 bundle 规范 JSON SHA256 去重仍为 12 | 仅这 12 份具备本轮逐 fact 全字段计数。最终归档 profile 不包含完整 bundle，不能将 185 份摘要冒充 185 份完整语义扫描 |
| 本地副本差异 | `artifacts/source-count-correction-20260910/selected-r1/*/reference.json` 只有 11 份 | 第 12 份在 initial-capture 的 `results/47e85e27ae9d7e31/reference.json`（MaxPool2d），已补入统计 |

最终 185 份 profile 的语义摘要合计：2982 operations、4348 accesses、2051 loops、3440 phases、4302 dependencies、294 carries、214 pipeline buffers、48 periodic regions。按 source_ref 首次出现去重为 182 份后，相应为 2940、4292、2032、3395、4267、292、212、48。上述摘要用于库存；没有据此校验每条缺失的完整 fact。

185 份 profile 状态为 175 complete、8 semantic_incomplete、2 projection_unsupported；按 source_ref 去重为 173/7/2。185 个执行区域计划共记录 6342 sequence、3440 phase、139 finite_loop、406 conditional、48 periodic_loop；persistent_policy 为 182 not_applicable、2 native_assignment、1 serial_source。这是消费者投影的区域，不是原始循环分类。

既有总基线仍为 226 个清单 kernel 类、217 个构造 case、192 个实际捕获类、175 个有模型时间 case、122 个有效模型/CUPTI 对照；见[最终报告](tileops-large-only-final-report-20260910-cn.md)。这些分母互不替代，本文没有增加运行覆盖，也没有验证所有动态 specialization 或 wrapper 内所有底层程序。

## 2. 完整 bundle 的实际分类库存

12 份包：`89fb6fdbc806d77f`、`f7ec5aa24a345c6b`、`f508b0e63a04d4ba`、`5d6f01d7c8f3ce50`、`2130cee7d6335934`、`4fa795f3ed9ca01f`、`af789b3a82ecc22f`、`0207c7ddfb86f456`、`68c498f3aa727601`、`728d769ff3804f94`、`0f0b65033be3829d`、`47e85e27ae9d7e31`。类名仅作测例导航，不作为分类依据；initial-capture 内时间不是后续最终时间。

| fact 集合 | 数量 | 已出现的取值 / 显著空缺 |
| --- | ---: | --- |
| axes | 215 | block_binding 21、thread_binding 36、serial 32、spatial 62、reduction 10、parallel 53、vectorized 1；无 unrolled 样本 |
| buffers | 125 | global 53、dynamic_shared 16、fragment 33、barrier 2、scalar_state 16、local 5；role 为 input 53、workspace 72，无 output |
| expressions | 1957 | literal 618、reference 543、compute 535、load 215、cast 46 |
| variable_definitions | 60 | 全部 bind；未覆盖 let_stmt |
| calls | 139 | resolution 全部 exact；含 arithmetic、conversion、SFU、memory、atomic、control/sync effect |
| accesses | 381 | read 245、write 133、read_write 3；没有独立 access_kind=atomic，atomic 需从 operation/call 联合理解 |
| domains / layouts / annotations | 183 / 0 / 7 | layout 无实证样本；注解必须保留 key、target、value 的语义，不能凭数量宣称支持 |
| operations | 204 | elementwise 98、arithmetic 60、copy 17、fill 11、contraction 3、reduction 8、atomic 7 |
| controls | 53 | conditional_branch 29、token 2、wait 3、barrier 2、fence 1、sync 15、persistent_break 1；未出现独立 commit 样本 |
| regions / loops | 522 / 143 | loops：finite 138、pipelined 4、persistent 1 |
| carries / explicit_dependencies | 26 / 0 | 无显式依赖不等于无依赖：resolved graph 另有推导关系 |
| occurrence dispositions | 2897 | metadata 232、non_executable 2411、operation 229、control 25；opaque_executable 0 |
| diagnostics | 0 | 无诊断、无 unknown 并不证明分类正确或所有关系已求解 |

例如 TopK 的错误 persistent 标签仍在 exact source facts 内；因此“unknown=0”和 census 被全部分配 disposition 不能作为语义正确率。

## 3. 九类应对应的实际字段与消费者

| 拟议类别 | 当前可对接 fact / 字段 | 消费链和缺项 |
| --- | --- | --- |
| 外部输入 | `SemanticBufferFact`；launch/grid/block；Python specialization 与 binding context | `source_regions.build_source_binding_context`、`SourceSemanticIndex`。必须区分参数声明、标量绑定、tensor 内容和可写外部对象；shape 不能证明内容值 |
| 不可变值 | `ValueExpressionFact.literal/definition_id/operand_ids`，`VariableDefinitionFact.binding_kind/value_expr_id/region_id` | `SemanticValueIndex` 管理定义身份与计算归属。Bind/Let 是单次定义，并不表示跨迭代、跨线程或跨调用值不变；来自 BufferLoad 的绑定须保留时点和依赖 |
| 可变状态 | buffer scope、access 的位置/值/谓词、`SemanticStateCarryFact` 写读端点和距离 | carry/依赖推导、分支求值与 Work 消费。缺乏通用状态版本/到达定义、alias 和隐藏 RNG 状态表达；当前 carry 提取只选 scalar_state/fragment |
| 表达式与操作 | expression opcode/class/dtype；`PrimitiveCallOccurrence` effect/payload；operation kind、roots、accesses | `semantic_callees`/`call_semantics` → action/phase/Work → 官方成本。copy/fill、atomic 返回值、collective/shuffle、scan、随机数、外部调用都须有条目，不能只列算术/矩阵乘/归约 |
| 执行结构 | `SemanticProgramTree`/region parent-child；loop axis/count/count_expr；control condition/true/false/target；carry | `periodic_projector`、`source_regions`、H200 native。原始范围、退出行为、标注和消费者推导应正交保留，见第 5 节 |
| 空间映射 | `SemanticAxisFact.kind/binding_tag/parent_axis_id`；`LogicalDomainFact`；launch；`LayoutMappingFact` | Work 多重性、分支域、grid 和访问计数。逻辑并行不等于真实线程；layout schema 已有，但本 extractor 没有构造 `LayoutMappingFact` 的路径 |
| 同步与异步 | control token/participant/pair；call effect；operation completion；显式/推导依赖 | 同步匹配、phase 顺序和 DAG。仅识别 wait/barrier 名称不证明参与域、phase/parity、传输完成或依赖配对成立 |
| 显式调度设置 | `SemanticAnnotationFact`、pipeline_stages、actor_hint；寄存器策略调用等 | periodic 选择、actor candidate、backend。显式标注是事实；有效重叠、角色、周期合法性属于推导。硬件实际布局/寄存器数不能从意图自动变成事实 |
| 未知语义 | unknown/opaque、OccurrenceDisposition、diagnostics、coverage、blocking reasons | 必须区分“记录了未知”“有部分语义”“消费者支持”“可返回精确/范围结果”。不得用归入 unknown 充当实现覆盖 |

还需要把 **关系** 作为表中一等条目：定义→引用、表达式→访问、访问→对象、axis→domain、region→operation、状态写→下一迭代读、控制参与域/配对、phase→Work 多重性所有者。它们可作为上述类别的子表，无需增加 kernel 分类体系。

## 4. 具体遗漏与混淆证据

1. **外部对象不是“只读输入值”。** `semantic_extractor.py:2059` 附近依赖 `tilelang_out_idx` 标记 output，缺失时所有参数 buffer 被记为 input。12 包全部 53 个 global buffer 都是 input；Gemm `89fb6fdbc806d77f` 的 `buffer:0002`（`c`）具有写访问但 role=input。因此类别必须分开 parameter-origin 与 read/write/inout effect，不能仅靠 role 推断不可变。

2. **名称推值不是契约证明。** `source_regions.py:243` 的 `_declared_uniform_buffer_value` 根据 `real_`、`l_`、`_input`、`num_input`、`_s_min`、`_e_max`、split length 等名字推内容。TopK `4fa795f3ed9ca01f` 的 `buffer:0010=l_num_input` 是 scalar_state/workspace，`loop:0012` 的动态次数为 `expr:0347`；将外部长度灌入可变状态会改变内循环数量。应把这类结论标为有条件假设或未知，不能靠 `proof:*` 字符串升级成直接事实。

3. **存储对象子表不足。** `SemanticBufferFact`（`vnext_schema.py:540`）只有 shape/dtype/scope/role；`semantic_extractor.py:708` 虽把 strides 和 elem_offset 纳入内部去重 identity，却没有将它们输出到该 fact。需要公开 shape/stride/offset、底层存储身份、view/alias、allocation owner/lifetime、地址空间和 pointer/descriptor 关系。它们适合放在“可变状态/存储对象”子表，与值表引用关联；不能把 buffer shape 当作内存位置全部语义。

4. **布局有 schema，无本提取器的完整落点。** `LayoutMappingFact` 已定义 logical_domain、layout_kind、identity、mapping_expr_ids；但本 extractor 没有该类的构造/append 路径。固定源码有 `T.annotate_layout` 30 次、`T.use_swizzle` 17 次、`T.Fragment` 5 次；`gemm.py:184/249/384` 和 `attention/gqa_fwd_ws.py:154` 是明确例子。12 包 layouts=0 不能证明这些语义不需要；也不能声称源码标注一定等于编译后物理布局。

5. **操作必须包含隐藏状态和集合行为。** 固定源码含 rng_init/rng_rand_float、cumsum、im2col、shuffle、reinterpret、access_ptr、descriptor、call_extern。去重 TIR 中实际有 rng_init/rng_rand_float 各 1 次（`113a103b42a6c40a`）、cumsum 1 次（`21a66fd3a534b13a`）、im2col 2 次、access_ptr 10 次。`semantic_callees.py:213-214` 将 RNG 两调用登记为 pure_arithmetic；extractor 虽有 RNG bind 特殊处理，登记本身未表达随机状态推进。应区分结果计算成本与状态效果，不能把随机数当可任意消除/重排的纯常量表达式。此处未重新证明 dropout 全消费链错误，仅确认分类表达缺口。

6. **状态关联覆盖有限。** `semantic_extractor._extract_observed_carries`（约 1990）仅以 scalar_state/fragment 为候选；local/shared/global 状态并不因此不存在。现有 26 carry 只证明这些端点被记录，不能代表通用 memory-SSA、不同索引不相交或多迭代距离已证明。仍需记录初始化、更新和索引依赖；无需在本轮实现完整求值器。

7. **真实未支持项不可隐藏。** 最终 profile 的 semantic_incomplete 包括 unresolved_dependency_order（`09e08311a0a31a30`、`0da827b99fd6fcc9`、`6298aece6ce54e87`、`f74c3fe4a0a1057a`、`3fa057b5aaf3dc9e`）和 semantic_facts_partial（`1fed117ec1aad93c`、`bb0d1e2cad86a438`、`9e68e26cfa5748ba`）。两份 MHADecodePagedWs profile（`577b6be4b42200cb`、`10b418a920fe9e02`）没有 source_dag blocking reason，却在 finite region 无具体次数时 projection_unsupported。故提取通过、DAG 完整、可求次数和可计时是独立状态。

## 5. 结构规则：保留原始语义，只对会改变结果的推导设条件

不建议以“全面识别 persistent”为前置工作。需要保留四个互不替代的维度：原始循环范围；退出条件及目标；pipeline/role 等源码标注；消费者额外需要的工作分派关系。普通循环加 break 仍可用通用循环和退出事实描述。

| 规则 / 实例 | 已有证据 | 对数值或路径的实际影响与边界 |
| --- | --- | --- |
| 有限循环遇 break → persistent | `semantic_extractor.py:1757,1831`；TopK `loop:0010` 保留 trip_count=4、exit=`control:0018`，但 persistent=True、assignment=None。源码 `topk_selector.py:144` 是 `T.loop_break()` | 不只是命名：`periodic_projector.py:177` 对 persistent 清空 annotation iterations；`source_regions` 据此判 persistent_policy，native backend 再分流。原始 fact 的 4 仍保留，不应夸大为提取当场丢失次数 |
| 原始计数与周期注解可能分离 | `source_regions.py:648` 从 loop 重新解析 trip_count；TopK 捕获 profile 的 policy=serial_source | 不能仅看到 periodic annotation 无次数就断言最终循环数必然错误；但必须审计 phase/Work 所有权和退出消费。此次不提供未经重算的误差归因或声称修复 break 即改善多少 |
| pipeline → 候选周期区域 | `periodic_projector` 接收 pipelined/persistent/hints；stages/anchor 不足时标 unresolved | 源码有 `T.Pipelined` 97 次，12 包仅 4 个对应 loop。标注不证明 DAG 合法或可以重叠；`backends/tilesight_h200/native.py:3327` 明确在 periodic 含 inner finite loop 时转 source-serial，以适配官方限制 |
| symbolic 子循环 + finite 子工作 → native_assignment | `source_regions.py:925` 结构启发式；native `:3358` 根据 serial_source/native_assignment 选择路径 | 选择专门官方组合才需证明任务索引、分配跨度、grid/CTA 覆盖和每任务重复归属；不应把所有循环先升级成复杂 persistent 类型。最终库存有 2 份此 policy，不等于两份均已证明工作分派完整 |
| 线程条件 + shared buffer 跨分支读写 → warp-specialized actor | `branch_partition.py:370` 使用 thread axis 名称依赖集合及共享对象交叉访问 | 这些支持“线程域分区和跨区数据流候选”；函数未验证 warp/WG 对齐、精确索引相交/互斥、同步配对。其结论若只作提示风险较低，若改变并行关系、Work 或执行时间必须补证据 |
| 条件/退出已分配 topology disposition | `source_regions.py:851` 将 loop_control/persistent_break 记为 segment_boundary；runtime predicate 则留在 Work | disposition 文字说明不是退出行为求值。应明确退出前后哪些 phase 有效、是否可达、实际次数未知的原因；不能只因有区域边界便声称提前退出已精确消费 |

分支至少保留 condition 表达式、true/false 子树、参与 axis/状态依赖、求值结果及依据。常量分支、逐迭代条件、lane mask、runtime 数据条件、工作分派条件可以是同一结构上的属性，没必要设计互斥“kernel 结构类型”。名字只能用于展示；解析绑定应使用已存在的 axis/definition 身份。

## 6. 事实、推导、假设和消费状态

`FactSource.confidence` 当前为 exact/high/medium/low；这表示置信度，不等于“直接事实/推导/假设/未知”四种来源性质。`DerivedEvidenceRecord`、graph hints、source binding evidence 已有部分证据基础，可复用，不必另建平行 AST。

分类表每条至少关联：canonical fact ID/类型、类别与子类、来源 occurrence、作用域/对象身份、输入依赖、来源性质、值表示、适用条件、消费者和消费结果。值表示应与来源性质分开：精确值也可能只在某显式假设成立时精确；符号表达式是已知语义，不应自动归 unknown；区间需要上下界及条件；未知要有阻塞原因。

“不可变值”不能混同 compile-time constant、单赋值引用、loop-invariant 或 launch-uniform。类似地，shape 已知、索引已知、内容已知、迭代次数已知是不同命题。必须能从被消费的数字追溯到事实或显式假设，尤其是 phase 重复计数、grid 工作量和循环退出。

建议的最小验收（本审计未实施测试）：

- 仅重命名变量/buffer，计算与控制结构相同，应保留分类、工作量和路径选择；显示标签可变。
- 固定范围循环添加 break，仅新增退出语义，不凭 break 获得工作分派语义；覆盖 TopK 类真实例及真正 `T.Persistent` 源码例。
- 相同 bound/pipeline 标注下，有/无跨迭代依赖或 inner finite loop，保留相同原始结构，消费者支持状态可不同且给出理由。
- thread predicate 的粒度、参与域或共享索引改变时，不仅靠名字/shared buffer ID 宣称 warp specialization 或并行合法。
- 对每个未知分别报告已捕获、已分类、已解释、已消费状态；关键未知不应悄悄以 0/1、shape 或名称值替代。
- 存储 view/stride/offset、输出/原地写、RNG 隐藏状态、atomic 返回值、同步 token/parity、LetStmt、layout、commit 补充对应事实级样本；这是当前覆盖空缺清单，不是声称这些能力一概不存在。

最终判断：可以开始按现有 canonical facts 建分类表，并逐项对接消费者；不能发布“九类已经覆盖全部 TileOps 语义”的结论。最先处理的应是值来源/存储状态与原始结构保真，以及会改变次数、依赖、grid 或后端路径的推导。其余缺项透明保留，避免为建立分类表而先追求通用 persistent 识别或完整程序求值。

## 7. 对讨论稿 v0.1 的独立复核

审计后阅读了[语义分类与解释边界讨论稿](../semantic-classification-and-interpretation-plan-cn.md)。其 S01–S11 已把最初九类扩展为存储、访问、状态、顺序/完成等可对接的目录，并明确直接事实、推导、假设与值状态的区别。第 4 节保留原始结构、只在需要时解释工作分派的边界，与本审计结论一致。

**目录层面：基本覆盖本次已观察的对象与结构形式，接受在下列小修订后进入设计。实现层面：未通过全覆盖或正确性验收，本文第 4–6 节缺口依然成立。** 无需等所有实现问题修完才能建立分类表，也无需继续扩大本轮样本来得到这一首轮结论。

- S01 的“外部输入”明确包含外部参数/对象及 input/output/inout，区分参数来源身份和读写作用。
- S05 显式列出随机数及 shuffle/collective 操作；S06 显式列出隐含状态（如 RNG），避免把没有普通 buffer 端点的效果漏掉。
- 正式子表保留已见实例与未见实例/不支持消费者两栏，特别是本轮 layouts=0、let_stmt=0、explicit_dependencies=0 不应被误当成没有这些语义需求。

S03/S04 已覆盖 stride/offset/alias、allocation/lifetime、pointer/descriptor 的目录需求，S09 已覆盖关系与完成语义；这些不需要再扩为更多顶层 kernel 类型。以上复核只针对文档及现有证据，未增加执行/提取测试。

## 8. 讨论稿 v0.2 的最终目录层结论

已全文复核 v0.2：S01 明确外部参数/对象可为 input/output/inout，来源、读写与权限分开；S05 明列 RNG、shuffle/collective 并关联参与域和顺序；S06 明列隐含/随机状态，且不要求存在普通 buffer 访问端点。正式子表要求覆盖实例及未覆盖项，第 6 节区分未捕获、已记录未解释、已解释但缺成本。上述修订满足本轮目录复核意见。

**接受 v0.2 的 S01–S11 作为下一阶段设计目录：它覆盖本次实际观察的对象与结构形式，且没有将 kernel family 或完整 persistent 识别作为前提。目录层无剩余阻塞项。** 这不是所有 TileOps specialization 的普遍完备证明，也不是现有 extractor/消费者已正确实现的验收；本文已记录的实现缺口和未覆盖范围继续保留。下一步可在此目录下建立字段、关系、规则与消费者的具体对应，无需先修完全部实现问题。

本次 v0.2 复核仅阅读讨论稿并更新审计结论，没有新增源码/产物扫描，没有实现或执行测试。
