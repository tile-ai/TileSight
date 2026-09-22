# IR 分析路径回退：独立设计审阅

日期：2026-09-22。审阅者：`/root/identity_test_fixture`。

当前结论：**v0.2 公共路由/身份设计限定 DESIGN PASS；R1–R3 已关闭。** 审阅者已转为高级 IR 组件实施负责人，因此本轮复审仅覆盖主会话编写的公共候选生命周期、路由分类、manifest/runtime/report 合同；不审自己的高级 IR 移植设计或实现，后者由主会话及后续另一代码审阅者负责。

输入：`ir-analysis-fallback-design-20260922-cn.md`，声明基线 bd19a9e；只读核对当前 `model/api.py`、`preparation.py`、`frontend/capture.py`、`device_execution.py`、`contracts/analysis.py`、runtime source 合同/codec、`runtime/joint.py`、`associate.py` 和 `report/joint.py`。没有实施或采集。

## 结论

**总体架构方向认可；实施设计暂需补齐 R1–R3 三个小合同，尚非 DESIGN PASS。** 不需要扩大为两套模型系统或全部历史合同重构。

已认可的边界：mode/path 正交；优先 middle 完整成功，整条语义路径回退而非混拼 Phase；同一 baseline 上联合重算，joint 失败不另换路径；中央 selection 贯穿所有报告；旧请求/v4 不改写；输入预快照与 compiler 原地修改分离；目录按职责和模式组织。超时可先明确不支持正式 API 自动终止，不必为首版搭建新的远程任务框架。

## R1：auto 的最终选路与 prepare/manifest 生命周期

现有 `prepare_source_file` 只准备图，`profile_prepared_source` 才调用 TileSight 得到完整 latency；`prepare_manifest` 又直接从 prepared 投影 manifest。草案以最终 latency 为选路条件，却未说明 auto prepare 返回什么，以及采集前 manifest 如何知道所选路径。这不能由报告层再路由解决。

请在计划定案一个小生命周期：例如 auto 的准备对象只表示候选/待选择，正式 profile 完成尝试后返回唯一 selected prepared；未选择前不允许发布分析绑定 manifest。`prepare_manifest(auto)` 要么要求已经选定的 profile/prepared，要么明确委托一次统一 profile，然后纯投影，不重跑 builder。显式路径可保留原 prepare 语义。方案可用其他等价实现，但要明确返回对象、失败和重用入口。

必须覆盖：middle 建树成功但 native unsupported 后选 high；主路径失败时仍使用同一份 pre-lowering 输入；joint/manifest 不把准备阶段 middle 候选当成最终 baseline。不能修改 live prepared 使已发布摘要悄悄变成另一条路径。

## R2：新 manifest 两层身份的字段与匹配规则

现有 v4 的 `COMPILED_IDENTITY_KEYS` 将 `analyzed_ir_sha256` 与源码、编译和各层 artifact hashes 放在同一个身份里；`validate_runtime_record` 比较完整 identity view。单独加 `selected_path` 无法自然拆开执行身份和模型身份。

请补新版本（如 v5）的最小字段/投影表，明确：

- 执行身份：实际编译 kernel 的源码/构建与特化配置、有效输入、target/compiler 配置、可用编译 artifact 和 device selection；哪些字段缺失时 runtime association 不成立。
- 分析身份：selected path、selected semantic/graph/归一化事实摘要、分析/TileSight 版本和模型上下文；不包含 wall time 等审计噪声。
- 原始观测首先与执行身份匹配；反馈重新绑定当前 baseline 的分析身份并重新计算分配权重。若首版要求观测还携带同一分析 manifest，则明确跨层一律 report-only，不能含糊写“两个身份都匹配”又暗中使用另一层的索引。
- 明确 v4 继续原 codec/摘要/准入行为；新请求构造与旧请求解码分开，缺字段的旧 v1 仍 middle，新默认 auto 不追溯改变旧请求。不得把 v4 的 analyzed hash 换成 high hash 来制造匹配。

首版 high 缺可靠 device 映射时 not_eligible 是合理边界；不要求本轮攻克缺编译证据的联合分析。须说明 high 有完整 capture 时怎样重新关联，而非复用 middle selection 的 semantic digest。

## R3：能力失败的首版白名单

当前有 typed `CaptureError.code`，也有仅返回 status/reason 的分析拒绝与普通 `ValueError`。草案承诺“不解析错误文本”，但尚未指出哪类现有生产者将提供可回退 reason code。

请列首版少量允许回退的明确代码/生产阶段，以及非法输入、编译身份/快照不一致、明确容量超限、内部错误的硬拒绝类别。未知异常/没有已登记分类的 unsupported 先不回退即可，不需要一次转换全仓错误系统。特别要区分 lowering 的已登记能力缺口与编译器内部异常；不能因都发生在 lowering 就统一允许。

正式 API 超时可延期，但文档/API 必须表示未提供该能力，扫描器超时不能独自重跑 builder 得到另一份高层输入并声称与主尝试同一 kernel。将来子进程应消费既存输入证据并保留可终止范围，不在本次扩展。

## 其他已确认的实施注意点（不是额外框架要求）

- 编译前快照必须真正隔离。S0d 的 JSON 对象只作证据，不可再交编译器；作为 high 语义遍历输入需用真实 Layout/definition/同名轴例验证，不仅比较打印文本。若预先构建高层事实失败，不应因此阻止本可成功的 middle 路径。
- 任何已确认的 device 容量/执行矛盾是两路径共用事实，不可被选中 high 后删除；不能把不可靠关联的 device 事实硬挂上去。
- `report/joint.py::joint_source_payload` 当前直接索引 `result['joint']`。not_eligible 或 joint 重算失败时，展示 baseline 与失败诊断，不进入成功 joint schedule 转换，也不让 HTML/Perfetto 因缺字段崩溃。
- attempts 的 elapsed time 可以变化；稳定 kernel/model 缓存身份不因此变化。审计摘要与分析身份摘要分别命名，避免 selection 含 wall time 后又被整体拿去当缓存键。
- 原54项 middle 账本保持独立；自动回退成功不能更新为“middle 已修复”。同一模式选中时间线只画一次，失败尝试不能被拼成执行时间。

补齐三项后再给实施结论；GEMM 独立修复不依赖此方案，也不混为同一提交。

## v0.2 复审

已完整阅读修订方案，重点核对 §§2.1、3.1、3.2 及 §4：

- R1 关闭：显式路径保持无成本 prepare；auto 使用独立候选容器，只有正式 profile 完成后选定 prepared。manifest 拒绝未选候选，auto prepare_manifest 走一次统一 profile 或复用已选结果；joint 固定 baseline，不再路由。没有重新执行 builder、原地改写旧 prepared 或借报告层选路。
- R2 关闭：v2 请求/v5 manifest 明确区分 execution_identity、analysis_identity、audit，列出了输入/编译/源码/device 与模型事实/版本的归属。首版保守要求两份身份同时相符，跨层观测 report-only；v1/v4 保持原 codec 与摘要。高层无capture首版 not_eligible，跨层device重关联明确为后续独立工作，不用预计能力遮掩当前边界。
- R3 关闭：明确 CaptureError 能力白名单、assessment blocking-reason 集合及 native 新能力码生产者；未知文本拒绝和未知异常不回退。已确认矛盾、输入/容量/身份问题保持硬拒绝。正式API timeout自动回退延期，扫描器不另建输入后冒充同一次回退。
- joint 不合格/重算失败报告现在有明确 baseline+诊断分支，不访问缺失成功字段，也不把 baseline 改标成 joint latency。

批准按该首版边界实施公共接线。实现验收须覆盖“能力码伴随硬错误时不回退”“外传/冷加载manifest不给live权限”“不同requested策略但同选中分析的稳定身份不受耗时影响”“auto中间准备成功而native失败后才选高层”这些已声明规则；不要求另建通用错误平台。新native能力码必须在缺证的实际生产分支产生，不能通过匹配旧reason文本补码。

本结论不构成高级IR组件 CODE PASS，也不宣称公共fallback已经完成、可用runtime回灌到高层或全54/272已经重测。默认auto切换仍受方案的最终验收门约束。
