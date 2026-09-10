# 工作量相关值分析：独立设计审阅（2026-09-10）

审阅对象：[实施方案](../workload-value-analysis-implementation-plan-cn.md)。本次仅审阅设计与当前工作树实现，不修改实现，不运行 GPU、CUPTI、全仓提取或全仓扫描。已检查仓库及祖先目录，未发现适用的 AGENTS.md；保留已有未提交修改。

## 1. 初稿结论

v0.1 的范围和总体结构可实施；无需引入通用程序仿真、通用 persistent 识别或新成本模型。原始事实与模型数量分开、只索取工作量所需输入、内部状态不能通过输入表直接填写，这些边界正确。

初稿仍有三个必须写清的接缝。它们影响能否兑现既定接口与数量策略，属于最小设计修订，不要求先修复上位覆盖审计中的全部缺口。设计通过状态见本文末节；初稿本身不作为实施授权依据。

## 2. 三项最小修订

| 编号 | 当前实现证据与影响 | 最小设计修订 |
| --- | --- | --- |
| D1 身份查询必须有实际来源 | `semantic_extractor.py` 已输出局部 `definition_id` 和 `FactSource.details.bound_axis_fact_id`，但自由参数、动态 shape/min 等不能一概通过这些字段解析。`source_semantics.py:271` 及 `lowering/work.py:109` 仍接受按名称绑定。仅新增 resolver 类不能使这些名字自动成为身份事实。 | 明确提取参数位置/参数 buffer 身份、自由标量参数引用、动态 min/extent/shape 的表达式或符号来源关联；可复用现有 `FactSource.details`，不另建 AST。用户名称只在入口作唯一匹配，内部转身份。冻结旧包缺必要身份时明确报未支持，不能用名称语义补事实。 |
| D2 派生图必须整套重新构建 | `build_source_dag` 已执行 `resolve_schedule`，原 bundle 内含周期注解、区域及 assessment。`periodic_projector.py:177` 从 loop 派生次数；`source_regions.py:648` 又读 semantic loop；Work 同时读 axis/domain/access shape。只替换 semantic loop 会使消费者看到不同计数。`schedule_resolver.py:467` 也禁止对已有 resolved_schedule 直接再次求解。 | 投影覆盖实际被消费的 launch、axis、domain、buffer/access shape、loop 与必要谓词数量；清除旧 resolved_schedule，再用现有候选操作与原 resolver 重建并重算 assessment/periodic_readiness。原 source 与原 digest 独立保存；新图、报告与缓存使用新投影及输入/策略身份，不复用旧派生状态。 |
| D3 默认结果须真正选择较重场景 | `native.py:3182` 将最轻/最重场景分别放入 periodic_best_order/periodic_worst_order；`source_profile.py` 的默认 `results.kernel_body_latency.seconds` 读取前者。仅记录“选择较重”的说明仍会输出最轻结果。 | 明确 selected scenario/result 字段，默认 seconds 取既定策略选中的完整官方结果；原上下界及排序字段保持原义，报告可追溯具体 scenario ID。 |

D2 的“同一视图”不能变成“同一表达式全函数只有一个值”。同一静态字段跨迭代/场景需要不同值时，应保留查询上下文；可证明统一上界且该需求允许最大工作量策略时，选择该上界并记录。现有组合不能表达的必要上下文应报未支持，不能取某一次读的精确值覆盖全域，也不能把数量上界写回可变 state。

## 3. 可实施性与范围判断

`SourceDAG` 和现有 immutable dataclass 支持构造派生 bundle；现有 resolver、Work 所有权、memory 与 native 路径可以继续使用。保留原始 source 与逐项 override/依据，能避免把模型数量冒充原始 TIR 常量。无需创建第二套图解释器。

明确输入只绑定实际 PrimFunc 外部参数；构造参数与特化参数继续选择原 PrimFunc。`uniform_tensor` 是用户对实际输入内容的声明，不是名字或 shape 导出的默认内容。该声明表示入口时刻的值：后续读应适用与内部 buffer 相同的写入失效、索引及参与条件规则，外部 input/output/inout 不能因带有 input 标签就被视为永远不变。

现有 TopK 捕获 TIR 的 `l_num_input[0] = min(s_num_input[r_idx], 4096)` 足以提供内循环数量上界；外层 `range(4)` 加 break 可按既定最大次数策略处理。此判断只说明有可行的数量分析路径，不证明 TopK 已通过完整正式回归。不得把 4096 或外部 1024 解释为内部候选数的实际值，不需为计算该上界索取 index_score 内容。

普通矩阵元素和纯地址无需求时不求值。对于仍会影响参与数量的谓词，保留既有分歧域/理想访存策略及其依据，不能将未知矩阵值一概要求用户提交，也不能把未知谓词自动记为精确真。先判定已知分支可达性，再收集其内部数量需求，避免为已禁用分支索取数据。

首轮状态规则以需求驱动的直接初始化/更新、有限范围传播和受限表达式为止。原子返回值与并发状态缺乏确定顺序时不恢复精确值；有效数量上界可独立使用。复杂数据算法或不可表达的上下文，只有阻塞必要数量/结构才报错。这一边界足够支撑本轮实施，不能以没有通用 memory-SSA 为由否定整个设计。

## 4. 分支、错误与正式消费者核对

当前 `_whole_kernel_scenario_sets` 只接受正面证明为 launch-invariant 的成对分支，排除 axis/memory_state/effect/unresolved 依赖，检查互斥与穷尽证据，组合上限 4096。复用这个边界可比较完整官方结果；它并不自动解决逐迭代、逐线程或所有相关谓词组合。已求得精确条件应消费精确结果；未知但允许的场景比较应保留合法性证据。不能因两个分支共享 buffer 就将其当作 whole-kernel 二选一。

`source_cli.py` 当前把全部异常统一包装为 `SOURCE_PROFILE_FAILED`。实施方案的三种值分析 code 必须在这个公共边界单独保留，缺输入列实际可填写的外部键，内部状态/不支持表达式不能假装成用户缺输入。API/CLI 补输入后仍不能解析，应以相同细节失败，不输出 complete latency。

Work 数量、访问 footprint/cache 请求、region 次数、launch/grid 与 native 提交必须从同一派生数量来源取得。原 `_resolved_integer_bindings` 的 buffer→名字转换和单次循环→0 规则不能留在正式路径；薄包装只能转发明确查询。对同名不同作用域、非零 min、不同 buffer 索引、写后读以及同一需求多上下文应有对应验证。

默认 latency 策略与“最大循环次数”是两种记录：前者选择完整合法场景的官方结果，后者选择循环数量上界。两者均不宣称实际运行精确耗时；不得逐资源取最大再拼成没有对应路径的结果。

## 5. 实施验收重点

既定的 GEMM 方/非方、Attention/GQA、ReLU、Reduce、TopK 代表必须经正式入口成功返回结果；输入充分仍报错属于未关闭交付项。冻结 bundle 可用于 CPU 定位与前后对照，但新身份提取必须有代表公开入口取得 TIR 的验证。无需重采全仓 CUPTI、新 microbenchmark 或调整官方 H200 成本。

应在既有阶段 B/C 的合同验证中覆盖 D1–D3：名称变更不改变数量；投影前后原 bundle 不变、新 graph/periodic/Work 计数一致；相同 source 配不同显式输入不串用；默认结果等于被选较重完整 scenario。随后做计划规定的一次相关回归及 wheel 隔离安装，不将这些检查扩展成新的全仓任务。

## 6. 最终设计状态

**DESIGN PASS：接受实施方案 v0.2，可进入实施；没有剩余设计阻塞项。**

已全文复核 v0.2。第 3 节明确参数位置、参数 buffer、自由标量/shape symbol、轴及局部定义的身份关系，以及旧包缺必要身份时重新提取；D1 关闭。第 2 节明确清除旧 resolved_schedule，重新 resolve/assess/readiness，并同步 launch、axis/loop/domain、buffer/access shape 与上下文隔离；D2 关闭。第 5 节明确 selected scenario/result、实际 Timing 与公开 seconds 的较重场景选择，并保留原上下界及既有字段意义；D3 关闭。

v0.2 同时补充外部输入是入口时刻值、后续写入失效、先判断不可达分支、沿用 launch-invariant/4096 场景限制，且禁止因已知输入而常量折叠删除实际 load/arithmetic 成本。这些补充与原始事实保真和需求驱动范围一致。

本结论只验证设计可实施及其验收边界；不表示功能、TopK 结果或全消费者回归已经验收。第 5 节列出的正式回归和独立代码审计仍是实施完成条件。本审阅唯一写入文件为本文，未修改实现或执行测试。
