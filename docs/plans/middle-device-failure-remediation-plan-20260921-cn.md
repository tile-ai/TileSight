# 中间 IR / device 主路径未完成项修复方案

日期：2026-09-21。状态：manifest 已完成限定代码审阅；R1 与 R4 整数除法子项已通过[分组设计审阅](middle-device-failure-remediation-design-review-20260921-cn.md)。R1 实施中；R4 子项已实施并通过限定代码审阅，其他组仍须补齐各自证据后批准。

## 1. 目标与基线

已发布基线为 `fe5630959b1709dcad626c25d211b08c81f2b731`。冻结扫描共 272 个测例：194 个完整、34 个未支持、41 个失败、3 个超时。逐项名单见 [失败台账](../validation/middle-device-failure-inventory-20260921-cn.md)。这是测例数量，不是独立 kernel 数量。

目标是逐类解决可确认的 adapter 和测例入口缺口，准确保留真实编译失败与能力边界。不承诺通过放松检查使 78 项全部得到数字。

本计划不修改 TileSight 成本模型、不增加 kernel 类别分流、不抓 CUDA/SASS、不接入通用 device 同步解析。继续使用新版 TileSight 的 DAG 与 model_native 接口。

## 2. 与 manifest 整理的衔接

manifest 整理由独立 session 实施，已通过限定 CODE PASS，见 [终审](manifest-contract-consolidation-code-review-20260921-cn.md) 和 [验证](../validation/manifest-contract-consolidation-validation-20260921-cn.md)。交付全套 1512 passed / 256 skipped；末版输入边界由远端 27 项覆盖。同配置四例五份 IR 与 latency 精确一致，完整报告并非字节相同；真实 NCU/joint 没有新验收。

接收时未提交工作区以 fe56309 为基线；本轮 25 个 Python/pyproject 新增或修改文件，按相对路径排序逐一拼接 `path UTF-8 + NUL + 原始文件字节 + NUL`，SHA256 为 `ca09bfadae2c5b747d66c8a96403158eb715966c69b64bd500d38eace1df056e`。这是后续解析修改之前的 manifest 交付快照身份，不冒充一个 git commit。

沿用已落地 V4 中央 identity_view：source_index 不参与 workload；source_selection 中的 source_launch_id 仍参与。新解析生成的 occurrence/semantic bundle/投影必须重新计算，不能复用旧派生图。原始 runtime 观测是否仍能关联按中央有效输入/编译身份合同判断，不要求一律重采，也不因为 IR 未变就忽略模型摘要变化。

实施开始前必须：

1. 接收 manifest 的代码审阅、测试及接口交付，固定源码身份。
2. 检查 AnalysisRequest、PreparedAnalysis、SourceManifest、RuntimeRecord 的实际合同，不在本轮另起一套身份或参数格式。
3. 冻结本轮测例参数、输入表、TileLang/TileSight 身份、分析目标与配置。已知会提前编译的入口先不重跑。
4. 独立审阅本修复方案。未查明的问题只允许继续取证，不凭类别名称直接改实现。

后续定向复现记录已有结构化异常的 code/details（例如 SourceValueError 的 expression_id、region_id、required_inputs、reason），不要只保留 str(exception)。旧扫描恰好丢失了这两项工作量错误的详细字段，不能根据通用消息猜根因。此补充限于工具记录现有字段，不新增错误分类平台、不执行额外编译。

等待阶段已约每 5 分钟检查独立 session，现已接收其交付；后续对仍在推进的独立实施/审阅继续采用该节奏，不重复启动全仓扫描。

## 3. 已取得的额外证据

### 3.1 对象唯一性和语句出现位置被混用

`model/frontend/census.py` 与语义提取器的索引使用 TVM `pre_order_visit`。该 TVM 版本的访问器按 IR 对象指针去重；语义提取使用的 `PyStmtExprVisitor` 则会访问同一语句对象的每个出现位置。

只读实验没有调用 codegen 或 GPU：

| 输入 | pre_order 的唯一语句数 | 语义访问次数 |
|---|---:|---:|
| 同一个 Evaluate 在序列出现两次 | 1 | 2 |
| 两个内容相同但独立的 Evaluate | 2 | 2 |
| 同一个 BufferStore 出现两次 | 1 | 2 |
| 两个互斥分支引用同一个 Evaluate | 1 | 2 |
| 真实 NSA selected 中间 IR 的 Evaluate | 27 | 30 |

真实 NSA 测例 `attention-nsa-selected-s8192-h16-d128` 的 get_tir + lowering + 取证耗时约 9.275 秒；其 BufferStore 为 11/11。不是所有类型都不一致。不能据此断言其余 13 项没有额外问题。

另一项无编译器执行的最小实验发现：该 TileLang 0.1.12 所带 TVM FFI 节点没有 `.handle` 属性，`extract._node_key` 因此退回 Python `id(node)`。native pre_order 与 Python visitor 返回的包装对象不同，四次 Evaluate/Call 查询均出现 `same_as=True` 但 `_node_key` 不相等；同次 `hash(node)` 相等。这意味着表达式归属查询本身也失配，不能仅补齐语句数量。修复需选用受当前 FFI 支持的同进程底层对象身份，并校验 same_as；hash 不能直接作为无碰撞的持久化 ID。实验为 `tools/probe_node_identity.py`。

实验脚本位于独立实验 checkout 的 `tools/probe_occurrence_traversal.py` 和 `tools/probe_failed_ir.py`；正式修复会将最小反例转为产品测试，实验脚本不直接成为产品入口。

### 3.2 有些唯一关联失败确实是多个 launch

`attention-decode-bs1-f16-k8192` 的受控取证约 3.969 秒：

- 中间层：一个 `gqa_decode_bs1_ctx` 函数。
- host：先调用 `gqa_decode_bs1_ctx_kernel`，再调用 `gqa_decode_bs1_ctx_kernel_1`。
- device：上述两个函数的 calling_conv 均为 2。
- host 另有设备设置和 descriptor 创建调用；这些不是 kernel launch。

因此不能以“仅一个源函数”为由把多个 device kernel 当成一个 kernel 的属性，也不能取第一个函数继续。其他 13 项仍需逐项归类。

### 3.3 三项 Work 报告失败的上游原因

`attention-mla-decode-split1-k8192`、`shared-expert-dense-down`、`shared-expert-dense-gate-up` 保存的 assessment 均含 `unresolved_dependency_order`。Work 报告拒绝只是下游表现，不应通过移除 complete 检查解决。

进一步从保存的 bundle 核对：MLA 是 `buffer:0008`（`O_shared_r`，源码与 `Q_shared_r` 共用存储）的 `action:0001` / `action:0045`，分别位于 `tx < 128` 与 `128 <= tx < 256` 分支。不同线程组可同时执行，不能按普通 if/else 互斥删掉冲突。两个 shared-expert 测例均报告 `buffer:0002` 的 `action:0047` / `action:0071`。下一步核对源层 barrier 及其传递顺序能否提供所需关系；当前还不能认定是缺一条边或源 kernel 本身错误。

MLA 原始 resolved_schedule 还含 `VNEXT_ZERO_DISTANCE_ACCESS_CYCLE_UNRESOLVED`，不能只看上游摘要中的一对 WAW 就当成单边缺失。R1 已确认对象身份和出现位置错误会影响关系归属；因此先用修复后的提取器重建这三份事实，再比较原 hazard/cycle 是否仍在，然后才制定 R3 的边修复。不得对旧错配图先补边或删除 cycle。

### 3.4 persistent causal 工作量失败不是已确认缺少用户输入

在冻结代码上只重放 get_tir、lowering、semantic_graph、values_work（不调用 TileSight latency，不运行 GPU），`unmapped-gqa-ws-persistent-causal-8192` 约 26.552 秒复现：`SOURCE_VALUE_UNSUPPORTED`，`expression_id=expr:0070`、`region_id=region:0033`、`required_inputs=[]`、`reason=null`，证据链包含 CTA 轴和嵌套循环轴。应追查有限范围与上下文传播，不能先要求用户补输入，也不能把空 reason 当成已证明无解。另一项 grouped GEMM 尚未以结构化异常复核。

为取得表达式链追加一次同阶段只读取证（约 26.408 秒），得到：

```text
w ∈ [0,3], bx ∈ [0,131], sub_idx ∈ [0,1]
q = trunc_div((w * 132 + bx) % 128, 4)
count = q + sub_idx * (63 - 2*q) + 1
```

本地无编译器最小检查确认：现有 `_operation('div', 'int32', [0..127, 4])` 返回 unsupported，而对应 floordiv 返回 0..31。真实 IR 使用整数 div；不能无条件将 div 改名为 floordiv，因为负数语义不同。R4 应补类型明确的整数截断除法区间传播，检查零除与符号，并保留具体上下文的精确求值。表达式内 q 多次出现具有相关性，不能把松散区间上界当成精确工作量；该例 sub_idx 两轮次数分别为 q+1 与 64-q，应在迭代分析中保留关系。

## 4. 分组实施顺序及验收

### R1：统一语句出现位置与表达式身份（F03，连带核对 F08）

先处理已确认的通用错误。

设计要求：

- 语句的出现位置与 IR 对象身份分开。一个对象出现在两个执行位置，应有两个可追溯的语句记录；不能全局去重掉一次实际工作。
- census 与语义提取共用同一种访问顺序和位置规则，不能仅按节点类型从队列弹出“下一个”来猜归属。
- 每条操作、控制、访存记录指向实际语句位置；表达式仍可共享值身份，但表达式被哪个操作使用必须保留。
- 不因重复语句位置而重复建立变量定义，不把纯表达式共享误当成只执行一次，也不无条件展开指数规模的表达式 DAG。
- 表达式缓存/共享（若使用）必须包含生效变量定义、所属结构位置与访问版本等必要上下文；一个 IR 表达式对象在不同 Bind 状态下出现，不代表值相同。共享表达式压力测试应记录记录数与用时，并验证不出现指数膨胀。
- 新增位置索引/使用位置不得使用进程内指针作为公开身份；指针最多用作本次遍历查找辅助。新增索引、归属及同输入有效语义内容应能确定地 JSON 往返和冷进程重建。manifest 四例已揭示既有全局 stable_id/派生摘要存在跨进程波动，本轮单列已知问题，不要求借 R1 全量重写稳定 ID；既有同进程无关兄弟插入不改变稳定锚的合同仍保留。
- 同进程对象查找不能 fallback 到 Python wrapper 的 id。使用经本版本 FFI 验证的对象身份；若以 hash 分桶，桶内用 same_as 确认。同一对象不同包装、不同对象相同内容均有反例，不能以结构相等代替对象身份。
- 结构位置用于 occurrence 定位，不直接替代所有 stable_id。保留已有“插入无关前置兄弟不改变原操作 stable_id”的合同；对完全相同语句的多次出现使用明确的局部区分，并覆盖其作用域。旧 shared Call/不同 BufferStore wrapper 测试仍保留，新增同一个语句对象重复的测试。
- 新旧节点位置标识如何变化及哪些摘要受影响，必须和新 manifest 合同对齐。不得暗中让旧证据绑定新结构。
- 提取器版本和派生事实摘要应明确反映新遍历合同；旧证据只读展示，不能直接附着到重新生成的图。具体使用的字段在 manifest 完成后按中央合同确定，不再维护第二套版本字段。

改动范围预计为 census、语义提取索引与共享遍历工具；若需要更广合同迁移，补充审阅后再扩大。

建议接口分工（供设计审阅选择，不要求增加新的公开产品 API）：

```text
IR occurrence index
  statement occurrence = 结构位置 + 实际语句对象
  expression use       = 所属语句位置 + 子表达式位置/引用
  value definition     = 变量身份 + 生效作用域
        ↓
  census 与 extractor 读取同一份位置索引
        ↓
  operation / access / control 引用 statement occurrence
  call payload 引用准确的 expression use
```

词汇表仍负责“节点是什么”，位置索引只负责“这一次出现在哪里”。不要把它扩成第二个语义解释器。对不能归属的调用应产生准确的缺口记录，不能从全局 Call 队列取下一个，也不能把任何找不到的调用无条件挂到外层 Evaluate 上。调整 call 归属会涉及已有 payload conservation 检查，必须保留该检查并用嵌套同类调用反例验证。

最小实现形态拟为一个内部 `OccurrenceIndex`，由前端构建一次，显式交给 census/extractor；公开的 snapshot/census/bundle 返回接口不扩张。表达式索引记录对象及直接引用边，不重复展开共享子图；解释器继续使用原语义算法，不新增语义结果缓存/CSE。使用位置由“所属语句、根用途、操作数位置”明确传递，不能用公共表达式游标猜测：现有 if handler 自己遍历分支，语义 `_expression` 又早于默认结构访问，二者访问顺序本就不同。

已先做访问器可行性实验，结果否定了最初的简化设想：覆盖公共 visit_stmt/visit_expr 只观察到根 SBlockRealize，TVM 默认递归没有回调公共 hook。改为统一包装当前访问器已登记的 typed `visit_*_` 方法，可以观察 SBlockRealize/SBlock/For/SeqStmt，以及两个 Evaluate；128 次循环不展开。正式方案应采用经审阅的 typed hook 适配方式，继续由 TVM 枚举子节点，不另维护一张子字段语法表。覆盖现有语义 handler 时不得再次执行 handler；当前 TileLang 的方法清单依赖集中在单一适配处，并用测试检查漏访。

序列语句出现两次、循环体写一次执行多轮是不同概念：前者有两个结构位置，后者仍只有一个 body 位置，执行次数由循环工作量处理。测试必须防止新遍历器展开实际循环次数。

验收：四个最小反例、重复嵌套表达式、互斥分支、循环内共享节点；操作/访问/控制位置与实际节点逐项对应；14 个原失败测例至少不再出现原节点清单异常；新发现的后续阻断单列，不算端到端成功。FP8 调用 payload 错配先在此后复核，未知调用的语义注册另行审阅。

### R2：入口与编译产物归属（F02、F04、F05、F09）

F02 先保存每例函数清单、calling_conv、精确符号引用和真实 launch 顺序：

launch 数量按调用的出现位置与执行上下文判断，不能复用按对象去重的 post_order 数量作为实际调用次数。重复使用同一个 Call 对象、同符号不同 Call 对象、循环内 host launch、条件 launch 均列为反例；无法确认唯一执行关联则继续明确未支持。初次 capture 与 CapturedKernelIR.verify() 使用一致的关联规则。本轮不新增 host 动态执行解释器。

- 单个 device kernel 加非 launch 辅助函数：只有明确可证明唯一入口及调用关系时才支持；测试包含名称相近、无调用、重复调用的反例。
- 多个真实 kernel launch：当前单 kernel 分析保持明确未支持，报告各个 launch；不聚合线程/shared 属性，不取最大值伪造一个 kernel。独立拆分与整体组合属于后续方案，不能借本轮偷偷实现。
- 身份不明：拒绝并列出具体冲突。

F04/F05 属于测试基础设施，不是 TileSight 模型缺口。优先显式提供安全的未编译 builder / PrimFunc 测试入口，保留上游来源及输入、配置、ABI 对照。不得调用 forward 补信息，不改成 sm_90a 后继续提前 NVCC，不用伪造 GPU 返回值或异常拦截器作为安全保证。已知不安全工厂不重放。入口方案在执行前独立审阅。

已核对本版本 TileLang 的 JITImpl：lazy mode 的 `__call__` 仍调用 compile，只是不立即执行 GPU；`get_tir()` 才直接取得 PrimFunc。因此不能以“改成 lazy”代替安全入口，也不能指望后续 paired capture 的无 codegen lowering 控制已经发生的工厂内部编译。

F09 核对 WGMMA 的合法配置及原测试意图。若需要改测例参数，增加新 case 并保留原失败，不在相同 case ID 下换形状使之通过。合法编译配置无法取得则明确为编译失败。

验收：无 codegen、NVCC、GPU 执行的模型入口测试；实际 kernel 与 host 调用唯一匹配；多 launch 不被误接；测例来源和 ABI 可核对；原有四个代表性入口无回退。

### R3：copy 完成条件及依赖顺序（F01、F06、F11 中同步/版本类）

每种错误先列出中间 IR 的实际操作、受影响访问、同步事件和缺失关系。只补中间层已经存在且能解释的语义，不因 device 看见 TMA 就假定 copy 已完成。

- 区分 bundled arrival、managed copy completion、finite sync、access version 与普通依赖顺序。
- 分支互斥规则必须区分线程组分派和普通分支，并追溯条件中的变量定义，不能只检查表达式中是否出现 threadIdx 的显示名。凡本组实际触及的 graph 与 lowering 消费者，均用相同反例验证该区分；不得仅在一层改对而在下一层重新删边。
- 将生产、到达、等待、读写版本各自绑定到有来源的操作；同名 buffer 不能替代版本关系。
- 正例使用中间 IR 能给出完整关系的最小结构；反例缺 wait、缺 arrival、错误版本、跨 actor/跨轮的错误归属必须仍拒绝。
- 在上述反例中加入 shared buffer 别名、条件通过 Bind 引用线程轴、错误 barrier 身份、错误参与者集合与错误 parity/轮次。验证真实访问范围不相交的正例，但不能把线程范围不相交等同于 shared 访问不相交。
- 新增 device 同步映射、拆细 phase 或通用多 kernel 执行不在本轮默认范围。若某项只能这样解决，记录缺失信息并请求扩大范围，不继续局部打补丁。

验收：边及其来源可列出；不得删依赖、放宽 complete 检查或按 kernel 名称跳过。每个修复类别有原始失败复现、修复后目标阶段、错误反例、GEMM/GQA 流水回归。

### R4：工作量与 CTA 上下文（F07、F11 中 CTA/非均匀类）

沿必需工作量表达式追溯到常量、参数、输入值、CTA 坐标、循环状态。复用现有统一变量与递归迭代分析，不按变量名猜值，不重复为每个 CTA 建图。

参数齐全但求值失败才是解析问题；缺输入进入固定测例输入表。沿用已约定的同构流水假设和按计算量选择最重 CTA 的策略，并记录假设。非均匀投影现有 single-resident/single-wave 限制必须先查明具体 TileSight 组合条件，不直接删除条件。

先修已复现的整数 div 区间缺口；针对正/负被除数、正/负除数、包含零的除数区间、超出支持整数类型以及 div/floordiv 不等价的例子验证，浮点 div 不套整数规则。具体支持域在 R4 定案时列清。范围证明与真实逐迭代数值分别保存，不用较松上界覆盖原始表达式，也不通过放开未知值检查来继续。

首批拟限定为标量整数 dtype、正的整数常量除数，利用截断除法的单调性分别计算已有上下界。负被除数仍向零截断；负数/不确定/含零的除数继续按现有明确能力边界处理，不为跑本例扩展任意区间除法。浮点、向量 dtype 和无法证明整数边界不进入该新规则。该支持域不需要识别算子类别，且避免引入 INT_MIN/-1 溢出的新规则。必须保持具体整数精确求值原语义，并按上面的 q/sub_idx 关系验证实际迭代工作量。

独立静态核查确认现有链路已保存原根：`prepare_source_values` 将选定上界写入 extent/trip_count，但保留 `axis.source.details.extent_expr_id` 与 QuantityResolution；ContextualLoopBounds 重新精确求值，CTA census 与同步展开使用该接口。本轮不重写此模块。新增最小端到端反例：prepare 可记录松上界 95/maximum_workload，但 q=0 两轮必须为 1、64，q=31 两轮必须为 32、33，两者均合计 65，不能变成 190；删除或篡改原根/数量记录/摘要仍拒绝。整数区间另覆盖 `[-7,-1]/4=[-1,0]`、`[-7,7]/4=[-1,1]`、`[-3,-1]/4=[0,0]`，实现不能使用浮点中转的 int(a/b)。

验收：明确每个必需表达式的来源/值；不均匀反例选出最重 CTA；静态和显式输入两条路径均覆盖；循环边界、访存量与计算量不重复乘次数；记录运行时间与建图次数。

### R5：剩余调用与耗时（F08、F10）

F08 在 R1 后重新核对。对真实未注册 intrinsic 给出精确签名、读写效果、结果及资源语义，再登记中央映射；未知 extern 仍报告未知。

超时先定位：Argmax/Argmin 在 values_work，persistent GQA 在 tilesight_native。保留阶段计时，用有时限的采样栈或针对性计数定位；不能只加 timeout 或把 native 阶段直接等同搜索算法问题。若是重复求值/重复构图，可按不变语义复用；若属上游能力或搜索预算，则记录并明确选择，不无声降级。

验收：优化前后相同输入的结构/工作量/依赖/数值一致；记录总时间及热点变化；不启动无界分析。上游问题与 adapter 问题分开。

## 5. 验证与发布方式

每组计划独立审阅通过后才修实现，修改后独立代码审阅。共用验证只运行一次，后续只补变更影响的子集，避免重复全仓扫描。

1. 定向单元与反例测试：按各组要求。
2. 四个代表性测例相同输入回归：GEMM、GQA、GELU、Sum；保存结构、工作量、依赖、驻留来源、Timing、完整 latency 和各阶段耗时。
3. 本轮不涉及的四例应维持既有数值；若因为确认的解析错误必须改变，逐字段解释差异，不更新期望掩盖问题。
4. 全量产品测试、两个 wheel 的隔离安装与冷导入，复用 manifest 阶段未受影响的证据，只重测有变化部分。
5. 所有组完成后重新扫描冻结 272 项。逐项对账原 194 个成功项、78 个未完成项；分别列出恢复成功、进入后续阻断、仍不支持、真实编译失败、超时。
6. 联合路径用既有可匹配观测验证接线；旧记录与新配置不匹配应报告不匹配，不能假称 NCU 已重新采集。此阶段不重跑全仓 NCU/CUPTI。
7. 最终独立审阅实现、分类处置、所有结果变化、证据身份及未解决项。通过后按职责拆分提交，不把调查文档、manifest 和语义修复混为一个提交。

## 6. 尚待定案的问题

- F03 共享遍历器已完成实现及限定 CODE PASS，见 R1 代码审阅及验证记录；14 项均能重建语义图，其中 13 项语义评估 complete，FP8 indexer 进入依赖问题，不等于新增 14 项端到端成功。
- R4 首批整数 div 区间已完成限定 CODE PASS，原 causal persistent 测例已取得 Prepared；grouped GEMM 的状态求值缺口未因此关闭。
- manifest 整理及 R1/R4 集成：本地 1533 passed、272 skipped、280 subtests；四代表正式模型结果与基线精确相同，隔离 wheel 安装通过。尚未提交或推送。下一组依赖修复仍须单独设计审阅。
- R3 私有scalar排除与等价守卫证明已分别设计审阅、实施及代码审阅通过；远端124项影响范围测试、四代表无数值回退。shared-expert gate-up恢复latency，down进入跨CTA范围阻断，FP8进入工作量求值阻断；MLA仅完成调查，其他R3子项仍待设计，见R3集成验证记录。
- F02 多 launch 暂不分析；是否以后为每个真实 device kernel 建独立入口，需要另行决定。
- F01/F11 各子类能否仅用中间 IR 解决尚未全部取证，不承诺统一消除。
- F04/F05 安全 builder 入口的最小改动形式尚待审阅，不做通用 Python 解释器或编译拦截框架。
- 不因台账有明确分类就声称根因全部确定；每类的最终方案附真实失败例和反例后才能执行。
