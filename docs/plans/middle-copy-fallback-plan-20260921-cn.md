# Copy 缺少可靠 device 证据时的中间层意图回退方案

日期：2026-09-21。状态：只读设计，待独立 DESIGN REVIEW；本文件不授权立即实施。用户已批准调整方向，具体支持域仍以本方案审阅结论为准。

关联总方案：[中间层为主、device 可选增强](middle-device-fallback-integration-plan-20260921-cn.md)。kernel 级 optional device 由另一子项负责，见 `optional-device-context-plan-20260921-cn.md`。不重新处理 R1、R4、已完成 R3 guard/scalar，不扩展 MLA 版本、FP8 值求解或 shared-expert down 越界范围。

## 1. 目标与非目标

不再因为没有最终 device copy 证明，就把可解释的中间层 copy 意图无条件挡在 `request_gap`。对首版明确支持的请求，选择一套完整的中间层 **transport + completion** 建模合同，成本、同步、访问版本、报告共同消费；标明这是模型假设，不声称确认了实际 lowering。

本轮没有可靠的逐 copy device origin/completion 接口，因此任何新接受请求都只能标记 `middle_ir_assumption`。kernel 的已采用 device threads/shared/机制摘要不等于某个 operation 的 copy 证据；`device_execution != None`、kernel 内存在 TMA、op 名字或 CUDA 字符串均不能升级来源。未来逐 copy 证据接线必须另行审阅，不能预留一个未经验证的任意字典入口。

回退并不补造 wait、publication、barrier 身份、版本覆盖或实际执行顺序。缺失这些事实仍拒绝。首版不做分区 managed copy、任意 elected lane、cluster/multicast、多个 leader 的工作量重解释、后续 pass 隐式补 barrier、展开 BufferStore 的 copy 归属、device 逐指令关联或万能同步 fallback。

## 2. 已核实的当前接线与根因

| 位置 | 当前行为 | 本轮要改变的责任 |
| --- | --- | --- |
| `model/graph/transfer_requests.py` | managed copy 一律 `managed_copy_actual_completion_unproved`；TMA `emit_arrive` 一律 `tma_bundled_arrival_unproved` | 从“缺实际证明即拒绝”改为统一意图选择与具体支持域诊断 |
| `model/backends/tilesight/periodic.py`、`native.py`、`source_pipeline_costs.py` | 三个公开入口在调度/成本前调用上述 guard | 全部校验同一 selection，不保留旁路或各自猜协议 |
| `model/graph/synchronization.py` | 第四入口逐动作调用 `request_gap`；已有 `cp_async_issue` 分支，但 managed copy 没有映射到它 | 读取 selection 选择 protocol，后续仍执行完整同步/数据证明 |
| `model/graph/copy_groups.py` | 已有 issue/commit/wait/publish 状态机；wait 不等于发布；空 commit 占 ordinal | 复用而非新建队列或改成逐 copy 等待 |
| `synchronization.py` TMA 分支 | barrier/slot/expected 已读取；`arrival_members` 始终空 | 仅对支持的 bundled arrival 填准确选举代表集合与贡献 |
| `model/semantics/extract.py` | managed 全局到 shared 已保留 `requested_transport=cp_async`；TMA 为 `tma`；保留 emit_arrive/leader_scope 参数 | 不改写中间事实为 actual transport；选择是独立派生层 |
| `model/lowering/cache_projection.py`、`topology.py` | 消费 requested transport 形成 cache binding / transfer 标签 | 受影响 op 必须经过中央 selection 核对，不能成本仍独立选另一个机制 |
| `model/api.py:SourceTileSightProfile.payload` | 集中构建 `report_facts` | 输出实际被消费的 selection 与摘要，不能报告时另猜 |
| `report/adapters/source.py`、`report/perfetto.py` | assumptions 主要来自 native / best / value_analysis；sync.assumptions 不保证透传 | 显式把 copy selection 加入结构化表、假设和 Perfetto 元数据 |

旧 `unproved_transfer_requests` 还有必要的防护：不能用一个 CTA/线程绑定证明全 launch 不活跃；保存的 prepared 值上下文不能换参数后继续使用。迁移选择逻辑时必须保留，不是把函数替换为 `return ()`。不活跃请求继续保存原事实和 inactive 原因，不选择异步路线，也不污染 active 隐式/显式 commit 协议。

冻结台账 `docs/validation/middle-device-failure-inventory-20260921.json` 的 F01 为 23 项：16 仅 TMA bundled arrival，5 仅 managed，2 两者兼有。这是原始错误分组，不能承诺 23 项都会取得 latency。

## 3. 中央选择记录与生命周期

建议集中 owner 为 `model/graph/transfer_requests.py`（如需更名只保留一个 owner），配一个纯数据合同 `contracts/source/transfer_modeling.py`。这是意图选择器，不是第二套解释器/地址求解器。

概念接口：`resolve_transfer_modeling(source, binding_context) -> TransferModelingPlan`。返回不可变、确定性、可复算记录；所有消费者使用同一个 plan，或对同一输入重算并检查相同 digest。不要把使用过的记录放进模块全局缓存。

plan 至少包括：

- 已绑定 semantic、resolved schedule、quantity/input context 的身份及 selector 合同版本；不得只用 kernel 名或 op ordinal。
- 每个受管理 copy/TMA op 的 operation ID、access IDs、原请求、适用 source fact IDs、phase IDs（可由现有 PhaseFactIndex 投影）。
- `status = selected / inactive / unsupported`；selected 的 `basis = middle_ir_assumption`，`device_evidence_status = not_adopted`，原因 `no_reliable_per_op_device_evidence`。
- 成对的 `transport` 与 `completion_protocol`；managed 为 `cp_async + explicit_commit_wait_cta_publish`，TMA 为 `tma + explicit_mbarrier_wait_with_bundled_elected_arrival`。既有不带 emit_arrive 的 TMA 保持显式到达合同。
- 执行域约束、leader scope 的原参数/默认来源、barrier/slot 表达式根、证据 IDs、未支持原因；不把动态 CTA/iteration 的一个代表值固化为全 launch 事实。
- assumption 文本/稳定代码及 selection digest。inactive 必须有可验证的全上下文不活跃证据，而不是仅 `active=False`。

selection 是“选哪个模型”的资格，不是同步已完成的证明；selected 后仍可能因缺 wait、版本缺口等停止。同步实例化在现有有界 actor/iteration 遍历内验证具体参与域、barrier slot 和 generation，SyncAction 保留 selection/evidence 引用；动态参与者实例不由成本层再算一套。

最小集成策略：不改写 `SemanticAccessFact.requested_transport`，不伪造新的中间 IR 事实。仅把派生 plan 显式传至 sync 和成本绑定；既有成本读取 requested_transport 的入口对受管 op 用 plan 的选定值，并断言与原请求、读写作用域一致。选定值与原请求一致也必须记录消费，不允许仅修改 sync 而成本“碰巧还是一样”。针对受影响路径检查 topology/cache binding/transfer Timing 最终采用值。普通非目标 copy 保持原路径，本轮不做全产品 transport 重构。

plan digest 必须进入相关同步/成本/periodic context 身份校验；native 不能接受缺此证据的旧“complete” projection 或不同参数的手工 supplied projection。已有 data/projection/sync digest 校验保持。历史不含新 plan 的保存 bundle 可以重算派生 plan，但不能把历史 Timing 追认为新模型结果；历史纯报告只读展示并标记字段未提供。

optional-device 已选方案 A：整层 device 未采用时 `device_execution=None`，另有中央 KernelExecutionSelection/捕获证明，而非伪造 device 对象。copy plan 与其正交：adopted 和 not_applied 两种 kernel 情形均可以采用相同的中间 copy 假设；copy 不负责再次验证 host/device 关联，也不能绕过该子项的 capture 完整性验证。

若需要在 PreparedSourceAnalysis 保存该 plan，应与 optional-device 子项合并一个明确字段扩展；copy 不占用或改义 kernel device selection 字段。协议/JSON 版本变化依现有中央 contracts/manifest 规则处理，禁止创建第二套来源 hash 或随意重写旧 manifest。

## 4. Managed copy 的首版支持域

适用：已登记 `tl.tileop.copy`，`no_implicit_async_commit_wait=1` 且已证实 global→shared/dynamic_shared 的中间层意图。没有此属性的普通 copy 不因此自动变异步。

首版沿用已有 **完整 CTA、单一 uniform actor** 协议范围：

1. 参与线程域完整、有限、当前控制可求解；不支持部分 actor/分区线程 managed copy。不得把分区复制重新命名为 actor:generic。
2. 每个 copy 映射为 `cp_async_issue`，唯一 Work owner 仍是该逻辑 copy。commit/wait/publication 是控制，不增加搬运字节；issue 的 completion 与原 op/phase 一一归属。
3. 复用现有矩形访问证明与存储身份检查，slot/alias 必须可核对。不可证明的非连续范围保持未支持，不改成整个 buffer 矩形。
4. 同组多 copy、空 commit、wait(N) 留下最新 N 组、轮转 slot 均由现有 CopyGroups 处理。wait 不隐式 commit；barrier 不完成在途 copy；wait 不代替跨线程 shared publication。
5. 缺 commit、wait 不充分、缺完整 CTA storage barrier、提前读/复写、未完成组退出、隐式/显式 commit 混用仍返回具体诊断，不再被旧 actual-completion 总 guard 掩盖。

截取点后 TileLang 可能插入 publication barrier，已有调查也确认此事；这不是本轮自动补边许可。当前 IR 没有、也没有本轮批准的明确合同证据时仍报 publication 缺口。不得因 barrier 插入“通常会发生”而输出 complete。

## 5. TMA bundled arrival 的首版支持域

### 5.1 已读上游依据

固定本地源码 `../tilelang-v0.1.12-source/`：

- `src/cuda/op/copy.cc:213`：显式 leader_scope_threads 必须为正整数且 32 的倍数；未指定则取 `lower_args.thread_bounds->extent`。
- `copy.cc:2068`：emit_arrive 在 producer 中增加 arrive；producer 整体处于 `MakeTmaLeaderCondition(GetLeaderScopeThreads(...))` 内，不是 actor 所有线程各到达。
- `copy.cc:44`、`src/tl_templates/cuda/intrin.h:92`：条件为 shuffle_elect(H)。对 H>0，选举 warp 满足 **canonical warp index % ceil(H/32) == 0**，该 warp 中选一个 lane。并非按 actor 起点重编号，也不能宣称 elected lane 固定为 lane 0。
- `src/transform/lower_tile_op.cc:1527`、`src/transform/common/pipeline_utils.h:121`：默认范围由当前控制下 threadIdx.x 的 const-int bound 产生，不是永远整个 CTA 的线程数。
- `tilelang/language/copy_op.py:239`：TMA load 是 user-managed synchronization，producer 没有隐式 wait。
- `copy.cc:2574` 的 im2col 路径类似但当前 catalog 没有给 im2col 登记 tma_submit。本轮不因此扩展 im2col 语义或把所有 memory operation 都当 TMA。

copy.cc SHA256：`0c528350d7222e89b6c1757f713f4fcfb194450af7607db4f22f401e9c4a9f88`；intrin.h SHA256：`88a8b7ec73c833f94bde974932a515b715138ed155c9702b2d2cb3c02b1203ec`。只读源码用于限定模型规则，未运行这些 lowering/codegen，不能当真实本次 op 的 device 证明。

### 5.2 选举、参与者与工作量

首版只接已登记 `tl.tileop.tma_copy` 的 global→shared load、明确 completion barrier 与 `emit_arrive=1`。cluster/multicast、TMA store wait、其他未注册 TMA producer 不借此获支持。

初始有限范围建议：一维 threadIdx.x；可证当前操作参与集合为连续完整 warp 区间；无残缺 warp/数据相关分歧；H 为正的 32 倍数；域与 canonical 选举组边界对齐。这里“一维”按 **thread_binding 的 tag 与非退化轴** 判断，允许同时声明 extent=1 的 threadIdx.y/z，原坐标仍保留在 ActorThreadDomain/SyncAction 中；不因轴记录数量大于一拒绝，也不根据 tx/tk/tn 等显示变量名认轴。复用现有 partition/prove_thread_coordinates 和绑定身份工具，只在已证坐标域上判断此范围，不另建线程解析器。默认 H 仅在可证当前控制 bounds 且其范围与实际参与集合一致时采用；不能用 guessed actor size。非退化多维线程、范围不连续、缺 thread binding、默认 bounds 不可证明时明确拒绝。

首版进一步限定 **每次逻辑 TMA op 恰好一个选举组**，避免只增加多组 arrivals 却仍按一次 tile Work 计费。显式 H=32、actor=128 的已知四组选举不是未知，但也不能算一个 arrival 或 128 arrivals；先报告 `multiple_tma_election_groups_not_modeled`，不偷偷扩展重复发射/工作量合同。后续支持多组须同时证明各组 payload/slot、Work multiplicity 和 arrival，另行审阅。

在支持域内，完整 actor 仍拥有逻辑 tile copy；`arrival_participating_coordinates` 用该选举组的确定性代表坐标表示一个 **抽象选举身份**，不表示观察到了真实 lane。代表不能用于推导地址、parity 或“同一个硬件 lane 必然再次获选”的数据语义。barrier/slot、copy地址/形状等必须对选举候选 lane 保持一致（由现有值/访问证明核对）；不一致则拒绝。不得用代表 lane 的一次求值覆盖其他候选。

为了不让每线程 arrival ordinal 错把“不同次可能选不同 lane”当强事实，首版要求同一 barrier 代际的该选举域身份稳定、成员固定、无 lane 级分歧；抽象代表只承担该域一份 arrival token。对同域 explicit 全员 arrival 与 bundled arrival 混用、域随迭代变化、合并后 contributor 重叠等不能凭代表去消重，继续拒绝或要求原有代际证明完整。不得放宽已有 count/overlap/parity 检查。

### 5.3 接入现有 mbarrier 代际

`tma_submit` 仍产生原 issue/completion。新 selection 使 arrival_members 为一个有效选举代表，contribution_count=1。保留 barrier buffer/slot、expected_arrivals、iteration 与 source evidence。把此次 TMA completion 及同 barrier 当前待通知 transfers 纳入既有 generation join，然后由显式 wait 的正确 parity 释放消费者。

实施前补充确认：现有 synchronization validator 对 elected TMA 已限定 expected_arrivals=1。本轮保留这条合同，因此首版进一步只支持同 barrier/slot 的单一固定选举域及 expected=1；多个独立 producer 域各贡献一次、expected=2 的情形仍明确未支持，不借本轮扩展跨域代际协议。该范围是中间层模型限制，不是对 kernel 合法性或实际 device 到达行为的断言。

合并多个 TMA producer、最后一个 emit_arrive 的情况要覆盖：前面 producers 的 completion 都被最后一次到达绑定；不能只等待最后一个 copy。**本 generation 纳入的每一个 TMA producer 都必须分别满足单选举组、选举域稳定和 payload/地址/形状/barrier-slot 对候选 lane 一致的限制，包括 emit_arrive=0 或未指定 emit_arrive 的前项。** 中央 selection 必须列出并验证这些前项及其证据；末项的合格 selection 不向前传递资格，既有无 bundled arrival 路线不能成为绕过前项检查的旁路。只有所有纳入项均通过才可把它们的 completion 合并进此 generation。任一前项未证明时，拒绝整个拟议 generation 的完成证明，并保留具体 operation 原因。

emit_arrive=0/缺省本身不产生 bundled arrival；未加入这种合并 generation 的既有请求继续依靠原有显式 arrive。无 wait、错误 barrier/slot/parity、expected_count 不匹配、未覆盖的读版本/覆盖写、未到达 transfer 退出均保留拒绝。单个 wait 控制事实存在不等于访问版本证明成功。

没有显式 WS partition 但存在支持的 uniform TMA+wait 时，可复用现有 full_cta 展开入口；这只改变进入现有有限解释器的资格，仍需完整线程域证明，不新增另一个同步求解器。不支持的域/循环/事件预算不会因回退而自动通过。

## 6. 四入口、成本与报告的一致性

四入口必须同时迁移，避免 native 尚拒绝而 sync 私自接受，或 supplied periodic complete 绕过新选择。每个被激活的目标 op 必须有 selected 或具体 unsupported disposition；所有已知 dormant op 有 inactive 证据。异步路由识别也消费 plan，而不是继续以 `request_gap != None` 混同“是请求”和“必须拒绝”。

新接受 copy 默认走已有 finite sync → event phases → access-version proof → 官方成本/合法 periodic folding 链。若旧 annotation 路线绕过 finite copy 协议，首版强制目标请求进入这条已验证链；不把“已有 periodic annotation”当成 commit/wait 或 elected arrival 的证明。调度预算和不支持 folding 保持原行为。

成本必须使用同一 selected transport / completion 成套配置。验证 cache binding、transfer 标签、资源 Timing、event completion 的 selection digest 一致；一个 copy 只计一次 Work，控制节点不重复计费。不新增定标，不乘线程数补成本，不把异步 transfer 改成同步串行以逃避数据依赖。

JSON 最小出口：`SourceTileSightProfile.payload().report_facts.transfer_modeling` 保存 plan、per-op selection、消费 digest 及动态 sync 证据引用。记录在后续 unsupported 结果中也要可见，避免用户只能看到旧总错误；保存完整 JSON 不能只输出一句 assumption。报告从已消费记录投影并验证身份，不重跑选择/同步来覆盖结果。

展示改动集中于已有出口：

1. `report/adapters/source.py` 把 per-op 记录转换为 `transfer_modeling` 表，假设列含 operation、机制、完成协议、来源、未采用 device 原因、证据/限制；assumptions 合并同源摘要。
2. `report/html.py` 显式加入表标题及 `_AUDIT_GROUPS`（该列表不是自动遍历全部表）；`report/summary.py` 的假设详情读取同源摘要。不要只新增 CSV 表而 HTML 实际不可见。
3. `report/perfetto.py` 顶层 tilesight metadata 显式保留 transfer_modeling/assumptions；按 existing phase→operation 映射给 phase/resource slice 及有限成本记录附 selection IDs。无时间 placement 时仍在元数据可查，不虚构执行时间点。
4. 复用现有 JSON/CSV renderer 与 escape；不增加新 dashboard。report/joint 数据只保留同源模型假设，runtime 测量没有逐 copy 关联时不能自动把假设改成 actual evidence。

旧报告未提供该字段可继续只读展示“未记录”，不得倒推 device 已采用。新结果声称 fallback 时，缺 records/digest 或成本与同步 selection 不符必须校验失败。新字段版本/解码规则由中央合同统一实现，测试覆盖冷 JSON 读取，不依赖内存活对象。

## 7. 正反例验收

### 正例

- 完整 CTA managed 同组两 copy→commit→wait(0)→CTA barrier→读；两 copy 唯一 Work owner，各 completion 都约束 wait。
- 两组 wait(1)、空 commit、不同/轮转 slot；保留最新组，只有完成且发布的范围可读。
- TMA 128 线程区间 [0,128)，默认 H=128；及分区 [128,256)、可证当前 bounds H=128：各一次抽象 elected arrival，而非 128 次。
- 上述正例带 extent=1 的 threadIdx.y/z，或把 threadIdx.x 显示名改为 tk/LaneX：选择与计数相同，完整坐标/axis证据保留；任一 y/z 改成非退化轴则按首版多维未支持拒绝。
- 两 TMA 共享 barrier，只有末次 emit_arrive，随后正确 wait；两项各自单选举组且各自 payload 对候选 lane 一致，generation 含两个 completion 及双方 selection 证据，Work 不重复。
- 显式 H=32 且恰好一个完整 warp；emit_arrive=0 + 原显式 arrive 继续旧行为。
- 原请求因常量 false/可证零轮不活跃：不改变 active copy 路线，不污染 implicit/explicit commit 混用检测；changed inputs 要求重准备。
- 完整 JSON encode/decode 后 plan digest、selection、SyncAction arrival集合、generation completion/证据相等；cost/sync消费证据及报告三出口一致。

### 必须仍拒绝或不升级来源的反例

- managed 缺 commit、缺 wait、不足 wait、barrier-only、wait-only、错 slot/alias、提前消费或覆盖、分区 actor、不可证非连续范围、隐式/显式混用。
- TMA 缺 wait、错误 barrier/slot、parity/轮次错误、expected arrivals 与选举数不匹配、同域重复贡献、merged producers 漏掉先前 completion、数据版本未覆盖。
- 同 generation 前项 emit_arrive=0、H=32/actor128（四组选举），末项 emit_arrive=1、H=128/actor128（一组选举）：即使末次 arrival 和 wait 数量表面匹配也必须拒绝，具体归因前项 multiple_tma_election_groups_not_modeled。再测前项候选 lane 的 payload/slot 不一致、末项一致，不能由末项担保前项；前项未指定 emit_arrive 的变体结果相同。
- H=32/actor128 已知四组：不能当1或128 arrivals；首版多组工作量合同未实现，明确未支持。非对齐 actor [32,96) 与 H=64、残缺 warp、线程相关 slot/地址、动态/未知 H、多维线程、默认 bounds 不可证、随循环变化的选举域。
- 只有 kernel TMA 摘要或 device context object，没有 per-op origin：仍是中间假设；不产生 actual/device_confirmed 字段。损坏/冲突的来源身份不能以 fallback 掩盖。
- unknown extern、ordinary copy 无 managed 属性、未登记 im2col、cluster/multicast，不因“看起来像 copy”获此合同。
- 任一入口收到旧 supplied complete projection、不同参数/CTA绑定、篡改 selection transport/protocol/digest：仍拒绝；完整证明不能靠报表改字段补齐。
- report-only 冷载入不能回调模型；HTML/Perfetto 不可遗失假设，也不可把 elected代表坐标标成实测 lane/真实指令。

测试迁移应把 `test_transfer_request_acceptance.py` 与 `test_managed_copy_groups.py` 旧的总 guard 期望改成具体支持域/协议检查，保留原反例强度。新增中央选择、TMA选举、报告集成独立测试；覆盖 `test_source_synchronization`、source async/pipeline/data/finite costs、cache transport 及 JSON/report 相关集合。不能仅删除失败断言。

## 8. 23 项分组重放 gate 与四代表

先从冻结 bundle 做 CPU-only selection/sync/data 定向，不重 lowering、不跑 latency。分组逐 op 保存选择、leader/参与者、commit组、barrier代际、访问版本与新诊断。初版支持域内请求不再被两个旧 request_gap 无条件拒绝；域外请求换成具体缺口是合理阶段推进，不算 complete。

主 session 只读摘要 `/home/ang.gao/r3-dependency-20260921-gm3eBN/frozen-copy-requests.json` 记录本批请求未显式给 leader_scope_threads，须证明当前控制域默认值；线程记录保留 extent=1 的 y/z（gemv 的显示名为 tk/tn/tz）。这不是可直接写死 H 的证据，验收必须按上述 tag/非退化轴及当前控制 bounds 规则逐项核对。

**仅 TMA（16）**：attention-bwd-f16-s8192-h16-kv16、attention-bwd-f16-s8192-h16-kv4、attention-decode-nosplit-f16-k8192、attention-mha-paged-decode-nosplit-k8192、attention-paged-decode-nosplit-k8192、attention-sliding-f16-s8192、attention-sliding-varlen-s8192、bmm-fp8-b1-8192、conv1d_pointwise_kernel-explicit-f16、conv2d_1x1_kernel-explicit-f16、deltanet-decode-fp32-b64-h16-d128、gated_deltanet-decode-fp32-b64-h16-d128、gated_deltanet-decode-native-b64-h16-d128、gla-decode-fp32-b64-h16-d128、unmapped-gqa-wgmma-prefill-8192、unmapped-mha-decode-nosplit-8192。

**仅 managed（5）**：bmm-f16-b2-8192、gdn-dh-segment-boundary-scan-tl-s8192、gemv-smallbatch-m1-n2048-k8192、gemv-smallbatch-m2-n2048-k8192、unmapped-gemm-basic-f16-8192。

**两者兼有（2）**：deltanet-decode-native-b64-h16-d128、gla-decode-native-b64-h16-d128。要求两个协议分别覆盖，TMA 成功不能掩盖分区 managed 缺口。

定向稳定后由主 session 一次统筹安全 fresh capture + 正式模型回放，复用 `tools/scan_middle_ir.py --case ...` 固定输入/目标/超时；遵守已知 builder GPU/提前编译阻断，不临时改 kernel。每项报告 semantic、selected/unsupported copy、sync、data、cost、latency 阶段和耗时；保留完整分母 23，区分 complete、进入后续阻断、原范围外、编译失败和 timeout。不要以23旧错误消失声称23成功。

与 optional-device 合并后统一跑 GEMM `gemm-ws-f16-8192`、GQA `gqa-ws-f16-s8192-h16-kv4-d128`、GELU `gelu-regcopy-bf16-67108864`、Sum `sum-simple-f16-8192x8192`。比较 IR、Work、依赖、resource/Timing、驻留来源、latency 和报告；未受影响字段精确不变，新增假设/记录差异逐字段说明，不改既有期望藏回退。runtime/joint 冷合同验证确认没有把模型假设提升为测量证明，不新增 NCU/CUPTI。

全套/wheel gate 与主 session 共用，只跑一次最终冻结源码；独立 CODE REVIEW 必须核对四入口、成本一致性、选举与版本反例、三种报告出口和真实分组记录。任何需要新增同步语义、更多 leader 工作量或 device origin 的问题先停在方案，不为了凑成功数扩展实现。
