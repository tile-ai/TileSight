# 第 2 步：显式同步与异步完成关系

状态：v0.2 独立设计审阅 PASS，含已有周期路径的过渡合同。本步骤不增加 cost model，不读取内核编译产物。
版本：v0.2，补齐事件、代次汇合和正式消费合同。
前置：[第 1 步](validation/gqa-stage1-access-code-review-20260910-cn.md) 已 CODE PASS。

## 已确认的事实与缺口

固定 TileOps 7435f741、TileLang 0.1.12 的高层接口源码和真实 TIR：

| 原语/属性 | Python/TIR 的含义 | 目前保存情况 |
|---|---|---|
| `T.alloc_barrier` → `SBlock.annotations.barrier_init` | 每个 barrier slot 的到达人数；键是 buffer.data 身份 | 尚未保存初始化人数 |
| `T.tma_copy(..., barrier=...)` | global→shared 仅发起搬运，使用给定 barrier，调用本身不等待 | 工作量/访问已保存，但 barrier annotation 未保留 |
| `T.wgmma_gemm` | 显式异步计算，无隐式 wait | 形状/访问已保存，候选 action 当前误统一声明 synchronous |
| `T.mbarrier_wait_parity` | 等待指定槽位当前轮次完成 | token/index/parity 表达式已保存，未解析配对与轮次 |
| `T.ptx_arrive_barrier` | 高层 IR 中的 barrier 到达 | buffer load 身份已保存，未解析到达人数和代次 |
| `T.named_barrier_arrive` | 一侧到达后继续执行 | ID、总人数已保存；不能当成双方均等待 |
| `T.sync_threads(id, count)` | 到达并等待 named barrier | ID、总人数已保存，未与 arrive 联结 |
| `T.wait_wgmma(n)` | 约束该 actor 尚未完成的异步组数 | 参数已保存，尚未解释完成队列 |

库接口的含义取自所用 TileLang 版本，属于版本化原语合同，不从某个 kernel 的 CUDA/SASS 反推。
`wait_wgmma` 的参数不能当作某一条矩阵乘的编号。
已核对所用版本的 `language/gemm_op.py:201`：显式调用设置 `wg_wait=-1`；
`cuda/intrinsics/macro/wgmma_macro_generator.py:283–356` 的 SS/RS helper 均在 tile 内循环后提交一次，
只有 `wg_wait>=0` 才等待。故本版本的显式 WGMMA tile-op 对应一个提交组，不论内部矩阵指令数量。
保存的库接口源码见 `artifacts/gqa-dense-ws-20260910/stage2-source-contracts`。
这是解释原语含义的版本证据，不是从 kernel 编译产物抽取指令或性能数据；其他版本若改变此合同应显式报告。

8192 首例：1 个活动 producer warp（32 threads），2 个 consumer warpgroup（各 128 threads）。
初始化人数：Q ready=32；K/V ready 每槽=32；K/V free 每槽=256。
Q 的两片是两个 consumer 的不同行；K/V 的两槽才是循环复用。
这些名字仅用于此表说明，代码只使用 buffer、expression、actor 和 region 身份。

## 最小信息补齐

1. 在访问 SBlock 时，保存 barrier_init 的 buffer 身份及逐槽计数表达式。
   优先使用现有 `SemanticAnnotationFact`：key 定义为版本化原语属性，target 指向 barrier buffer，
   value_expr_ids 按 slot 顺序保存计数。不将任意 TVM object 转成字符串再解析。
2. 在处理显式 tma_copy 时，将 barrier annotation 保存为
   `PrimitiveArgument(name="completion_barrier", role="synchronization",
   semantic_fact_ids=(barrier_buffer_id,), value_expr_ids=(slot_index_expr_id,))`。
   buffer 与 slot 的位置合同固定，并保留原 call/annotation occurrence。
   此处 BufferLoad 是 barrier 句柄选择，不新增数据 load，不能给搬运多加 8 bytes；索引使用正式 expression。
3. 在现有 `semantic_callees` 原语表统一声明同步/异步协议，消费者按协议查询，
   不在多个文件新增字符串识别表。普通 copy/gemm 保持同步合同；显式 tma_copy/wgmma_gemm 声明 issue。
   不按 kernel 名字选择规则，也不把所有 T.serial 中的操作变成完成后再执行下一项。
4. 线程参与集合复用第 0 步的 thread-domain 证明；公开查询集合/人数，不另写变量名或 role→人数猜测。
   只对有明确源代码线程域的操作计算参与人数。无证明时输出未解析原因。

新语义必须在 strict codec 中可往返。原有数据操作数量与工作量不因同步元数据增加而增加。

## 同步解释接口

新增只读 `SourceSynchronizationPlan`，作为现有 semantic/schedule 的同步关系解释，不是另写 GQA 模板。
其中每条记录引用现有 operation、control、phase、region 和表达式身份，并保留证据。

```text
BarrierContract
  cta_scope_id
  barrier_buffer_id
  expected_arrivals_by_slot
  source_annotation_id

ActorThreadDomain
  actor_id, axis_ids, participating_coordinates, evidence_ids

SyncAction
  control_or_operation_id, phase_id, actor_id, region_id
  kind: async_submit / arrive / arrive_and_wait / parity_wait / group_wait
  engine_or_barrier_identity
  slot_expr_id, parity_expr_id, participant_domain_id, contribution_count
  expected_arrivals, pending_group_limit
  iteration_context, evidence_ids

PipelineEvent
  event_id, source_fact_id, source_phase_id, actor_id
  endpoint: issue / completion / wait_entry / release
  iteration_coordinates, evidence_ids

BarrierGeneration
  generation_id
  cta_scope_id, barrier_identity, slot, generation_number, parity
  expected_arrivals, arrival_event_ids, contributor_domain_ids
  async_completion_event_ids, waiting_event_ids, release_event_id
  bootstrap_source_ids, status, evidence_ids

CompletionConstraint
  source_event_id, target_event_id
  iteration_relation
  reason, evidence_ids

SourceSynchronizationPlan
  semantic_digest, bound_schedule_digest
  contracts, actor_domains, actions, events, generations, constraints
  fact_dispositions, bootstrap_conditions, unresolved, assumptions
  synchronization_status, backend_projection_status
```

所有约束端点引用 `PipelineEvent`，release 可以成为后续 issue 的前驱。
wait_entry 表示遇到等待，release 表示等待解除，两者不合并。
BarrierGeneration 的所有到达贡献和关联异步完成是 AND 条件，不是候选 OR 配对。
要求到达数与实际贡献数分开：本例 named barrier 要求 256，每组贡献来自各自线程集合的 128，
不能把两个参数 256 当成两次 256 的贡献。
named barrier 身份是 `(cta_scope_id, id)`；count 是该身份的合同，冲突时报错，不能用 count 分裂成两个 barrier。
mbarrier 身份来自 buffer，slot 和 generation 单列；所有输入及汇合输出事件可寻址、有原始事实与轮次来源。
没有收齐参与者或 transaction completion 时，不生成“已满足”的 release；初始可通过的 free 等待需要 bootstrap 证据。

事件不是新 workload；一个异步 operation 的 issue 与 completion 共用同一份计算/访存工作量。
零工作 join/wait 只是依赖连接点，不新增吞吐成本。精确同步指令开销不在本步建模。

现有 `ResolvedDependency` 没有 issue/completion 端点，不能用普通完成依赖强行表示发起顺序。
本步骤保存类型明确的同步约束；第 3 步将其与数据需求一起投影到 TileSight 的 phase/dependency/token。
官方 `Dependency.min_delay=0` 可表达发起顺序，默认 completion delay 可表达结果可用；
多个释放者使用带来源的零成本汇合点。不能把一个 consumer 的释放当作全部 consumer 已完成。
具体 backend 事件展开由第 3 步审阅，不能在第 2 步用通用完整时间入口掩盖尚未接线。

这里的 `min_delay` 是官方底层 periodic DAG 字段；官方 new API 前端通过 start/done 事件与 lag 表达关系，
再降低为该字段。wait/join release 可映射到带来源的零工作节点，不要求 TileSight 前端新增 release 枚举。

### 唯一消费入口

`build_source_synchronization_plan(source_dag)` 消费已经值绑定的同一 bundle，不按名称重提操作，
输出绑定 semantic 和 schedule digest；后续输入变化需要重新生成，不能复用旧配对。
本步输出还包括完整 actor 局部推进：异步 issue 后可继续，同步 completion 后可继续，wait release 后可继续。
这些是源语义约束，不是硬件执行 trace。

第 3 步的正式流水投影同时消费这个计划与已有访问/状态事实。
原 521 条静态依赖**不能直接与新同步边取并集**。它们是需解释的访问需求/来源证据：
涉及异步生命周期的 RAW/WAR/WAW，要依据 token 代次和数据版本落实到正确的事件实例与端点；
不涉及异步的普通依赖仍使用原有通用规则。
每条涉及异步的旧静态关系有明确 disposition（由哪些实例约束落实、被证明不相交、或仍未解析），
不能删除后不作说明。已由同步计划拥有的控制关系不再通过旧 paired_control_ids 按跨 actor 源码顺序另造边。

第 2 步序列化输出可供第 3 步直接消费；`synchronization_status` 与 `backend_projection_status` 分开，
后者在本步仍为 pending。正式时间入口遇到显式异步且尚未完成事件投影时必须返回明确 unsupported，
不能按普通串行 DAG 返回完整时间。普通同步 kernel 继续走已验证的正式入口。
这不是用户手选的新模式，也不是只存在于导出报告的旁路。

过渡合同：冻结 GEMM 本身也使用显式异步原语，且已有正式周期投影，不能因新增同步接口一概拒绝。
已有已审阅周期路径可以继续服务，但必须引用当前输入 digest，并覆盖当前显式操作及相关同步/复用控制，
没有新增未解析同步；仅有 `status=complete` 或一个正的迭代次数不够。
这项检查依据结构与来源覆盖，不按 kernel 名称豁免。没有这种已验证投影的显式异步图返回
`async_projection_pending`，禁止从无 periodic annotation 自动退回串行完整时间。
第 3 步接入新同步约束时仍验证已有简单周期路径的数值与工作量，不能静默改变老路径或基线。

## 解释规则

### TMA、ready 与 free

- 同一个 barrier buffer/slot 的到达人数满足初始化计数，同时与该代次关联的 TMA 完成后，ready 才满足。
- slot 与 parity 仅是代次的编码，两个相同 parity 不等于同一代次。保留循环坐标和代次关系。
- 初始 barrier phase 按库合同为 0；首轮 free 等待反相 parity 可立即通过，应记录 bootstrap，不添加虚构 producer。
- free 的下一代需要所有参与 consumer 的完成后到达。通过 slot 的索引和轮次复用证明容量，不直接读取 buffer.shape[0] 当 pipeline stages。
- Q 的两个行分片与 ring slots 分开：前者是空间划分，不生成复用 credit。

### named barrier

同一 CTA 的 ID 与要求到达人数确定 barrier，先按 actor 局部顺序解释各次到达/等待，再匹配代次。
`sync_threads` 既贡献本组到达，又等待其他参与者；`named_barrier_arrive` 只贡献到达，不等待。
不能用不同 actor 在 Python 中出现的先后顺序替代同步。
本例一个 consumer 的起始 arrive 是另一组的启动条件；不能删除后再随意选择最短循环。

### WGMMA

显式提交进入该 actor 的异步组队列。wait(n) 保证除最新 n 个待完成组外的更早提交完成。
本例主循环先提交 QK[k]，之后提交 PV[k−1]；wait(1) 约束较早的 QK 完成，
因此能进行 softmax，而 PV 可继续；wait(0) 才保证剩余 PV 完成并允许释放旧 V/P 数据。
这来自版本化调用语义与 actor 局部顺序，不通过 QK/PV 名称匹配。

## 有限展开与验证

先用少量迭代检查同步关系，不做时钟模拟、不读取 runtime trace。
从同一 IR 的有限循环、已绑定条件、参与线程域生成事件实例，保留 `(fact_id, actor_id, iteration_coordinates)`。
仅展开时间循环（例如 axis.kind=serial）；block/thread 映射轴不展开为时间，parallel/vector tile 轴保留在 workload 内。
展开只是验证代次、到达计数、等待和覆盖；不同 actor 的自由执行顺序不能由验证器强加。
对于未知分支或不能确定的计数沿用显式输入/错误合同，不做假设填数。

第 2 步门槛：

- 初始化 Q/K/V ready/free 的人数与真实 TIR 相符；TMA barrier 对应不丢失。
- named barrier arrive/sync 的不同语义、启动信号被保存。
- wait(1) 只要求更早的异步组完成，wait(0) 要求全部完成；同步 gemm 不改语义。
- 至少覆盖槽位 0→1→0 的复用、parity 翻转；两 consumer 缺任一释放时不能提前覆盖该槽。
- Q ready 必须 AND 两次 Q TMA completion 与到达贡献；free 必须 AND 两组 consumer 释放。
  一侧 named arrive 可以早于其前一个 WGMMA 的完成；后续操作必须依赖相应 wait release。
- 有限前缀不能制造 IR 中没有的最终 release；零轮尾部只记录不执行，不生成等待或到达实例。
- 原始同步调用各有明确的记录或错误，不依赖名字、不引入编译产物。
- phase 的工作量守恒；第 1 步每 consumer QK/PV 各 64 次仍成立。
- 小型伪造反例仅覆盖本次新增合同：错误 barrier ID、参与人数不闭合、缺释放、同 parity 不同代次。
- 已有同步 kernel 回归保持；本步不以完整 GQA latency 为验收，不调用专用 Attention 模型替代。
- 独立代码审阅通过，才进入第 3 步周期折叠与有限边界。

## 后续而非本步的工作

第 3 步决定周期轴对齐、iteration offset、有限首轮/收尾和 TileSight 最终依赖投影。
第 4 步使用已有官方 H200 cost，验证正式 Python 文件入口及 8192/16384 时间输出。
任意分布式 barrier、跨 CTA 同步、无法从输入决定的动态任务图、精确 barrier 指令耗时不扩展到本目标。
