# 54 项中间 IR 统一修复方案：独立设计审阅

日期：2026-09-22。审阅基线：`e4f60976be09d8d7bc50c31002b8f8c889af6fa8`。
对象：[统一方案](middle-ir-semantic-pipeline-remediation-20260922-cn.md)与[范围清单](middle-ir-remediation-scope-20260922.json)。

## 结论及授权边界

**统一架构方向认可；S0 只读取证 PASS；S1–S5 尚不是可直接实施的完整合同，须按模块补充后分别审阅。**

这不是要求一次证明全部复杂结构才允许实施。一个模块拿到真实最小例、明确支持域/拒绝域、接口及消费者变化和可核对的验证标准，即可单独申请批准；不必等待其余 53 项全部解析完成。当前不批准补同步边、替换访问表示、放开参与域、增加事件展开或删除驻留限制。

S0 可复用同阶段源码及输入身份一致的已有结果，读取保存 IR/bundle、源码和结果，补齐当前台账；安全入口核查之后，按主会话授权对缺终态项执行受限正式分析。不允许因此运行已知危险 builder，也不授权修改产品或输入表。当前 runner 不是沙箱，CPU 环境或超时不等于 builder 安全证明。

本次只读核查产品；审阅者仅新增本文，没有运行 builder、模型、GPU、全仓测试，没有修改其他文件。

## 1. 范围与历史证据核对

独立解析范围 JSON，并与 `docs/validation/middle-device-failure-inventory-20260921.json` 按 category 筛选所得 case 集合比较：54 项、54 个唯一 ID，集合完全相同；F01=23、F03=14、F06=3、F07=2、F08=1、F11=11。JSON 正确标为范围而非执行结果。

已核读的历史验证支持方案的以下区分：

- R1 occurrence：F03 的 14 项通过原 capture/semantic 故障点，13 项图完整；不是 14 项 latency 完整。保留现有出现位置索引及 payload conservation，不重新设计对象去重。
- R3：私有标量相反分支与等价 guard 已修复；gate-up 已有 latency，down 停有效范围/CTA 隔离，FP8 indexer 停状态相关工作次数。不能把这些项重新报为旧依赖错误。
- R4：整数 div 区间已修，persistent causal 只有 prepare 通过证据；上界 95 不等于逐次实际数量。不得重写除法规则以“修复”后续事件问题。
- copy fallback 集成：23 项正式重放仍 unsupported、四代表 complete；已存在中央 `TransferModelingPlan` 和显式 middle 层假设。因此本轮不是恢复旧的“无 device 来源一律拒绝”策略，也不能把 fallback 已获批准误当作任何缺失 arrival/发布都可补造。

新增 31 项尚需 S0 补当前终态和后续结构分组。A/B/C/D 是原 23 项的诊断组织，不是 54 项的新完整归因。一个 case 可依次经过多个模块；不能只统计消除了第一个错误就从最终分母移除。

## 2. 架构方向为什么可接受

方案保留中间 IR 唯一逻辑入口、可选 device 增强、通用语义路由、现有数量解释器和官方 DAG/model_native 成本接口。未建议从算子名或错误字符串选择算法，未把 high-level get_tir 模型作为替代。这些边界合理。

现有源码确实存在计划所述的限制：

| 位置 | 现状及设计含义 |
|---|---|
| `model/graph/pipeline_data.py:30` | `_rectangular_intervals` 是稠密笛卡尔像证明，`:88` 有 4096 枚举限制，`:104` 拒绝 sparse；扩大 bounding box 不能代替精确覆盖 |
| `contracts/source/access.py:7`、`:20` | access instance 与 ordered async relation 目前保存 buffer ID 和矩形 intervals；表示变更不仅是内部 helper 替换 |
| `model/graph/copy_groups.py:21` | overlap 也依赖 buffer ID/矩形；等待完成与 publish 分开，空 commit 占序号 |
| `model/graph/synchronization.py:475`、`:541`、`:548` | 参与域一致性检查及 generic-only wait/issue guard 是当前保护，不是可直接删除的冗余判断 |
| `model/graph/pipeline.py:159`、`:270` 附近 | phase 补全仅允许 generic 入口操作；serial/unrolled 祖先明确拒绝，不拥有真实逐轮执行位置 |
| `model/graph/actor_execution.py:17` | 已有惰性 actor 步骤视图；state-only 步骤不拥有 Work/phase，复用时必须保留此边界 |
| `model/work/cta_census.py:29`、`model/values/iteration.py:5` | 已有数量、状态与上下文循环路径，无需另建通用解释器 |
| `model/backends/tilesight/source_pipeline_classes.py:141` | 已有逐 CTA Work、最大 compute 代表建图路径；当前受单驻留/单波次/cluster 限制 |

## 3. 分模块实施前最少补充内容

以下是具体实施授权门槛，不是要求增加一套新框架或万能 schema。可将一个阶段拆成数个更小的可审阅合同。

### S1：完成与可见性合同——需真实取证后批准

方案已正确声明“设计批准不预先批准任意补边”。补充材料至少应有一个 attention decode 和一个 BMM 的实际操作序列及固定版本 pass 路径，区分：内部完成语义、流水变换生成的同步、解析遗漏、真实缺同步。需要给出适用操作/属性、pass 前提、参与域、barrier 槽/代次及完成端点、发布端点；不必要求每例 device 逐操作来源关联。

具体合同落到已有 semantic catalog/`TransferModelingSelection`/sync 所有者，明确成本绑定和冷报告如何验证同一选择及假设，不能在 sync 旁边独立维护一张未被成本消费的“已完成表”。当前 `transfer_requests.py:92` 以后已成对选择 transport/completion；后续沿此边界扩展，不退回按请求属性声称实际指令。

最小反例：相同 copy 请求但缺发布、wait 指向另一槽、启动轮未到达、重复 arrival，以及显式 arrive 与 bundled 请求共存。未知合同保持不完整。取证可先只读；一个被证明的协议子类可先实施，不须等待全部 attention 结构。

主会话新增真实取证指出，attention-decode-nosplit 的 Q TMA（中间 IR 第 54 行，slot8、emit_arrive=1）在 `tx<128` 分区之前，而 consumer 首轮 wait slot8；当前同步缺相应 arrival。本审阅独立核对源码：`synchronization.py:866` 附近只在没有 partitions 时调用 `full_cta()`，有 partitions 时仅遍历 actor fragments；`actor_execution.py:17` 提供的分区外步骤只服务私有状态，不产生传输事件。因此这例应优先归入**共享事件遍历/归属缺口**，与 S4 一起补合同，而非新增“看到缺 arrival 就补 arrival”的规则。真实 IR 行号与具体 slot 来自主会话取证，本审阅未独立重取该 IR；源码路径与该解释一致。BMM 的 commit/wait 无显式发布则仍需独立核对 ThreadSync 后续 pass，不能由前一例类推补同步。

### S2：访问集合与 view——接口不完整，不能只改枚举函数

先声明首批支持的索引子类和结果精度，例如可证明的矩形、有限不相交区间并；相关跨维像仍可拒绝。无需通用 Presburger 求解器。必须区分“可能重叠”的保守回答与“完全覆盖”的精确证明，写清 unknown 的拒绝语义及复杂度预算。

最少消费者清单是 `PipelineAccessInstance`/`OrderedAsyncAccessRelation`、CopyGroups、`access_frontier`、`cta_memory_independence`，而不只有 `pipeline_data`。当前 frontier 按 buffer ID 分桶（`access_frontier.py:244`），CTA 隔离同样按 buffer ID/矩形分组（`cta_memory_independence.py:234`）；跨 view 统一到字节存储以后，这些地方必须共享同一比较结果。还须说明现有 `transfer_storage_alias_mapping_unproved` 何时可被精确证明替代，不能先移除 guard 再让旧消费者按不同 buffer ID 证明独立。

先给一个真实 view 的 storage identity、offset、stride、dtype 字节范围映射及小域 oracle；约定版本覆盖是否允许多个写区间联合覆盖一个读区间。新增持久字段才需 codec/摘要/篡改测试，不为研究方便增加平行总 schema。R3 的私有存储排除与等价 guard 必须保留其既有前提，不能将共享跨线程 if/else 误作互斥。

### S3：分区 copy——先限定稳定参与域即可

当前 CopyGroups 在每个 actor 执行中维护（`synchronization.py:439`），但接受边界仍限定 generic。最小可实施设计应明确组状态绑定的是稳定 actor/domain，而不是名称本身；定义同域 issue/commit/wait 的成员、ordinal 和跨迭代生命周期。

必须明确 `wait` 只完成哪些请求，以及哪个同步事件可发布给哪些消费者。当前 `publish()` 仅清除本地 completed，请勿把每个 actor 的 wait 或任意 named barrier 都当作全 CTA 发布。固定同域、显式匹配发布可先支持；参与集合变化、部分提交和无法匹配的跨 actor 消费继续拒绝。只需为首批支持域提供真实例与不相交/重叠域反例，不要求实现任意线程重分配。

### S4：generic 循环次数——需明确事件与 Work 唯一所有者

最少补充一个真实 DeltaNet generic op 的循环上下文，说明它如何进入已有递归遍历、每次生成什么 phase instance，以及初始化/状态更新如何与 actor 片段交错。不能在 `complete_source_phase_instances` 旁新建第二个平坦补漏展开器。

接口合同须说明 `actor_execution` 的 state-only step 仍不计 Work，generic 真实 Work 由谁唯一产生；与 `cta_census`、`ContextualLoopBounds` 及现有 externally-iterated 时间轴记录怎样对账，避免循环次数先乘 Work 又乘事件。至少验证零轮、两层循环、状态改变下一轮次数、初始化一次及中途 break/分支跳过；支持不了的具体状态形态可以拒绝。

FP8 indexer/F07 的动态数量与普通循环事件缺口可能需要不同小补充，不因都涉及“次数”而一次放开全部。缺输入走现有 required_inputs；已有中央固定输入值仍解析失败时，不另跑 Op.forward 获取答案。

首个共享实施补充宜覆盖“分区外前序传输 + 分区内消费”和“generic 循环 Work”这两个最小形态：同一源顺序/上下文视图识别全部实际操作，并为每个操作保留一个事件/Work 所有者；actor state replay 可以重复读取状态步骤，但不得重复 issue、arrival 或 Work。无需同时开放任意嵌套线程域，也不重写已通过的 R1 语法 occurrence 索引。这样既修复已存在操作漏入事件，也避免 S1/S4 各自补一条特例路径。

### S5：非均匀 CTA——保留研究门槛

现有 `bind_contextual_pipeline_costs` 已选择最大 compute CTA；计划应复用它，不新建另一条代表路由。补充至少包含真实 sliding 是否满足“同结构、规模不同”假设，以及代表选择的 quantity context、CTA census 和内存隔离依据。最大 FLOPs 是既定模型选择策略，不等于已证明最慢 CTA；报告必须明确这是代表假设，不能将其描述为真实关键路径证明。内存比例或同步拓扑不同的域，须说明不适用或另列限制。

需要具体写清官方 grid/wave 调用的输入输出单位：phase/单 CTA 有限时间、资源上下文、驻留数、CTA 数、波次/尾波各在哪里计入，以及各自是否已经被上游放大。一个单波和一个多波数值对账例足以开始审阅，不需新成本模型。未有该合同前，不能删除 `source_pipeline_classes.py:162` 附近 guard，也不能为复用旧接口缩小真实 grid。cluster/跨 CTA 同步仍独立拒绝，不因最大代表而消失。

## 4. S0 与验证执行的必要边界

S0 的每项记录应区分历史失败、当前已重放终态、仅阶段通过、证据可复用、未执行/危险入口、超时；保存阶段输入/代码身份与下一阻断。主会话补齐当前 54 项台账后，按实际结构关联上述合同；不按旧 F 类别在产品路由。

`tools/scan_middle_ir.py:1` 明确 runner 不是沙箱，`:63` 附近直接调用 `build_source`；本次只读检查未见该入口内置危险 builder 拒绝表。故批准 S0 不构成批准无筛选运行 54/272：必须在调度前核对已知危险入口清单与当前 builder 源码；未知入口不因 CUDA_VISIBLE_DEVICES 为空而自动安全。超时与子进程只控制资源/故障传播，不禁止编译或外部副作用。

主会话随后确认：本轮固定 54 项已排除 F04/F05 的全部已知提前编译/查询 GPU 入口，核读了中央 builder 路径、符号和配置；所选项历史上均已安全返回 get_tir，部分另有 R1/R3/R4 安全重放。当前 e4f6097 未改产品的扩围 31 项使用两个 worker、每项 360 秒开始正式终态取证，原 23 项复用刚完成的保存 bundle 分层诊断。接受此已筛选的 S0 执行范围；本审阅没有发现所选某个入口的新增具体风险，不要求为此新增或重写通用 guard。这里记录的是主会话提供的执行身份与安全筛选说明，不提前认证尚未回传的 31 项结果。

认可计划的阶段验证顺序：最小真实例与模块测试→本组固定例→共享接线后四 public 与四固定代表→最终 54 项正式新 capture/profile；完整 272 项仍受安全排除约束。八个代表的两组参数/基线不可混用，不因合理新语义改变数值就直接更新 expected。

新增合同若进入保存结果，还需对应 JSON 往返与篡改拒绝；旧 runtime 观测只做身份/资格合同验证，不强贴到新 capture。最终全套测试要保留依赖 skips，不累加重复定向测试次数当完整分母。

最终 54 项中任何 blocked/unsupported/timeout 都意味着总目标尚未完成；但不妨碍已达成合同的模块获得限定 CODE PASS。S0 台账本身不关闭任何尚无 latency 的项。

## 5. 最终裁决

没有发现必须推翻统一架构或重写 R1/R3/R4 的理由。当前缺口是若干可明确缩小的实施合同与真实例证，而非需要再造完整框架。

**现在可开展 S0 安全只读取证；S1–S5 分别补齐第 3 节最少材料后，再申请各自 DESIGN PASS。** 对 S1/S5 方案已主动保留的再审门槛予以确认；S2/S3/S4 同样不应仅凭研究方向文字直接进入产品实施。此结论不授权恢复已取消的旧任务，不授权危险 builder、额外高层 fallback 或以删依赖取得 complete。
