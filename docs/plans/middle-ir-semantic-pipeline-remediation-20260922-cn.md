# 中间 IR 语义、工作量与流水解析：54 项统一修复方案

日期：2026-09-22。基线：`e4f6097`，分支 `fix/middle-ir-main-0921-20260922`。
状态：统一方案及已完成子批次均经独立设计/代码审阅；主 session 实施中。
截至 S3b 同版本54项验收：31 complete、18 unsupported、4 failed、1 timeout，尚未整体完成。
另有用户批准的 carry stages1 合法配置成功，单列、不替换原失败项。具体实现边界及审阅
见各子设计与 validation 记录；总方案不替代未完成类别的独立设计审阅。
本文件是当前唯一方案，替代尚未实施的23项草案；不会并列维护两套修复计划。

## 1. 目标与边界

恢复所选 54 个固定测例从中间 IR 到官方 TileSight DAG/model_native 的端到端分析。
2026-09-22 用户扩大范围：F01(23) + F03(14) + F06/F07/F08(6) + F11(11)。
这54个是历史失败测例的去重并集，不代表当前仍有54个失败；已经恢复的也保留作回归。
以通用操作、线程范围、访问映射和循环结构为依据，不按算子名称路由。
中间 IR 是唯一逻辑入口；不增加 get_tir 高层模型 fallback。device 证据仍为可选增强。
不修改 TileSight 成本、kernel、测试配置、实测数值或精度阈值。
本轮不新增 NCU/CUPTI 采集，不自动 commit/push。

“完成”要求正式入口得到有限正 kernel latency，Work/依赖/次数可对账；
不能用更换 unsupported 原因、只有建树成功、只有单元测试通过代替。
若遇到真实不支持结构，记录具体剩余问题，不通过删除依赖或伪造同步来达标。
54项以固定ID而非当前错误类别为范围：某项出现新的入口/超时错误仍在分母，
不能重新归入范围外类别以缩小目标。仅真正需要新权限的操作才暂停请求用户方向。
设计中的候选解释必须先与真实中间 IR、固定 TileLang pass 源码核对；
不将诊断字符串当作产品选择规则。

## 2. 证据基线与完整清单

最近正式重放：`/home/ang.gao/middle-fallback-integration-20260921-mh6tY1/formal-replay/`。
该批 23 unsupported、另 4 个代表 complete。不是最新全仓结果。
全仓旧基线 194/272，另有24个原失败测例不在本计划实现范围：
F02多launch14、F04/F05测试入口6、F09编译约束1、F10超时3。
其中已有局部修复，不能直接声明现在仍剩78项。

2026-09-22 用当前代码只读重算保存 bundle 的同步分析，并为 BMM FP8/Conv1D
重算数据版本、检查 DeltaNet 的阻断 phase；不重新 lowering、无 GPU。
输入保留原 value_analysis，未丢弃上下文或修改保存的 IR。

| 组 | 固定 case ID | 现有首个阻断 |
|---|---|---|
| A1 | attention-bwd-f16-s8192-h16-kv16; attention-bwd-f16-s8192-h16-kv4; attention-decode-nosplit-f16-k8192; attention-mha-paged-decode-nosplit-k8192; attention-paged-decode-nosplit-k8192; unmapped-gqa-wgmma-prefill-8192; unmapped-mha-decode-nosplit-8192 | barrier 某槽第 0 代有 wait、没有匹配 arrival（7项） |
| A2 | bmm-f16-b2-8192; gdn-dh-segment-boundary-scan-tl-s8192; unmapped-gemm-basic-f16-8192 | cp.async 完成/发布之前访问（3项） |
| A3 | deltanet-decode-native-b64-h16-d128; gla-decode-native-b64-h16-d128 | 参与线程分区暂不支持（2项） |
| B1 | gemv-smallbatch-m1-n2048-k8192; gemv-smallbatch-m2-n2048-k8192 | sparse_access_image（2项） |
| B2 | bmm-fp8-b1-8192; conv1d_pointwise_kernel-explicit-f16 | access_image_enumeration_limit；Conv1D 另有 read_version_unresolved（2项） |
| B3 | conv2d_1x1_kernel-explicit-f16 | storage view alias 映射未建立（1项） |
| C | deltanet-decode-fp32-b64-h16-d128; gated_deltanet-decode-fp32-b64-h16-d128; gated_deltanet-decode-native-b64-h16-d128; gla-decode-fp32-b64-h16-d128 | generic phase 处于 serial/unrolled 循环时次数未接线（4项） |
| D | attention-sliding-f16-s8192; attention-sliding-varlen-s8192 | 非均匀 CTA 的单驻留/单波次限制（2项） |

D 组另做 CTA 0 同步探查时也出现未匹配 arrival 和 named barrier 阻断，
所以表中首个错误并非全部缺口，不能只移除 residency guard 就声称修复。

### 新纳入的31项

| 原组 | case ID |
|---|---|
| F03：节点遍历14项 | attention-nsa-selected-s8192-h16-d128; attention-nsa-topk-s8192-h16-d128; deltanet-bwd-carry-s8192; deltanet-fwd-state-s8192; fp8-lightning-indexer; gdn-dh-recurrence-bwd-tl-s8192; gdn-h-recurrence-tl-s8192; gdn-prefill-dense-group-start-scan-bthd-tl-s8192; gdn-prefill-group-transition-summary-bthd-tl-s8192; gdn-prefill-grouped-replay-bthd-tl-s8192; gdn-prefill-h-recurrence-bthd-tl-s8192; gla-fwd-state-s8192; mamba-chunk-state; unmapped-gqa-general-prefill-8192 |
| F06：依赖3项 | attention-mla-decode-split1-k8192; shared-expert-dense-down; shared-expert-dense-gate-up |
| F07：工作量2项 | moe-grouped-gemm-tight; unmapped-gqa-ws-persistent-causal-8192 |
| F08：调用语义1项 | attention-dense-fp8-s8192 |
| F11：流水/数据11项 | attention-decode-nosplit-rope-f16-k8192; conv1d_kernel-explicit-f16; conv2d_kernel-explicit-f16; conv3d_kernel-explicit-f16; gdn-prefill-recompute-w-u-from-A-bthd-tl-s8192; gemm-w4a16-decode-k8192; gemm-w4a16-dense-k8192; group_conv2d_kernel-explicit-f16; group_conv3d_kernel-explicit-f16; grouped-gemm-nt-m8192-g8; mamba-chunk-scan |

已知历史修复必须继承，不重写：
- R1已经修复F03的按对象去重/按出现位置遍历不一致；14项已重新建树，
  当时13项图完整、FP8 indexer依赖未定，不等于14项端到端通过。
- R3已修复私有标量互斥及等价守卫，gate-up已恢复latency；down停有效范围，
  FP8 indexer停私有循环状态工作次数。保留完整结果而非重复处理原错误。
- R4整数div区间已修复persistent causal的prepare；尚未证明其native端到端。

伴随机器可读范围表 `middle-ir-remediation-scope-20260922.json` 从原失败台账的
category字段选择F01/F03/F06/F07/F08/F11，仅固定case集合和历史出处，
不充当新的运行结果。工具按case ID加入原中央cases.yaml参数，不复制第二套输入。

## 3. 共用原则

1. 定位采用 semantic operation/control/region/axis ID 和稳定源位置，不使用变量名猜测。
2. 模型事实、推断和假设分开记录。采用中间层 copy 意图不意味着已证明 device 指令。
3. 等待完成与跨线程可见性分开；同线程等待不自动等于 CTA barrier。
4. 新增依赖必须有中间操作合同或固定 pass 的可检验前提；不能凭“kernel 能编译”补边。
5. 抽象范围用于保守别名判断时可扩大；用于证明完整覆盖/数据初始化时不得扩大后充当精确集合。
6. 所有新增数量与循环次数接现有 value resolver/quantity context，不建平行求值器。
7. 保留不完整结果，不强制猜测无法确定的 barrier 代次、线程贡献或读取来源。

## 4. 实施顺序与阶段验收

下列S编号是责任划分，不要求为相同根因分别提交补丁。
共同事件覆盖是S1/S4的同一底座；S2的访问集合是S1/S3/数据版本的同一底座。
顺序为：S0当前状态 → 具体共享合同审阅 → 按依赖推进模块 → 54项集成验收。
可按已查明的模块先获批准实施，不要求先解决所有研究问题；未查明组不能借总方案获准猜测。

### S0：现状对账与共享事实入口（新增范围必须先做）

先对54项核对e4f6097及后续源码的实际执行状态。允许复用相同阶段代码/输入
摘要一致的证据；不能复用旧的未解析对象错误去推断现在仍失败。
对只有建树/prepare证据的项，跑一次正式profile到终态；记录完整分母和耗时。
known-dangerous builder排除名单优先于执行，不因本轮目标是“全通过”绕开安全边界。
如54项中新增发现危险入口，记录blocked，在工具入口方案审阅前停止该项。

统一每项账本：case ID、原类别、当前stage/status、结构化error code/details、
operation/control/region/axis/表达式定位、quantity输入、下一消费者、源码摘要、
阶段耗时、是否已有latency。当前错误到下面模块的映射是诊断用途，不是产品路由。

架构按同一条链修复：
`OccurrenceIndex → semantic catalog + values → accesses/dependencies → event/phase occurrences → PeriodicDAG + finite/grid composition`。
节点索引只有一份，变量/状态求值只有一份，访问集合/别名查询只有一份，
phase执行次数账本只有一份；后续合同放现有contracts/source所有者中，不增加万能新schema。

F03/F08先检验调用payload与expression use的一致性：
共享节点多次出现有独立occurrence，循环body不按次数复制语法节点；
expression对象身份不等于执行次数。调用语义按实际intrinsic/effect登记，
type annotation/access pointer等元数据调用不凭名字赋计算成本，嵌套call保留归属。
对未知有副作用调用仍报明确不支持，不无条件当零工作量。

S0验收：54项无重复/无遗漏且逐项有当前结果或明确未执行原因；已有修复被标明。
需要新增的词表/绑定修改形成具体合同差异并审阅后实施；原R1正反例继续通过。

2026-09-22取证执行：读取中央54项的builder路径、符号和参数；它们均曾在原扫描
返回get_tir进入语义/后续阶段，排除了F04/F05已知提前编译/查询GPU入口。
扩围31项正在183的 `middle-main-20260922-RX6Blh/s0-expanded-31/` 正式重放，
2 workers、360秒/项、GPU隐藏，产品仍为e4f6097副本。原23项已有最近正式结果，
当日另做了保存bundle逐层诊断。扫描器不是sandbox，历史成功不是无限安全保证，
若发现新的提前编译入口立即停止该项并记录；不宣称GPU隐藏等于阻止nvcc。

本次新发现：两个NSA在当前capture的外层SBlock call/load检查处停止，
而非原R1节点清单错误。将其纳入前端结构边界核查：区分外层纯元数据表达式、
kernel参数/缓冲声明与真实执行副作用，保留唯一中间launch限制；不直接放开所有call/load。
这是54项内部新阻断，不能挪出分母，也不据此启用高层fallback。
FP8 attention当前已越过旧payload异常，但semantic_facts_partial仍在；
MLA当前仍有依赖未定及压缩后cycle。前者需逐call核表，后者需对读写版本/执行范围，
不能以“删cycle边”通过。

### S1：中间层同步合同（A1、A2，共10项，最高优先级）

并入F11中decode+rope、普通/分组Conv2D/3D、W4A16两项的同类同步问题。
新增病例不能因旧文本相似就直接套同一规则；以S0得到的真实操作合同分组。

先对 A1 的 attention decode 与 A2 的 BMM 做最小真实取证：
列出 copy/compute/wait/arrive、barrier 槽与代次、参与范围、所属循环，
对应固定 TileLang 0.1.12 的 pre-LowerTileOp tap 和后续 pass。
确定遗漏来自：操作内部完成协议、流水变换的隐含同步、还是解析器丢失控制。

候选落点为现有 semantic catalog、transfer selection、synchronization/CopyGroups。
若某中间操作语义保证后续会生成同步，登记该操作的完成合同与版本前提，
在当前中间操作间生成必要完成/可见性约束，报告为 middle_ir_assumption；
不要求每例取得 device 逐操作归属，也不声称读到了最终 barrier。
若需要新增合同字段，在 contracts/source 的现有所有者处定义，codec 往返验证。
没有保证的情况下保持不完整，不用“wait 一律完成所有 copy”等规则代替。

S1 的设计批准不预先批准任意补边：上述取证结果和具体合同表作为补充设计，
必须由独立审阅者确认后实施对应语义。取证过程仅允许只读探针。

已补真实例：`attention-decode-nosplit-f16-k8192` 的中间IR中，Q的TMA在
producer/consumer分支之前，slot8、emit_arrive=1；consumer在第0轮等待slot8。
当前同步器有线程分区时只走分区片段，不执行full_cta入口，因此需要核对并恢复
分区外generic操作的事件覆盖。这与S4处于循环内的generic工作共用归属/遍历合同，
不能给这个barrier手工添加arrival来解决。
BMM中间IR已出现commit/wait、未出现shared sync，尚需核对后续pass语义；
不能把前一种漏遍历原因套给后一种。

验收：10项分别记录是否正式 native complete、后续阻断；最终组完成须10项均输出。
正反例覆盖启动轮/稳定轮/排空轮、slot/parity、emit_arrive 与显式 arrival、
无关 barrier、缺 wait/发布、重复 arrival、空组及 wait_group(N)。
同一逻辑 copy 的 Work 只计一次；依赖不得把异步提交改成整阶段无条件串行。

### S2：访问集合与 storage view（B1/B2/B3，共5项）

同时处理F06中的MLA别名/依赖与shared-expert-down有效范围，F11的
recompute-w-u、mamba-chunk-scan数据版本，以及S0发现的其他相同访问证明缺口。
已经成功的gate-up作为相反分支/等价guard回归。跨线程组if/else不得按普通互斥删边。

扩展现有 pipeline_data 的访问映射，而非提高枚举上限：
- 对可证明的仿射/分块索引采用解析矩形或有限区间集合；只在小域上枚举作验证。
- sparse 集合不填满空洞；跨维相关索引不独立取各维范围后当精确矩形。
- storage view 以存储身份、byte offset、shape/stride、element bytes 统一比较；
  可证明等价的 view 共享版本，不能因为相同 storage 就合并全部访问。
- copy groups 的重叠判断与数据版本证明复用同一访问表示/查询，不各写一份映射。
- Conv1D 的 read-version 缺口要单独核清，不假设枚举问题解决后自然消失。

具体合同必须覆盖现有 `PipelineAccessInstance` / `OrderedAsyncAccessRelation`
中的buffer_id/intervals、`CopyGroups`、`access_frontier` 与 `cta_memory_independence`；
实施前确定精确集合与保守外包范围的标志/查询返回值，避免同一访问被不同消费者解释不同。

验收：5项 native complete；访问大小/覆盖/交集与小规模穷举一致；
转置、stride、offset、部分重叠、dtype bytewidth、相关轴、越界、未知布局负例保留。
大域访问证明不能随 tile 元素数进行笛卡尔积枚举。

### S3：分区线程的异步 copy（A3，共2项）

在 actor 的已证明参与线程域内维护提交组与等待序列，使用现有域与事件合同。
等待只完成相同参与线程的已提交组；跨 actor 使用数据必须有匹配的发布/同步关系。
不把线程分区重命名为 actor:generic 来绕过检查；partial CTA barrier 不冒充全 CTA。
如域在分支/迭代间变化且无法证明一致，明确拒绝该协议。

验收：2项 native complete；不相交域、重叠域、不同 wait limit、跨角色消费、
缺发布、分支中部分线程提交、未提交空等待的正反例。与 S2 共享访问集合。

### S4：普通阶段的循环执行次数（C，共4项）

同时纳入F07、FP8 indexer的状态依赖工作次数，以及grouped-gemm的输入表/CTA
分派状态。首先将未知量归约至输入或既有有限状态；不猜变量名，不用最大shape
替代运行时有效count。无需输入具体值可求解时直接分析；需要时使用中央固定输入表，
缺值报required_inputs，已有值继续报错则修值解析而非额外运行Op.forward。
采用既有递归上下文循环解释，不限制两层、不引入每个kernel自己的解释器。

现有 complete_source_phase_instances 对 generic 操作只支持入口单次，
检测到 serial/unrolled 祖先即报错。真实 DeltaNet 例的循环次数128已提取，
需要将其操作纳入对应的 actor/循环事件遍历，而不是简单乘128后放在入口。
复用 actor_execution、ContextualLoopBounds、状态解释及 Work 次数账本。
统一明确每个操作的唯一Work事件owner；state_operation只更新解释状态、不重复收费，
但真正有可观察计算/写入的操作不能只当状态更新丢弃。外置时间轴由现有次数账本对账。
保持操作在每轮的源位置、条件和读写依赖，零轮不计、嵌套循环逐层计数；
模型 Work 不再重复乘已有时间轴。避免新增另一套“补漏 phase”展开器。

验收：4项 native complete，逐 phase 次数与现有 Work 账本相同；
常量/带参/嵌套循环、分支跳过、零轮、初始化一次、状态更新和异步操作交错负例。

### S5：非均匀 CTA 组合（D，共2项）

并入F11的Conv1D以及新范围中确实需要CTA上下文的persistent/grouped测例。
这些不一定共享同一模板，需先核清源层执行结构，不能按算子归类强配。

沿既定策略：枚举/归约各 CTA 的 Work，只选计算量最大的代表 CTA 建图；
明确假设各 CTA 流水结构相同、规模不同，保留负载差异和选取证据。
先核对真实 sliding 结构能否满足该假设。A1 同步问题须先解决。
执行环境继续消费 device/kernel 级信息，不为了进入旧接口把真实 grid 改小。
将代表 CTA 的有限耗时交给现有 grid/wave 组合；不得将包含 grid 放大的时间再乘 wave。
不静默忽略 cluster/跨CTA同步；无法由现有 TileSight 接口保留其语义则单列缺口。
具体跨 wave 组合公式和接口调用要在实施前补上输入/输出单位与次数对账并审阅，
本框架不授权直接删除单波次/单驻留检查。

验收：两项 native complete；单波/多波、尾波、空 CTA、最重 CTA 不在编号0、
非均匀次数的反例；只对代表 CTA 建一次图并记录耗时；报告披露代表假设。

## 5. 公共验证与发布条件

每组实施前确认具体接口变更，结束后独立代码审阅。先跑改动模块及真实最小例，
再跑本组固定测例；避免每小改动重复扫描全部272项。

改动语义/同步/数量接口的批次回归四个 public examples；原四固定代表在共享
接线完成和最终验收时运行。小补丁不重复全量长测试；复用未受影响阶段的已核证结果。
两组参数不同，不混用：
public 基线 µs：GEMM3302.427094456787、GQA516.8973663419234、
GELU71.23139047619047、Sum36.62140952380952。
固定代表 µs：2356.0859203220186、856.0179174004867、71.23139047619047、36.04919999999999。
同环境下 Work/依赖/资源/latency 不变；合理的通用修复若影响旧成功例，
必须逐字段解释并独立审阅，不直接更新 expected。

最终：54项一次正式新 capture/profile，目标54项全部取得latency；
有剩余blocked/unsupported则本轮目标未全部完成，不能通过改分母宣布完成。
现有本地完整测试及183真实依赖测试、
contracts JSON往返/篡改拒绝、报告假设与来源、wheel隔离安装。
复用 runtime 仅做身份合同测试，不把旧观测硬绑定到新的 capture identity。
完整272项最终扫描使用固定输入表并保留提前编译入口的安全边界；
旧危险 builder 未修复时记录未执行而非无防护重跑，不承诺本计划解决范围外全部项。
每项记录耗时、源码/配置/上游版本及结果；提交前独立终审。

## 6. 暂不扩展

不做完整 device 来源追踪、不解析 CUDA/PTX/SASS、不实现寄存器模型或新的成本模型；
不在本计划解决多 launch、危险 builder、编译配置约束及独立超时专项这24项。
本次纳入的54项若也有性能瓶颈，属于端到端实现的一部分，不因落到timeout就移出分母。
复杂动态别名、任意数据分支和广泛线程重分配作为开放问题，遇到则列明阻断范围。
