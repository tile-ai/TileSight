# 不同 CTA 执行次数的有限流水支持

状态：独立设计审阅 PASS，实施中；不代表 BMM 已端到端通过。基线 `fc679a4`；属于[本轮计划](runtime-pipeline-integration-plan-20260914-cn.md)第 3 步，不改变成本来源或源码层边界。

## 1. 实际问题

冻结 TileOps `7435f7411ec797075a9f08c3b6d08f41feb01071` 中的 `_bmm_fp8_persistent_ws_main`，参数为 batch=8、M=N=K=8192、tile=128×256×128、stages=3、threads=384、grid=132。高层 TIR SHA256 为 `7495bbfa8dd8688f13be1f6dc1999e2baeaa2332fd7e9ffe30de07be447d8699`。名字仅用于找到测例，不参与解析或路由。

源程序各 actor 的外循环为 `w in range(126)`，条件为 `132*w+bx < 16384`；条件成立才运行 64 轮内循环。由表达式及 block 域可算出：

| CTA 范围 | 数量 | 每 CTA 有效外循环 | 每 actor 内循环次数 |
|---|---:|---:|---:|
| bx=0..15 | 16 | 125 | 8000 |
| bx=16..131 | 116 | 124 | 7936 |

总有效工作 tile 为 16384；每个内循环源操作在 grid 上的重复基数为 1048576。外循环最后一轮全部不执行。`gi_prod/gi_cons` 在外循环外初始化，随后持续更新，slot/parity 不在每个 tile 开始时清零。consumer 每个 tile 有本地 WGMMA drain 和输出操作；不能据此断言整个 CTA 的 producer 也已排空。

已有静态 semantic/work/dependency 已闭合；正式入口首先报 `nonuniform_cta_pipeline_branch`。进一步用完整冻结事实重建的探针发现：sync 的槽位读取会因跨循环标量状态未知而失败，顶层二分 actor 也尚未细分内部的两个 consumer。因此“静态图完整”不等于“实际有限实例已展开”。此外代码强制先折叠周期且不接受嵌套时间轴；完整实例的数据依赖验证有全对全访问比较和端点传递闭包，单纯提高事件数上限不可行。

## 2. 最小设计

### 2.0 补齐真实执行所需的源状态与线程分区

**有限标量状态。** 在统一变量处理模块内增加有限顺序求值，不在 sync 中按 `gi`、`ps` 等名字猜测。仅求值控制、同步槽位、地址和工作量所依赖的本地整数标量；从表达式依赖追溯到 buffer/access 身份，执行实际初始化、赋值、条件选择和有限循环更新。不计算矩阵数值、不读取编译产物。

每个 actor 保有独立本地状态；公共入口初始化用于建立各 actor 的入口值，其实际工作计量不因此重复。状态按源顺序推进，外循环不会自动清空，假分支不更新。保存被消费的读取值及定义/更新来源，以 `(actor, source region/access, 完整迭代坐标)` 定位，供同步、访问范围和发生次数共同查询。phase 的 issue 时刻需要该操作之前的状态，赋值后的值只能用于后续操作。值未知或没有唯一可解释的写入时仍报错；外部输入仍走既有 input_values 接口。

**嵌套线程分区。** 复用 `prove_thread_coordinates`，将祖先和当前线程谓词取交集，得到不交叉的实际叶域；此例是 0..127、128..255、256..383。domain 身份来自 control fact/predicate，而不是 producer/consumer 名称。更新正式 graph actor 归属及 sync 参与数，不能只在同步器里偷偷改变线程数。一般数据分支不产生新 actor。公共前后操作必须保留原参与范围与一次工作归属；首版不能表示的分叉/汇合公共工作显式拒绝，不复制到每个叶域造成重复。

### 2.1 源层 CTA 执行分组

从现有变量解析器读取 block 域、循环、条件和状态更新，枚举有限 CTA 域，按实际执行结构分组，不引入算子类别。

新增可编码的 `CTAExecutionPartition`，至少保存：source/context/grid 摘要、完整域、每组代表坐标及成员坐标或可验证区间、成员数、选择条件证据、循环/状态序列摘要、支持状态。

必须分别证明：

- 所有 CTA 恰好属于一个组，包括零工作 CTA。
- 同组的实际操作、同步、循环和状态推进结构等价。
- 每次工作量和当前官方成本上下文一致。相同循环次数本身不足以证明地址、访问形状、cache 绑定相同。

首先允许有限枚举并记录规模上限；避免先构造每个 CTA 的大 DAG 再去重。若地址导致同组成本不能复用，可细分；不能把它忽略后声称完全等价。官方静态 cache 成本跨迭代复用是既有近似，应继续保留说明，不声称模拟了实际缓存轨迹。

### 2.2 有限分析不以周期折叠为前提

拆开现有 `bind_official_pipeline_costs` 的三个步骤：真实有限实例和依赖 → 官方 Work/Timing → 可选周期折叠。

保留原有能折叠的路径及搜索结果。对真实有限图完整、但尚不能证明周期的结构，允许显式选择有限源顺序候选：从图的拓扑顺序生成每个资源的合法顺序，提交固定 TileSight `48e4158` 的 `_finite_periodic_boundary(dag, 1, witness, anchor)`。该接口只需要候选的 resource orders，不需要虚构 II。

结果包含有限完成时间、实际资源顺序、来源与端点依赖、官方接口身份、候选选择依据；`II` 为未提供，搜索完整性为 false，结果注明“有限源顺序候选”。不能将一份候选称为最优排程或 worst-case 上界。原 periodic 结果的 schema/数值应保持兼容；新增结果类型明确区分有限与周期。

有限和周期共用实例、Work、Timing 和依赖转换，不复制成本路由。结构不完整、依赖错误或成本失败不能被“改走有限路径”吞掉；只对明确的周期能力缺口启用有限候选。

### 2.3 完整有限图的计算规模

不删除中间循环、不把窗口样本冒充完整执行，不靠增加事件预算掩盖二次复杂度。

先测真实规模。数据验证使用 buffer/actor 私有域/访问区间缩小候选冲突集合，使用按需端点可达查询或等价的有序访问前沿，代替全量传递闭包和无关访问的全对全比较。端点仍区分 issue/start 与 done；跨轮 RAW/WAR/WAW 和覆盖读取的写版本不能减少。

修改算法前以小规模现有 proof 作为对照，比较完整 verdict、冲突/读来源语义，而非仅最终 latency。大型证据可保存紧凑来源与摘要，不需要输出所有已被传递关系蕴含的访问对。若某结构无法证明，明确返回原因。暂不实现通用嵌套周期归纳或任意动态循环。

真实 CPU 规模探针：125 tile 类有 181006 个动作、189125 个操作访问；124 tile 类有 179561 个动作、187612 个操作访问。原全 buffer 访问对枚举分别约 17.03 亿与 16.76 亿候选。此处仅是源遍历计数，不宣称同步或数据 proof 已通过。

最薄优化适用域为同 buffer/私有 actor 域内的矩形“相等或不相交”：对每个相等区间维护写链，检验相邻写以及每个读的前写/后写，利用真实端点可达关系的传递性覆盖所有冲突。部分覆盖不套用该路径，小规模保留现有算法，大规模明确给未支持原因及冲突证据。不把未知当作无冲突。

### 2.3.1 源层异步累加顺序

补齐 state 后，小规模真实 BMM 出现同 accumulator 连续 WGMMA 的访问冲突：源程序允许发出下一次累加，再等待前面的 group；因此不能要求前一次完成后才能发出下一次。PTX 对同 shape WGMMA accumulator 访问提供默认顺序保证，但这不是 host issue 同步。[NVIDIA WGMMA 顺序说明](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-instructions-wgmma-fence)

经独立审阅确认，新增访问专属的 `OrderedAsyncAccessRelation`，而不把整个 Phase 变为同步：记录前后 instance/access、实际源 warpgroup 域、accumulator 区间、源操作签名和协议证据。首版仅认已注册 WGMMA 协议的同一源操作重复实例、相同 accumulator/shape/dtype/布局及同一实际 warpgroup；不能仅凭 read_write 标签推广所有异步操作。

该关系同时用于检查这些访问的冲突和确定累加器读版本，不改变普通代码读取累加器、共享输入覆盖等仍需完成/等待的规则。后端必须消费此义务：每个最终 finite candidate（包括 periodic 展开候选）的官方 Tensor resource 顺序保留对应累加链，缺明确资源映射、遗漏或逆序则拒绝。保留关系摘要及消费记录。不得新增 `previous.done → next.issue` 边，不增加成本、不阻止不同 warpgroup 交错。

验证同源同形序列、读版本推进、普通读取缺 wait 失败、未知/不同操作不自动接受、候选顺序反转失败、两个 warpgroup 可交错及原有 wait_group 不变。若官方 Timing 没有明确可用的 tensor 资源，停止在该边界，不猜测资源。

同时检查真实源的 clear 控制：`clear_accum=(kk==0)` 必须保留为表达式，不能对 IR 文本调用 Python `bool()`。静态 accumulator 效果为 read_write；有限实例中表达式为真才降为 write，未知值报错。183 上重新从固定 Python 文件取 TIR（未调用 NVCC）确认 TIR 摘要不变，新图仍为 79 phases，依赖 65、carry 10；旧冻结图为 63/8，缺少的两条正是这两个 accumulator 的跨轮关系。旧捕获不回写，新证据独立保存。

### 2.4 空间组合

复用 `source_launch_residency`，不添加 BMM occupancy 规则。源层 WGMMA 的 1 CTA/SM 仍是既有显式模型假设。

固定 TileSight native 没有直接消费不同 CTA 类别表的接口。首版支持可证明的单波边界：驻留 1 CTA/SM、CTA 数不超过 SM 数、cluster 为 singleton、无跨 CTA 同步或相互冲突的写入，所有类别使用同一官方 per-SM 服务上下文。每组沿用按完整架构 SM 数分摊的固定 nominal 服务份额，不按组成员数重新分配整机带宽。所有类别可同时放置；整体完成时间取各类别有限完成时间的最大值，保存真实类别数量、总工作量和单波组合依据。可借用官方统一 summary 的空间接口传递支配类完成时间，但必须将真实类别表与“summary 不等于所有 CTA 实际工作”分别记录，不能改写源 Work。

本例需实际验证上述条件成立。一般多波、多个 CTA 驻留且工作不均的精确空间组合不在首版承诺内，返回明确不支持；不将 `resource_bound` 冒充构造性上界，不偷偷用 CTA0 代表全 grid。

### 2.5 把真实次数交给 runtime 访存反馈

从完整 finite projection 的 `workload_owner` 实例导出 `SourceOccurrenceProjection`，包括 source/context/partition/projection 摘要、phase/access 身份、每组实例数、组成员数、全 grid 次数、工作量归属和证明状态。

`full_count = Σ(每组 CTA 数 × 该访问对应的真实 workload-owner 实例数)`。

本轮接口接线范围：GQA 这类 CTA 执行次数一致、但内部为有限异步实例的路径，必须完成正式访存反馈及守恒验证。非均匀 CTA 类别的完整发生次数先进入结果的 `full_grid_phase_occurrences`；其 runtime 访存反馈仍明确 `not_applied`，不将单个代表类当成全网格，也不宣称已实现组级观测分配。将正式 execution partition 接到 occurrence 反馈的剩余接线列为后续问题，不阻塞本轮非均匀纯模型和 GQA 联合验收。

同步 release/join 不计为工作；Work 已拥有的元素/线程数不重复乘。此结果在 memory cost 前生成，交给既有 `select_memory_demands`，核查 cache binding 对应的每次事件范围。不能再次乘 `inner_expansion_factor`。普通 periodic 的已有计数证明保留，最终提供同口径次数；两种证据若冲突则拒绝，不按优先级静默覆盖。

当前反馈的成本键是 `(phase_id, resource)`，不是 CTA 组键。因此同一访问跨组的每次 Work/字节及服务上下文也必须相同，否则本次反馈为 `not_applied`，不能用全局平均 delta 掩盖差异。不同组实际发生次数可以不同。后续若增加组级成本键另行设计，不作为本步 GQA 接入前提。

用此接口回验第 2 步 GQA。`externally_iterated_axis_ids` 不能被直接当成 persistent kernel 标签；未知发生域仍不采用。目标是让完整有限实例提供权威计数，而不是让 runtime 再写一套循环解释器。

cache 的 `inner_expansion_factor_for_kernel_report` 只是代表切片的报告展开元数据，不代替完整 finite 次数。采用 finite 次数前，必须验证唯一源访问、Work footprint、单次字节及 binding/record 的 payload 一致；保留 request=grid、一次 cache event 和重复数为 1 的检查。L2/DDR 服务字节不要求等于 payload（存在命中），仍按同口径服务需求分配。成功的另一份完整 periodic 次数证明若与 finite 结果冲突，则拒绝采用。

## 3. 实施顺序与验证

1. 冻结实际证据并完成本设计审阅；记录实例规模，不修改模型数值。
2. 实现有限本地标量状态和嵌套线程域；同时拆分有限 assembly/scheduling 与周期 folding，加入官方有限候选合同测试；已支持周期路径不变。
3. CTA 分组、完整实例的数据验证性能和单波组合接入；真实 BMM 经正式入口得到有限 latency，保留未提供 II 的事实。结构/工作总量验证上表，但生产代码无名称/参数特例。
4. 有限实例次数交给访存反馈；重放同一 GQA NCU 观测，逐项记录采用/不采用及总量守恒，不重采 NCU 来改变比较基线。
5. 定向测试、两个 wheel 隔离安装、四例正式源入口回归、独立实现审阅；通过后提交发布，才进入 Perfetto 工作。

定向测试至少覆盖：均匀与非均匀循环、零工作与尾部分支、嵌套轴、跨外循环不重置的 slot/parity、只有 consumer drain 的边界、未知工作量失败；分组覆盖及不等价成本上下文；有限顺序的 resource 覆盖和环拒绝；小规模新旧数据验证等价及跨轮读写反例；普通 periodic 与 finite 次数不双乘。

四例纯模型冻结值：GEMM 0.0026717558313185392 s、GQA 0.0005026986365502127 s、Sum 0.00003662140952380952 s、GELU 0.00007123139047619047 s。第 2 步 GEMM/Sum 已采用流量及旧 GELU v1 身份重放也要保持。GQA 联合结果可因新增正确访存反馈变化，必须展示采用记录、输入摘要及流量守恒。

这一步不做全仓 CUPTI 重扫、不调吞吐系数、不引入自行定标或底层编译信息。一般异构多波与更广的周期折叠列为后续问题，不无限扩充本次验收。
