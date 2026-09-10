# 利用率参数与非周期多 CTA 时间组合：系统修改方案

版本 v0.3，2026-09-09。状态：按用户反馈修订，独立 DESIGN PASS，尚未修改生产实现。
本版审阅：[v0.3 独立设计审阅](validation/source-cost-policy-residency-v03-design-review-20260909-cn.md)。
历史审阅：[v0.2 独立设计审阅](validation/source-cost-policy-residency-design-review-20260909-cn.md)。其 PASS 不自动适用于本版；v0.2 的按分析方法切换利用率方案已撤回。

## 1. 目标与边界

修复[Sum/ReLU 诊断](validation/source-sum-then-relu-diagnosis-20260909-cn.md)暴露的共同接线问题，不针对 kernel 名称调参：

1. 成本参数必须显式、集中定义并随结果保存，不能隐式依赖官方 helper 的函数默认值。
2. 非周期静态 kernel 可以使用 TileSight 已有的多 CTA 资源下界；驻留约束从 Python/TIR 推得，不能写死 2 CTA。
3. 已验证的 GEMM、MHA、GQA 必须保留完整语义、流水分析和可接受精度，不能用它们的退化换取 Sum/ReLU 对齐。

继续只用 Python/TIR、TileSight 内置 H200 数据与官方执行器；不读 CUDA/PTX/SASS/二进制，不新增 microbenchmark、不拟合 CUPTI，不做全仓 CUPTI 重扫。
只保留这次修改需要的测试，不新增独立扫描体系。范围外的已知限制记入待解决问题。

## 2. 已确认的原因与备选方案

现有 `memory_costs._phase_memory_timing` 调用官方 `make_op_group`，默认 `max_util=0.9`，所以 microbench DDR 4.2 TB/s 变成有效 3.78 TB/s。
`operation_costs._bind_operation` 还读取该访存 helper 的函数签名，将同一默认值用于 tensor/CUDA/SFU，造成非必要的耦合。
非周期 `native.model_source_native_latency` 显式设置 `resident_ctas_per_sm=1`、`multi_cta_policy='reject'`。

| 选项 | 决定 | 原因 |
|---|---|---|
| Sum/ReLU 专属修正系数 | 不采用 | 破坏结构泛化，依赖本轮实测 |
| 所有资源直接统一 1.0 | 本轮不采用 | 尚未验证计算端改变，可能使已通过的 GEMM/Attention 退化 |
| 所有路径访存显式 1.0、计算保留 0.9 | 预检否决 | GEMM/Attention 明显退化，见下文；不得按 v0.1 实施 |
| 按分析方法在 0.9/1.0 间切换利用率 | v0.3 撤回 | 同一硬件/资源/定标不能仅为保持数值而采用两套折扣 |
| 利用率统一固定 0.9，仅修正时间组合 | 采用，须回归 | 保留容量假设，独立检查并发、工作量、流量和尾波 |
| 所有 kernel 固定 2 CTA | 不采用 | 2 只是敏感性参数，不是源码事实 |
| 自写多 CTA 调度/资源公式 | 不采用 | TileSight 已有 resource_bound 接口 |
| 从源码推导驻留上限，交给官方资源下界 | 采用于符合结构条件的非周期静态路径 | 边界明确，无需实际寄存器或指令序列 |

本轮统一固定 memory=0.9、compute=0.9，不再用利用率调整误差。0.9 作为用户确定的现有建模假设保留，不把本次讨论当作新的测量证明。
实际资源利用率是工作量、依赖、并发和流水组合的结果，不得混同于定标容量上的折扣系数。

### 2.1 已否决方案的历史证据

独立实验将所有路径的 memory max_util 改为 1.0、compute 保持 0.9，发现：

- GEMM 8192³：2.417244 → 2.176581 ms，相对 CUPTI 2.418751 ms，约 −10.01%；
- 非方形 GEMM：2.417244 → 2.176581 ms，相对 CUPTI 2.414159 ms，约 −9.84%；
- MHA 8K：0.851599 → 0.811532 ms，相对 CUPTI 0.868106 ms，约 −6.52%。

这违反既定不回退要求，不能以“都调用官方 model”代替精度验证。v0.1 的全局切换已明确放弃。
预检覆盖原先的九个大算子参数点，原始 JSON 保存在[诊断归档](manifests/memory-policy-design-probe-20260909.tar.gz)，SHA256 `2b5ce531db3ed34975e7421dc01e9c3715cfb5499cffbb71f5c95e963787789e`。
脚本 `experiments/drivers/probe_explicit_memory_policy.py` 只在实验进程改变官方 helper 的参数；这是设计证据，不能替换原先正式预测记录。
v0.2 曾建议既有方法用 memory=0.9、新的多 CTA 方法用 1.0。用户指出同一资源的容量折扣应统一；该方案撤回，不能因通过过设计审阅而继续实施。

### 2.2 固定 0.9 后的已知差距

此前只读试算中，保持 memory/compute=0.9，只使用官方多 CTA resource_bound：

| 参数点 | 试算驻留数（不是实际 occupancy） | 试算 µs | CUPTI µs | 误差 |
|---|---:|---:|---:|---:|
| Sum 8192×8192 | 7 | 36.621 | 34.304 | +6.76% |
| Sum 16384×8192 | 7 | 72.098 | 65.183 | +10.61% |
| ReLU 2²⁶ | 8 | 71.247 | 64.768 | +10.0045% |
| ReLU 2²⁷ | 8 | 142.193 | 126.415 | +12.48% |

因此接入多 CTA 有依据，但不能承诺它单独使四点都通过 10%。小档 ReLU 四舍五入为 10.00% 仍不算通过。
剩余问题按以下顺序诊断，固定 cost 表和利用率，不修改正式输出：

1. 多 CTA 组合是否正确保留资源 service 总量、依赖链和单 CTA completion；是否仍把可以跨 CTA 重叠的成本重复串行相加。
2. full wave / tail 的 active CTA/SM 与 cost context 是否一致；尾波是否沿用不适当的整机带宽分摊或完整波时间。
3. logical payload、各层实际建模 traffic、request_count/次数倍率是否一致，是否重复累计、错误缓存上下文或忽略可证明的复用。
4. 固定复用地址的 CUPTI 条件与 cache 初始状态是否匹配；不因输入大于 L2 就把“零命中”当成实测事实。

这些是待检验的假设，尚不能宣称都是原因。若剩余差异只是固定容量假设的保守性，也如实报告，不能强行制造结构错误解释它。

### 2.3 用资源下界限定排查方向

固定 0.9、所有当前 logical payload 都计为 DDR traffic 时，可直接复算 `bytes/(4.2e12×0.9)`：

| 参数点 | 当前 DDR 字节假设 | 单独 DDR 服务 µs | 相比 CUPTI |
|---|---:|---:|---:|
| Sum 8192×8192 | 134234112 | 35.512 | +3.52% |
| Sum 16384×8192 | 268468224 | 71.023 | +8.96% |
| ReLU 2²⁶ | 268435456 | 71.015 | +9.65% |
| ReLU 2²⁷ | 536870912 | 142.029 | +12.35% |

这是在现有流量和容量假设下的诊断下界，不是实测 DDR 流量或另一套生产 cost model。
尤其大档 ReLU：即使所有其他成本都被理想重叠，保持同一流量假设也不能通过 10%。
所以不能只增加 residency 或更换调度顺序，声称必然解决全部残差；需检查流量/缓存假设与测量条件，或者诚实保留该容量假设下的精度限制。
不能为了通过而反推一个 cache hit rate、改字节数或把利用率改成 1.0。

## 3. 集中的成本参数对象

新增小型 backend 模块 `cost_policy.py`，不新增 registry 或通用配置框架。

```python
@dataclass(frozen=True)
class H200CostPolicy:
    schema_version: str
    policy_id: str
    architecture_profile: str     # H200_SXM.microbench
    memory_max_util: float        # 全部分析方法固定 0.9
    compute_max_util: float       # 0.9，明确的既有计算政策
```

约束：参数有限且在 (0,1]；本轮只有一份 0.9/0.9 冻结政策，所有分析方法共享，不设置按方法选择利用率的表。
本轮不开放任意用户调参 CLI，也不根据 kernel 名称、shape、误差或 CUPTI 选择政策。

在任何 cost 绑定之前，增加唯一显式上下文：

```python
@dataclass(frozen=True)
class SourceAnalysisContext:
    schema_version: str
    analysis_method: str          # existing_composition / nonperiodic_resource_bound
    cost_policy: H200CostPolicy
    residency: SourceResidencyEvidence
    selected_resident_ctas: int
    native_multi_cta_policy: str
    selection_reason: str
    semantic_digest: str
    structural_plan_digest: str
    specialization_digest: str    # 规范化参数、shape overrides、scalar-buffer bindings
```

因果顺序为：semantic/Work 结构 → 结构适用性与预算 → context → cost → TileSight。
“Timing 已完整”不能是 context 选择条件。若已选方法的 cost 不完整，返回 incomplete 并保留选择原因，不能通过修改容量参数或切换方法隐藏失败。
不以 periodic 调度成功与否决定是否按资源下界；必须在调度前从 semantic/graph 的周期标注和结构识别是否属于本次适用域。
context 显式传给所有 binder/native/periodic 调用，禁止线程全局变量、ContextVar、按调用栈选参数或临时 monkeypatch。
低层独立入口未收到 context 时，调用同一个纯结构 resolver 生成；收到时核对来源一致，不能分别另选默认值。
`specialization_digest` 覆盖实际使用的 parameter_bindings、buffer_shape_overrides、scalar_buffer_values；同一棵树的不同绑定不能误用上次预算。
context 的确定性 digest 包含完整 cost policy、capacity 值及来源、allocation 假设、选择结果与上述三个输入摘要。各 projection 保存该 context digest；原有 cost digest 同样纳入它。沿用现有稳定 JSON 编码，不另创一套序列化框架。

消费方式：

- memory binder 显式 `make_op_group(..., max_util=policy.memory_max_util)`。
- operation binder 使用 `arch.sm_count / policy.compute_max_util`；移除 `inspect.signature(make_op_group)` 的耦合。
- 各 projection 的 JSON 保存 policy payload；digest 包含政策，确保相同 Work 在不同政策下不能误认作同一 cost。
- native/periodic 内所有重新绑定调用使用同一 context；不得出现一份报告里 memory/native 各用一套政策。
- 每个原有资源 owner 保持不变，phase 内同资源累加、不同资源 max 的现有规则不变。

不同分析方法只改变官方调度/时间组合方式，不改变各资源容量折扣，也不为 GEMM/Attention 留成本旁路。

## 4. 从源码推导驻留约束

新增 `source_residency.py`，输入 semantic facts、execution-region plan 和 H200 容量事实。输出只包含源码能证明的约束与假设。

```python
@dataclass(frozen=True)
class SourceResidencyEvidence:
    schema_version: str
    status: str                   # complete_source_budget / unavailable
    threads_per_cta: int | None
    warps_per_cta: int | None
    shared_bytes_per_cta: int | None
    resource_limits: tuple        # threads/warps/shared/block limits
    source_budget_limit: int | None
    allocation_policy: str        # all_visible_independent_shared
    semantic_evidence_ids: tuple[str, ...]
    assumptions: tuple[str, ...]
    reason: str | None
```

H200 容量表独立于 cost 吞吐表：每 SM 2048 threads（64×32）、64 warps、32 blocks、228 KiB configurable SMEM；复用官方 arch 字段（如 smem），缺少的固定架构字段放在同一有来源的 H200 容量定义，不能散落于调用者。
容量来源为 [NVIDIA Hopper Tuning Guide 的 occupancy 说明](https://docs.nvidia.com/cuda/archive/13.0.0/hopper-tuning-guide/index.html)，并与所选 TileSight H200 arch 核对；不从设备当前 occupancy 或 CUPTI 倒推。容量只是源码预算的硬件参照，并非报告实际occupancy。

计算：

```text
threads = product(semantic launch.block)
warps = ceil(threads/32)
shared = 对符合条件的共享分配计入预算字节
source_budget_limit = min(thread_limit, warp_limit, block_limit, smem_limit)
```

只数共享存储，fragment 不等于 shared。单个 buffer declaration 只计一次，不按每个访问或 phase 重复计。
零 SMEM 不限制 residency；无法确定 dtype/shape/分配域时返回 unavailable，不能当 0。
不推断 lowering 的共享复用或寄存器数量，不声称这是编译后真实 occupancy，也不声称是 actual residency 的严格数学上界。
初版采取“所有可见、适用的独立共享分配同时存活”的保守预算，不做复杂 lifetime 优化；存在 alias/reinterpret 或未知 allocation 关系则必须 unavailable，不能选择多 CTA。
只使用源声明字节预算，不猜测 compiler allocation rounding、hidden reserve、padding；相应限制明确记录，不把源码预算叫作精确硬件分配。

预算总和超容量时返回 unavailable，不能据此断言 kernel 非法（源码声明可能被复用）。仅有独立可证明的硬件违规才报错误。不将算出的零值偷偷 clamp 成 1；走已有分析方法时必须明确其假设和原因。

## 5. 多 CTA 的结构适用域与回退

初版只改变满足以下条件的非周期分支：

- semantic 和 Work/topology 完整，单一普通 static grid；
- 没有 periodic/persistent、cluster/cooperative 语义、多个 actor 的 warp specialization；
- 没有尚未表达的跨 CTA 依赖；
- execution-region 为静态有限顺序的 phase/sequence；并行轴已由 Work 消费。未解析条件或运行时 temporal loop 不在本次扩展域；
- 源码驻留预算完整。Timing 完整性在政策选择后单独检查，不能反向决定政策。

上述判断只基于结构和语义，不基于 GEMM/Attention/elementwise/reduction 分类。
`periodic.status != complete` 不能单独作为适用条件：unsupported periodic kernel 不能被误当作无周期 kernel。

适用且 source_budget_limit > 1：选择 `nonperiodic_resource_bound` context（与所有路径相同的 memory=0.9，compute=0.9）。

```python
NativeModelOptions(
    resident_ctas_per_sm=source_budget_limit,
    multi_cta_policy="resource_bound",
    ...,
)
```

适用但 source_budget_limit=1：保留既有单 CTA 分析方法和显式 0.9/0.9 政策，不采用多 CTA 资源下界假设。
不适用或源码驻留 unavailable：保留已有执行路径，报告具体未应用原因；不是隐藏 fallback。
不改变 periodic/persistent 的现有调度选择、驻留政策和 0.9/0.9 数值。它们使用新的统一 context/参数模块，因此仍必须数值回归，不能因“按理没改”跳过。
LaunchIR.residency 与 NativeModelOptions 的实际选择必须一致，不能一个写 1 另一个写 7。

资源下界沿用官方公式及 tail 处理，不在 adapter 复制公式：
`max(single_CTA_completion, max(resource_service × resident_CTA_count))`。
不是将总 latency 除以 residency，不删除任何资源或语义依赖。

## 6. 输出与解释

native 输出新增结构化 residency evidence 和 selection：选用的 CTA 数、policy、适用性、拒绝原因。
明确报告 `nonconstructive_resource_bound`：资源/依赖约束下的估计，不是可执行调度或已证明可实现的性能。
非周期 II 仍为不适用；不伪造 periodic best/worst 搜索结果。即使为兼容保留两项相等的输出，也必须说明其并不是搜索区间。
保持 phase→Timing、Work、cache 证据可追溯；phase 完成时间不因多 CTA 组合而改写为“实测 phase 时间”。

JSON 新字段按现有 codec/schema 演化约定处理；冻结原始报告保留历史读法，不为旧报告填造新 evidence。

## 7. 不回退的明确验收要求

开工前绑定当前 src 逐文件 SHA256 与原始报告，不能只引用脏工作树的 HEAD。保留当前正式预测，不使用本轮敏感性试算作为旧正式基线。

### 7.1 GEMM / Attention 必须全部保留

基线：[变量表完成后的比较清单](manifests/large-kernel-variable-table-cupti-20260909.json)和原始报告归档。

- GEMM：8192³、16384×4096×8192；
- MHA：S=8192、16384；GQA：S=8192、16384；
- 额外保留 GEMM 16384³ 的模型完整性，但其原 CUPTI 不稳定，不冒充精度通过。

六个稳定点逐点要求：

1. 正式入口 complete，不能改走专用 composite 输出来冒充通用 DAG 结果。
2. 原始 PrimFunc、semantic/Work 数量、phase IDs、dependency/carry/token/region 结构不变。
3. periodic DAG 仍由官方 scheduler 消费，迭代数与数据依赖不变；v0.3 固定政策，故 phase Timing、II、kernel latency 应与旧值相等（rel_tol=1e-12、abs_tol=1e-15 s）。等价最优 order 的列表顺序不是数值回退依据，但所有依赖必须满足。
4. 使用同一冻结 CUPTI 的精度仍满足 10%，不能只看平均误差。
5. v0.1 的“误差最多增加1个百分点”被上述更严格的数值不变规则替代；任何非舍入级变化先停止查明原因，不放宽阈值、不加 family 特例。
6. 不增加 incomplete、unknown/fallback、缺失 phase 或改变 search_complete 披露；允许新增明确的政策说明。

这里“不回退”是功能、结构、政策及数值保护；不要求序列化时间戳逐 bit 不变。因为 v0.3 不改变六点的政策，要求它们的预测数值不变是合理且可测试的。

### 7.2 本轮目标与已有 Add

- Sum/ReLU 四点：全部 complete，使用源码推导的驻留值，每点误差 ≤10%；不能使用诊断时手工给的 2 CTA。
- 既有 Add 2²⁶/2²⁷：正式入口 complete，不得比旧绝对误差变差，目标 ≤10%。
- 所有结果附独立组间区间；边缘误差跨 10% 时标记 borderline，不当稳定通过。
- 重用原始 CUPTI，不重新测到满意为止；只在身份或环境数据确实失效时另立记录。

10% 是不变的最终精度目标，不是当前方案已经保证的结果。若多 CTA 接线通过工程验证但仍存在第2.2节的超限项，分别报告“接线已验证”和“精度未完成”，不得宣布完整精度验收通过；按冻结诊断记录继续设计，不改利用率、不放宽目标。

## 8. 实施顺序和每步验证

### A. 冻结与独立设计审阅

交付本文、源代码身份、受影响调用清单和冻结矩阵。独立 session 审查政策边界、驻留计算和六点保护；通过后开工。

### B. 集中 cost 参数

先迁移 context/参数归属和解释字段，尚未启用新方法时统一保持既有 0.9/0.9，不同时改 grid。
针对 tensor、CUDA/SFU、reduce、DDR/L2/SMEM 核对容量/利用率/缩放公式；确认 compute policy 不再依赖 make_op_group 的函数签名。
每个阶段均保持同资源唯一 owner；默认 binder 与 native 内重新绑定的 policy/digest 一致。
此时跑一次六点正式预测，数值必须不变，作为增量定位；最终仍核对新增结构选择不会误选六点，不反复做无关扫描。

### C. 源码驻留与官方多 CTA 接线

实现结构判断、SMEM/threads 预算、selection，启用非周期正式入口的新 context。
合同用例：0 SMEM、多个 shared、fragment 不计、符号形状、未知 alias、线程边界、零容量、上限为 1、尾波、periodic unsupported、persistent/warp-specialized 不误选。
至少验证 1/2/7/8 等不同上限确实作为参数传递，没有 kernel 名字、误差、CUPTI 路由。
复用官方 resource_bound 输出，不建立本地调度器。

### D. 固定政策下的剩余误差诊断

按第2.2节逐项复算，保存原始预测、单因素诊断预测和差值，不覆盖任何冻结记录。
只使用现有官方 API 做只读试算，不改生产公式。无法从现有 CUPTI 总时间唯一确定的原因保持“待验证”。
若发现额外结构修复，先形成有证据的方案补充并独立审阅，再实施；不能通过本轮审阅预先授权任意后续 hotfix。
需要新 runtime 观测时先记录所需信息和实验条件，不扩大为全仓重测或新定标。

### E. 正式回归与交付

- 全部受影响 CPU 合同：source binding、variable table、work、cache、官方 H200 capability、native/periodic；既有失败和依赖 skip 单列，不改 expected 做绿。
- 183 环境，当前源码重新抽 IR，完整跑六点 GEMM/Attention、三点额外模型/回归（GEMM 大档与两档 Add）、四点 Sum/ReLU，共 13 个模型点。CUPTI 复用原始稳定样本。
- 运行 wheel 构建与隔离安装，验证新 policy/residency 模块包含在包中。
- 对最终 diff 开独立代码 review，审计策略、所有权、证据与不回退矩阵；通过后更新正式架构/说明及实现报告。工程完成与精度完成分别给结论，不能掩盖未达标点。

不做全仓重复扫描、旧 cost 路径大清理、新 NCU/CUPTI 测试框架。上述工作各执行一次；review 引入变更时只重跑受影响部分。

## 9. 待解决问题，不阻塞本轮

- actual occupancy、寄存器限制和 compiler-introduced shared reuse；
- resource_bound 的可构造调度证明；
- 其他硬件或新定标的容量政策；当前 H200 0.9 不属于本轮调参范围；
- temporal loops、多个 actor、persistent/cluster 的一般多 CTA 调度；
- 跨 launch 热缓存、bank conflict、事务放大等进一步模型精度。

如果本轮案例需要上述能力才能通过，必须说明边界并回到设计，不以临时参数补丁跨过去。
