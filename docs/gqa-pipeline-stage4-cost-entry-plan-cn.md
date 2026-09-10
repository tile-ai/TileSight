# 第 4 步：官方 H200 成本、完整时间与正式入口

版本 v0.1，实施完成并独立 CODE PASS。源拓扑候选与入口/数量上下文补充均已独立审阅通过。
见 [独立设计审阅](validation/gqa-stage4-cost-entry-design-review-20260910-cn.md)。
前置：[第 3 步 CODE PASS](validation/gqa-stage3-periodic-code-review-20260910-cn.md)。

## 1. 要完成什么

把已经证明的源流水用于正式 `profile_source_file`，而不是提供另一份手工 GQA 模型。
本步仍然只读 Python/TIR，成本全部来自固定官方 TileSight H200 microbench 配置。
不读取 kernel CUDA/PTX/SASS/二进制，不运行新的定标，不调用 FA3 完整模型替代 DAG。

完整链路为：

```text
Python 文件及明确的函数、特化参数、输入形状
  → get_tir → 现有参数/变量绑定与 semantic/resolved graph
  → 完整有限同步、数据版本、周期平移证明
  → 同一份 SourceWork（时间重复由流水实例拥有）
  → 官方计算吞吐绑定 + 官方 cache/访存带宽绑定
  → 每个源 phase 的 Timing → 每个实际实例的唯一 Timing
  → 官方周期排程与有限图完成时间
  → 官方 native grid/wave 组合
  → 正式 JSON 中的 II、首尾、完整 kernel-body latency 与证据
```

## 2. 正式选择规则与旧路径

选择依据只能是结构覆盖。第 2 步已经维护“显式异步事实是否被现有 periodic annotations
完整覆盖”的查询。对于覆盖不全、但第 0～3 步通用源流水能够证明完整的情形，走本步新增路径。
不根据 kernel 名称、目录、Attention/GEMM family 或用户 `gemm=True` 选择。

`schedule_source_dag` 负责该结构选择；结果携带同源的流水投影与成本记录。
`model_source_native_latency` 只消费与当前 source/context digest 一致的结果，不能自行另猜结构。
失败保留明确原因，不转回 serial 总时间。已有简单周期与普通同步路径继续保留原行为，
本步不顺便改旧公式或全仓路由。

新增证据字段只在新流水路径启用时输出；未启用时保持五例旧 JSON 不变。
比较用 composite 结果不能成为正式选择值；新流水的正式结果与是否能匹配 FA3 无关。

### 正式文件入口的两项通用补充

真实文件验收发现并经过独立设计审阅的入口缺口：

- `profile_source_file(..., source_root=...)` 原样转发已有 `KernelEntry.source_root`，
  支持包内相对导入。它是 kernel Python 包的根目录，不是 `tilesight_source_root`。
  默认仍为 None，不猜测 TileOps 目录。
- `input_values` 允许绑定已有 registry 唯一注册的外部 shape Var 身份
  `("shape", parameter_index, dimension)`，只接受非负整数。不能按名字猜含义，
  同名多身份、tensor/标量混淆、shape 与显式 tensor 元数据冲突均报错。
  后续仍走同一个 `WorkloadValueResolver`，不绕过变量求值。

8192 与 16384 的序列长度通过此正式输入传入；builder specialization 只交给 `get_tir`。

## 3. 工作量与成本绑定

使用现有接口：

- `project_source_work(..., externally_iterated_axis_ids=..., lift_periodic_axes=False)`。
- `bind_source_operation_costs(..., source_work=同一对象)`。
- `bind_source_memory_costs(..., source_work=同一对象, cache_policy="auto")`。
- 现有 `_combine_phase_timing` 合并计算和访存，检查一个资源只能有一个 owner；
  合并规则仍由官方 `OpGroup` 提供，不新增常数或经验折扣。

从第 3 步周期坐标表及实际实例读取已经外部展开的时间轴，恰好排除一次；
Parallel 元素数和 tensor tile FLOPs 留在单次 workload 中。零轮尾部、恒假分支不生成执行实例。
每个实际工作实例引用其唯一源 phase Timing。TMA/WGMMA 的 start/done 不重复计成本。

对所有映射到同一周期节点的实例记录其静态 workload、domain、官方计算/访存证据及 Timing 身份，
不只比较最终浮点时间。数量本身必须有完整的确定性解释，不能把非均匀数量上界当成一致性证明。
逐节点 context digest 只证明复用了哪一份静态输入，不证明真实缓存内容每轮相同。
本次使用官方静态 phase cache/service 估计，在首轮、内部窗口和收尾复用这一名义成本，
作为数值旁明确标注的建模假设；不新增动态缓存地址序列模型，也不声称已证明逐轮命中率不变。

变量归约后的整数不能冒充原始数量是精确值。`prepare_source_values` 将已有
`WorkloadValueAnalysis` 附加为 `SourceDAG.quantity_context`，包含原/model bundle digest
和完整求值记录；不修改旧 bundle 内容或旧成本路径。新流水入口核对模型 digest，拒绝
`maximum_workload` 数量被用于统一 CTA/周期成本；已经归约但缺少此记录的旧快照必须
从原始 source 重绑定。原始未归约入口仍直接检查表达式。依赖 block 轴且不能证明跨 CTA
恒定的结构分支也不允许由 CTA0 代表全 grid。新成本 JSON 保存此 context，正式测试同时保存
original bundle 供确定性重放。

每个 phase 保留：source operation、domain ownership、计算/访问量、官方绑定和 fallback、
cache 输入与结果、资源服务、completion、最终提交 Timing。已有 memory binder 的
`fallback_streaming` 仍须显式报告，不得伪装为已经预测了命中率。

### 必须核验的 16 个元数据项

第 3 步的 `requires_zero_work_metadata` 是待完成义务，不是已经证明其性能成本为零。
必须同时满足：没有未消费的计算/访存 workload，两个官方成本投影均 complete 或 not_applicable，
合并 Timing 的 latency=0、resources=空。任一不满足则本路径不 complete；不得直接忽略。
这些项的循环边界/控制依赖由同一变量与同步计划消费，零 Timing 不意味着删除语义。

## 4. 周期 II 与有限 CTA 时间

使用第 3 步后端桥接，不改官方排程算法。公开有界搜索配置，报告搜索是否完整。
同时从有限源图的确定性拓扑序中取一个已验证内部窗口，按资源提取候选顺序，
通过官方 `ResourceOrderCandidate` / `extra_orderings` 提交。它不是固定顺序或 fallback；
官方仍须完整验证依赖、token、资源约束，后面仍须验证有限图提升。
显式记录候选来源、代表窗口、输入 digest、资源全覆盖和官方搜索结论。
首个真实探针中普通 beam 的 8 个候选不可行，源拓扑候选可行；这不能被说成全局最佳。
分别尝试官方返回的 best/worst witness；有限资源顺序扩展成环时拒绝该候选并记录原因，
不能换成一个隐藏串行顺序。两个候选有限完成时间的大小顺序可能与 II 的大小顺序不同，
报告按实际有限时间排序，并保留原 witness 身份。

内部排程以两轮组合周期为单位，同时报告组合周期 II 与除以 2 的每逻辑轮 II。
真实完整有限图保留全部入口、prologue、mainloop、epilogue 实例，调用官方 finite helper，
不使用 `first + N*II` 代替有限计算，也不把 N=1 finite helper 的 steady=0 当作内部 II。

完成锚点只能由明确的源事件集合定义：

- 首个完整重复窗口的全部工作完成：报告其窗口范围及包含的实例，不声称它就是首个输出 tile。
- 最终所有实际工作完成：与有限 makespan 核对。
- 若无法从源树定义“首个输出 tile”的完成，明确该项未提供，不随意选择最早的 MMA 当作首轮。

对于 finite helper 未公开的完整 phase start trace，本步不伪造实测/实际时间线。
周期 witness 的 starts 仅标为稳态排程。

## 5. grid/wave 的具体接法

### 5.1 空间输入

静态 grid/block 继续来自 bound semantic launch。首先检查所选 CTA 的控制次数和 workload
可用于整个 grid；例如 causal 的时间循环依赖 block 坐标时，不能拿 CTA0 代表所有 CTA。
首轮对此明确报告 `nonuniform_cta_pipeline`，不展开所有 CTA 来做另一套调度模型。
地址偏移不同本身不拒绝；需要区分地址变化与次数/访问量变化。

源层驻留界采用统一公式，而非 kernel 分类：线程数和 warp 数上限、block 数上限、
TIR 中显式 shared allocation 的已知容量。忽略寄存器限制并在报告注明。
线程/block 静态上限复用已有 H200 架构登记；每 SM shared 容量使用官方 H200 capability。
不把已有双缓冲数组又乘一次 stages，不把 fragment 算作 shared。

首轮 shared 采用唯一声明的 shared/dynamic_shared buffer 容量之和作为显式配置需求，
不声称恢复 lowering 后 shared reuse 或峰值 live range。未知大小不按零处理。
现有旧 native 路径多处仍显式使用 1 CTA/SM：本步不得声称它已经实现此公式；
新 helper 对本路径通用使用，旧路径数值迁移留在后续统一工作，不夹带改变冻结结果。

### 5.2 将已算好的 CTA 结果交给官方 native

第 3 步使用官方 finite helper，避免对四千余节点的 N=1 超周期再做一次无意义的周期搜索。
为复用官方 grid/wave 组合，需要一个明确的层级边界：

```text
TileSight 算出的有限 CTA makespan
+ 同一有限图逐资源服务总量
→ 仅用于 grid 的 CTA 完成摘要 Timing
→ 官方 NativeModelOptions(multi_cta_policy="resource_bound")
→ grid/wave 完整时间
```

这份摘要不是新的 semantic phase，也不重新估计 workload cost；它引用完整有限 DAG、
全部原 phase Timing 和 witness digest。正式报告仍展示原 phase，不把整个 CTA 冒充 tile 操作。
资源服务总量必须由实际工作实例的官方 Timing 加总，与有限资源顺序的所有使用者一致。
每资源总 service 不得超过该合法有限图 makespan（数值容差除外）。

通过官方 frontend 构建一个仅用于 grid 组合的单操作区域，Timing 来自上述摘要。
调用官方 `model_native`，不复制其 wave、tail 或 resident-group 公式。
显式使用 `wave_policy="native"`，不借用 legacy head penalty。
多 CTA 的 `resource_bound` 是明确标注的资源上界估计，不宣称已经构造跨 CTA 的精确流水。
不使用专用 GEMM/FA3 grid 公式。

摘要区域上的 native liveness、cache 或单 phase trace 不代表原流水的同类证据。
原流水的阶段、依赖、数据版本、cache 及成本证据继续引用第 0～4 步原始记录，
摘要只用于空间组合。验收必须核对摘要的每项服务总量及 makespan 来源。

初版沿用现有官方 binder 的每 SM 名义带宽与 cache 上下文，不虚构尾波重定标。
`model_native` 的 active-SM、tail、residency 及是否提供 wave-bound cost context 全部报告。
需要特定尾波带宽重绑定但当前 binder 无法支持时列出假设，不将其伪装为已验证的精确尾波成本。
kernel launch 和 host dispatch 都设置为 0；输出名称保持 kernel-body latency。

## 6. 实施与验证

1. 先独立设计审阅，确认第 5.2 层级摘要合法，不是复制算法或隐藏 serial fallback。
2. 实现统一每实例工作量/官方 Timing 绑定、16 个零工作义务、来源/上下文一致性记录。
3. 接入官方周期、有限结果及 grid；再接正式 Python 文件入口。
4. 183 fresh `get_tir`：8192 与 16384 两个主测例；分别保存原始 TIR、完整 bundle、
   source/input digests、所有 workload/Timing/同步/周期/有限/空间输入输出。
5. softcap 非零与 causal true 至少各一例：支持则完整分析；否则给出真实边界原因。
6. 五个旧冻结测例重新投影：GEMM、旧 Attention/GQA、elementwise、reduction、TopK。
   只允许已说明的非数值证据变化；时间不可静默回退或改变。
7. 合同测试覆盖成本 owner、metadata 零值、时间轴恰好一次、非均匀 CTA 拒绝、
   正式入口调用、旧串行 guard、JSON 可复算以及官方依赖固定版本。
8. 独立代码审阅，修复明确阻断后复审；随后全目标最终独立审计和文档。

不跑全仓扫描、不跑新的 CUPTI 对比、不用实测倒推成本。

## 7. 本轮验收不混淆的结论

- 源依赖解释完整，不等于知道 lowering 后全部机器指令。
- 官方能力和 DAG 的理想预测，不等于承诺硬件一定达到该时间。
- 有界搜索的最好候选，不等于全局最佳。
- 同一个 CTA 的可行有限排程，不等于多 CTA resource bound 已构造了跨 CTA 排程。
- 首个完整重复窗口的完成，不等于首个输出 tile 的完成。

以上必须体现在数值旁边的 scope/assumptions 中，不藏在文档末尾。
