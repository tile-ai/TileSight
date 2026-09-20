# 按 CTA 上下文递归求值的循环执行分析

日期：2026-09-20。基线 `9065a328a9357d7da33cbabb89b61f8361a0e2d0`。
分支 `fix/contextual-loop-execution-20260920`。版本 v0.3，状态：A 和 named 同步修正已通过独立审阅；B1 实际执行覆盖已实现、验证及审阅，B2/B3 成本与正式入口接线、C 测试迁移尚未完成。验证范围详见 [A 实施记录](../validation/contextual-loop-execution-20260920-cn.md)、[named 同步修正记录](../validation/named-barrier-generation-20260920-cn.md)和[B1 实施记录](../validation/contextual-loop-stage-b1-20260920-cn.md)，不将两个代表 CTA 验证等同于全部 CTA 或正式 latency 接线完成。

## 1. 本轮解决什么

已有语义树能表达嵌套循环，变量解释器也能按轴身份和局部标量状态求值。
缺口不是「不能读两层 for」，而是正式异步流水入口要求所有 CTA 和外层迭代共享固定的时间轴长度。
数量归一化保存的上界不能当成每次循环的实际次数。

本轮增加一个上下文循环执行分析环节，在现有语义树之后工作，不重写 TIR extractor，不另建算术表达式解释器。
目标是让旧 persistent Attention 输入在正式 Python/TIR → TileSight 路径得到有限、可解释的 latency。
整体组合采用用户已批准的简化策略：在相同执行环境下比较完整 CTA 执行时间，选择最长者；不能把不同路径上各阶段的最大值拼成不存在的 CTA。

不识别 GEMM、Attention 或 persistent 名称。规则根据轴绑定、循环边界表达式、分支、局部状态和同步操作决定。
TileSight 仍固定 `48e4158`，使用其已有成本和 DAG 分析；预览版适配在另一分支。

## 2. 现有组件及变化边界

| 组件 | 已有职责 | 本轮增量 |
|---|---|---|
| `model/values/resolver.py` | 常量、输入、定义引用、轴身份、表达式求值 | 复用；只在已有接口不能承载精确上下文时小范围扩展 |
| `model/values/finite_state.py` | actor 私有标量状态及操作前快照 | 补齐必要的循环边界表达式根；状态跨外层迭代保留，不每轮重新初始化 |
| `model/values/analysis.py`、`contracts/source/values.py` | 归一化值与原表达式/选择策略证据 | 保留来源，禁止将 `maximum_workload` 改名为 exact；必要时补明确上下文引用 |
| 新上下文循环模块 | 无 | 用同一 resolver 和状态快照求每次循环的起点、次数、有效分支及退出范围 |
| `model/graph/synchronization.py` | 按 actor 枚举动作及同步关系 | 消费上述精确循环上下文；沿用 barrier generation、issue/completion 和状态证据 |
| `model/graph/cta_execution.py` | 固定时间轴下的 CTA 程序分组 | 扩展到上下文相关时间轴；不靠每个轴的全局最大值证明等价 |
| `model/backends/tilesight/source_pipeline_classes.py` | 独立单驻留、单波 CTA 的有限图成本与最长 CTA 组合 | 复用其官方成本及最大完整 CTA 时间组合；新旧入口统一按证明结果路由 |

数据记录放在 `contracts/source/`，求值放在 `model/values/`，控制流和实例关系放在 `model/graph/`，TileSight 组装保留在 backend。
不添加第二份模型参数、隐藏 cost provider 或按算子名称的分支。

### 2.1 CTA 不是最外层循环

递归入口是一次 launch 的语义根；CTA 的身份来自 `block_binding` 轴的 `binding_tag=blockIdx.x/y/z` 和 launch.grid，按轴 fact ID 绑定坐标。
不按变量名字、循环层数或 kernel 名称推断 CTA。仅有 x/y 轴时补齐的 z=0 是展示坐标，不制造不存在的语义轴。
有多个相互不兼容的 launch domain 时沿用现行拒绝边界，不把它们归为同一 CTA。

为每个 CTA 建立坐标上下文，再递归处理其 actor 内的所有有限时间循环。逻辑任务编号是表达式结果；一个 CTA 可依次领取多个逻辑任务，任务量仍归该 CTA。
空间 tile/线程轴不作为逐元素时间迭代展开；它们继续属于 Work 的参与域/形状。actor 的参与线程映射由已有线程分区证明负责。

## 3. 上下文与输出

每次循环求值输入至少包括：

- 原 semantic/bundle 身份和数量归一化记录。
- CTA 轴坐标（按 fact ID，不按变量名）。
- actor、所有外层时间轴坐标、当前参与线程域。
- 当前操作前的局部标量状态，以及显式用户输入。
- 被求值循环的轴、起点/次数表达式和所属 region。

输出为可审计的循环访问记录：循环 ID、actor、CTA/外层坐标、状态序号、原表达式、求出的起点/次数、有效退出位置及来源证据。
它与实际动作实例使用同一份求值结果，不允许记录用一套次数、建图再查另一套上界。
格式使用 frozen dataclass；必要的公开 JSON 使用 `asdict`/既有 payload 机制，不另建编解码框架。

规则：

1. 固定循环直接使用固定次数；上下文循环在进入该循环时求精确次数。
2. 只用 shape/配置/已知轴与状态就能求值时，不要求用户提供 tensor 内容。
3. 真正依赖输入内容时沿用显式输入接口；仍求不出则明确报错。不能用上界继续冒充精确执行。
4. 退出只作用于所属循环，不能误停同 actor 的其他循环或另一 actor。
5. producer/consumer 各自保留私有状态；由原同步关系连接，不把两个 actor 当成顺序执行。
6. 时间迭代只由实例展开计算一次；tile 空间轴仍属于单次 Work，不再额外乘线程数或外层循环次数。
7. 有限枚举保留预算；超预算给出具体原因，不截断成成功结果。

### 3.1 一个递归执行器，不限定嵌套深度

扩展现有 `synchronization._Builder.walk` 的递归执行，不写一个「二重循环识别器」。抽离的上下文模块只回答边界求值和记录问题，不再遍历一遍语义树。

```python
visit(region, context, actor_state):
    # context: launch/CTA、actor、外层时间轴与参与线程；全部按身份绑定
    if region 是顺序结构:
        依次 visit(child, context, actor_state)
    elif region 是时间循环:
        bounds = resolve_bounds(region, context, actor_state.before_view())
        for coordinate in bounds:
            visit(region.body, context.bind_axis(region.axis_id, coordinate), actor_state)
            # break 由其所属 loop 捕获；不吞掉其它 ValueError
    elif region 是分支:
        visit(被当前上下文选中的子树, context, actor_state)
    elif region 是操作:
        记录原操作的实例和操作前状态
        执行原有同步/依赖处理
        更新被后续地址、控制或工作量引用的标量状态
```

未知输入条件、线程内分歧沿用现有支持边界，不能随意选择某一条路径。循环起点和次数在进入该循环时求一次；循环体对边界变量的后续写入不会反向改变本次 for 的已求值范围。
退出使用携带 `loop_region_id` 的专用内部信号，由对应循环处理。优先支持已有明确声明的 break；未解码的 continue/其它控制不能猜测为 break。
零次循环也留下访问记录，未执行的 body 标明不活跃，不能因没有动作而被补成一次默认操作。
根节点不是 CTA 循环；新的记录仅把每个操作实例归属到显式 CTA 上下文，不改变原 semantic tree。

本轮起点边界：固定起点或已绑定输入能全局精确求出的起点受支持。`prepare_source_values` 对只能在外层迭代上下文中求值的动态起点仍明确返回 `SOURCE_VALUE_UNSUPPORTED`；不绕过该前端条件，不承诺这种起点已支持。
次数支持上下文相关求值，递归深度不写死；这与暂不扩展动态起点是两个不同维度。实际目标所有时间轴起点均为 0。

### 3.2 最小接口与身份

计划新增 `contracts/source/iteration.py` 的纯数据记录，至少包含：

```python
LoopVisit(
    loop_id, region_id, axis_id, actor_id,
    cta_coordinates, outer_iterations,
    state_sequence, start, trip_count, executed_iterations,
    extent_expression_id, exit_control_id=None,
)
```

记录装在已有同步结果的可选 `loop_visits=()` 中，来源由同步结果的 semantic/schedule digest 与显式 quantity-context digest 绑定；正常旧入口的默认值保持空。
数量解释器在构建时验证 `quantity_context.model_digest` 对应当前 bundle，禁止使用过期/缺失的归一化记录。
动态次数必须追到原表达式并在当前坐标/状态中精确求值；原 `maximum_workload` 记录保留，不将它篡改为 exact。
FiniteScalarState 的根集合补充这些边界表达式，避免归一化清空 `trip_count_expr_id` 后状态依赖遗漏。
操作实例继续使用已有 `PipelineInstance`/`SourcePipelineAction` 的 actor/时间坐标及外层同步对象的 CTA 坐标，避免新建重复 Work 容器。

### 3.3 准入与计数约束

旧 uniform 检查继续拒绝无证明的非均匀数量。用专用异常/结构化状态区分「时间轴可尝试上下文分析」和「访问形状/空间数量不完整」，不解析错误文案选路线。
只有全部访问的时间循环可求精确值、退出已解码、状态和同步证明完整时，新路径才能进入成本绑定。
所有被时间实例化的轴，包括本 CTA 中执行零次的轴，都交给 Work 的 `externally_iterated_axis_ids`；否则零次轴可能被 Work 再乘其全局上界。
报告的累计 Work 根据每个 CTA 的实际 workload-owner 实例求和；同步节点及元数据不被计为额外操作。

## 4. 与后续 Work、DAG 和整 kernel 时间衔接

先为完整 CTA 建出实际发生的操作、同步和访问版本关系，再由现有有限 DAG 组装器与官方分析器处理。
若现有周期折叠不能表示嵌套变化，本轮允许使用明确的有限 source-order 分析，不伪造周期 II 或最佳搜索完成标志。

单次操作的 Work 只有在形状、dtype、参与域和控制参数相同的情况下才能共用；时间轴由实际实例拥有。
「次数不同、单次 tile 大小相同」不能被误认为单次成本变化。
若实际遇到单次 tile 大小也随上下文变化，而当前接口不能携带，需单独显式投影或报告阻断，不能只修改次数准入检查。

CTA 等价分组是优化，不是正确性前提。至少比较完整动作序列、时间坐标、控制状态/同步参数以及单次 Work 条件；不以总迭代次数相同判等。
原有跨 CTA 访问独立性和成本上下文证明不跳过。内存路径继续使用官方已有静态缓存估计，不声称精确模拟每 CTA 的实时缓存状态。

`complete_source_phase_instances` 必须消费同一次 walk 给出的循环访问和不活跃记录，覆盖零次 body、退出后的后缀和动态分支未选子树；不能只检查归一化后的 `axis.extent == 0`，更不能把缺失动作补成一次操作。
跨 CTA 地址独立性原有全局范围证明若成功仍可使用；若保守范围因为已退出的假迭代/标量状态而无法证明，应使用同一真实 action 坐标和操作前状态求访问范围，再沿用原冲突判断。此项属于 B 的接线前置条件，不能省略后宣称成本可复用。

首轮沿用已有单驻留、单波、非 cluster 限制，覆盖目标 132 CTA 的源执行环境。超出此边界不得自动套同一个 max 公式。
报告保存所有已分析 CTA/等价组的次数、成员数、时间，以及被选中的最大完整 CTA；注明这是源层模型估计，不是实测，也不是对任意多波调度的精确求解。

## 5. 分步实施与验收

### A：精确循环上下文和控制执行

- 小型一/二/三层递归循环：内层次数依赖 CTA/外层索引；同名变量不同作用域；首轮/末轮/零次；局部状态更新；内层退出后外层仍继续。
- 一维/二维 CTA 坐标和不同语义轴名称得到相同归因；逻辑任务与物理 CTA 不能混淆；空间循环不错误展开成时间事件。
- actor 私有状态隔离，循环重复进入不重置整个 actor 状态；嵌套预算/未知边界/过期证据被明确拒绝。
- 独立手算实例序列与模块输出一致，不用生产输出生成 expected。
- 旧输入真实高层 TIR：132 CTA、256 assignment、512 query 子工作；124 CTA 两个 assignment，8 CTA 一个。
- `m` 与 `15-m` 配对，KV 长度 1…16，总 4352 个逻辑 KV 子工作；不能把归一化的 23 当实际次数。
- producer/consumer 同步及状态必须来自源语义，不以这些手算常数反向识别输入。

### B：正式有限 DAG、成本和 kernel 结果

- 在同步完整性成立后恢复 `profile_source_primfunc` 的旧 persistent 成功测试；下述独立核查发现同步阻断，不能把 A 完成等同于 B 完成。
- Work 发生次数、累计计算量及读写请求与 A 的独立手算对账；阶段实例、依赖和 buffer 复用关系完整。
- TileSight 得到有限正 latency；解释中明确 finite/periodic 类型、无虚构 II、最大 CTA 选择和内存近似。
- 原不均匀数量拒绝测试仍有效：只有携带完整上下文执行证明的新路径可分析，删掉/篡改证明仍不能放行。
- 保持 GEMM、WS GQA、Sum、GELU 四个正式示例的原结果；不改硬件能力表、成本公式或 occupancy 策略。

### C：测试职责迁移及发布

- 先验证正式路径，再处理遗留 13 条失败。旧私有 region/class 名称不属于产品合同；仍有价值的分支、倍率、访问和依赖检查接到现行路径。
- 逻辑请求字节与 cache 唯一地址量分别测试，不能为了旧断言缩减 Work 字节。
- 不将真实成功预期改为 unsupported、skip 或 xfail。旧 helper 若不再被支持，列明调用者和退出理由后独立审阅，不直接掩盖其计数不一致。
- 定向测试先行；最终完整依赖环境测试、安装/报告合同按变更范围复验；不重跑全仓 CUPTI，不拟合误差。
- 实施前独立设计审阅；实现和验证后独立代码审阅。新失败、实际结构与假设不符时回到方案，不加 kernel 特例。

## 6. 明确不做

不读取 CUDA/PTX/SASS，不实现矩阵数据解释器，不细化寄存器模型，不改 TileSight 的流水算法，不研究非均匀多波最优分配，不新增动态缓存模拟，不混入此前合同整理提交。
没有证明的运行范围继续显示失败及原因；本方案支持通用递归结构，不承诺所有含数据相关控制的程序均可静态求解。

## 7. 设计核查发现的独立同步阻断

只读探针在真实固定 TileOps `95ba6cae` 高层 TIR 上，只替换循环边界求值和按 `loop_region_id` 传播 break，复用现有 FiniteScalarState 及同步协议。
CTA 0 的实际内层总次数为 34，尾部 CTA 124 为 17；九个时间轴交给现有 Work 的外部倍率归属后，129/129 compute 项完整，矩阵乘/搬运恢复单次 tile 数量。
这支持 A 的增量方向，但同步结果仍有 `named:1` 最后一代到达数 128/256 以及 `synchronization_event_cycle`。

这可能涉及旧源码协议或现有 named-barrier 解释，尚未做根因裁决。现有同参与者 bootstrap 反例仍保护这条拒绝规则，不能为了旧测例通过直接删除。
因此本轮先实施并验收 A（递归上下文解析、真实次数和 CTA 归属）；B/C 保持未完成。
在开启 B 之前单独审查源协议与 named-barrier 建模语义；若需要修改同步规则，补充有依据的设计并独立审阅，不把它混作循环次数修复。
未关闭前，正式入口仍不得返回成功 latency；不修改旧 persistent 成功预期、不跳过测试，也不将合成 Timing 测试当成 kernel 预测。

后续实测补充：同一冻结高层 TIR 的原 kernel 已在 183 H200 正常执行并通过数值参考检查；同组和异组启动的最小 named-barrier 握手也都运行成功。
因此不能以“旧 kernel 必然有问题”为前提替换正向输入。已将 named barrier 的每线程 ordinal 配代缺口单列为[通用修正方案](named-barrier-generation-20260920-cn.md)，独立设计审阅通过后实施。
该修正只闭合同步代次；完成后仍按 B/C 检查逐 CTA 工作量、正式成本接线和旧测试职责迁移。

实施结论补充：named-only 修复已通过独立代码审阅；两个代表 CTA 同步均 complete，主要 named barrier 完成代为 34/17，四个正式示例的预测值精确不变。第 7 节中的同步阻断已经关闭，下一步为 B，正式 persistent latency 仍未完成。

## 8. C 的旧测试迁移清单（独立只读盘点）

完整依赖环境 XML 中的旧失败来自 S3 三个函数、S4 六个函数、正式入口一个函数，共 10 个函数；其中四公式测试有四个失败子项，合计 13 条 failure。
只有 B 的正式有限路径成立后，才能迁移测试；不能先降低预期来通过。

| 测试职责 | 保留的合同 | 不再绑定的旧表示 |
|---|---|---|
| S3 执行域及首尾谓词 | 所有实际迭代、首尾分支、互斥选择、buffer 复用和 finalize 完整 | 特定 persistent region 名、actor_0/1/2、14 个 descriptor、11 个合并 Phase |
| S3 独立变更反例 | 结构不一致被拒绝，旧证明不能套用变更后语义，真实访问/依赖错误不能进入成本 | 所有变更统一交给旧 prove_branches；合法零次循环或未使用 buffer 不应天然失败 |
| S4 primitive/pointwise Work | 原独立单次计算公式、typed histogram、数量因素唯一 owner、Work 守恒 | 特定 operation 序号、旧 class 层计数路径 |
| S4 地址与字节 | 逻辑请求和唯一地址量分开；footprint/dtype/read-write 不丢失 | 以广播的唯一地址量替代逐逻辑点请求量 |
| 正式 capability | public API 成功、官方模型正 latency、禁编译/设备查询、composite 失败隔离、报告编码 | 在有限路径伪造 periodic II、最佳搜索或固定 class timing 字段 |

有限实例必须独立对账：132 CTA、256 assignment、512 query 子工作；KV 长度 1…16 各 32 次，总 4352 次。
互斥边界桶为 first=512、非 first 的 last=480、steady=3360；每个 query finalize 一次。不能再乘 actor 数。
单次 Q 搬运 16384 B，K/V 各 32768 B；WGMMA 2097152 FLOPs；reduction 为 8128 次 combine。
按源操作发生量累计：两个 consumer 的 Q 总请求 16777216 B，K/V 各 142606336 B，WGMMA 17408 次、36507222016 FLOPs。这些不是缓存分析后的 DRAM 流量。

旧 multiplicity helper 若仍导出且有不一致，应单列修复或退出审阅，不能仅迁走测试就宣称解决。
原已通过的 clear/write-vs-read_write、显式 dependency、carry 身份、无序多 writer 拒绝以及 Conv 单次 carry/identity 反例继续保留。
