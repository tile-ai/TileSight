# 工作量相关值分析：实施方案

版本：v0.2，2026-09-10。状态：A–E 已完成，独立 DESIGN PASS / CODE PASS。
见[设计审阅](validation/workload-value-design-review-20260910-cn.md)、
[实施与验证](validation/workload-value-analysis-20260910-cn.md)、
[代码审阅](validation/workload-value-code-review-20260910-cn.md)。验证范围和既有失败以实施报告为准，不代表全仓所有测试通过。

上位设计：[分类与解释边界](semantic-classification-and-interpretation-plan-cn.md) v0.2。
实证范围：[独立覆盖审计](validation/semantic-classification-coverage-audit-20260910-cn.md)。

## 1. 本轮交付

统一求解决定 workload 大小、循环次数、参与域以及必要访问/依赖关系的值，接入正式 source profile，
退出按 buffer 名称猜内容的路径。不是求解所有矩阵元素，不做 kernel 分类，不增加成本模型。

两层入口：

1. 构造/特化参数、IR 常量和 tensor 元数据足够则直接分析。
2. 不足时明确报错；用户通过同一 profile 接口提供必要的具体输入，再执行同一流程。仍无法解析则报错。

既有有限上界的提前退出使用最大工作量策略；这是明确记录的建模策略，不是实际执行次数事实。
名称、shape、dtype 上限不能自动成为 buffer 内容。无需内容的普通数据计算与地址不因数据未知阻塞。

## 2. 统一组件与职责

| 组件 | 输入/输出 | 边界 |
| --- | --- | --- |
| 分类与原始事实 | 现有 KernelPlan + S01–S11 对应表 | 沿用事实 ID、表达式和定义索引；不建立平行 AST |
| 外部输入绑定 | PrimFunc 参数身份、构造参数、显式 input_values → InputValueBindings | 只允许外部对象；拒绝用户填写内部 count/state；读取 tensor 内容必须显式，不自动执行 kernel 或从 GPU 下载 |
| WorkloadValueResolver | 事实索引 + 输入 + 查询位置/用途 → QuantityResolution | 唯一表达式和所需状态查询；按定义/轴/访问身份处理，不按名称猜作用 |
| 数量需求收集 | 轴、loop trip expression、domain/shape、必要谓词 → ValueDemand | 只请求实际消费者所需值，标明来源与影响区域 |
| 数量投影 | QuantityResolution → ModelQuantityView | 原始 SourceDAG 不变；派生视图只替换被证明或明确选择的模型数量，并逐项记录原始 fact ID、值、依据和策略 |
| 现有 Work/cache/region/backend | 同一 ModelQuantityView → Work/Timing/latency | 不在各层重猜数值，次数归属沿用现有唯一计数机制，使用官方 H200 成本 |
| 报告/错误 | 同一解析记录与后端输出 | 报告精确输入/推导/最大次数策略，缺失输入与未支持语义分开 |

`ModelQuantityView` 是现有 schema 的不可变派生视图，不是第二套图解释器。使用原 fact ID；
原始 bundle digest、投影 digest 和每条 override 同时保留。既有后端消费派生后的同一份 source，
报告保留原始事实及派生说明，不能将修改后的 loop 范围冒充源 TIR 的常量。

投影不能复用旧的 resolved_schedule：改变数量后清空该缓存，重新运行原 `resolve_schedule`，
再更新 `assess_source_dag` 和 `assess_periodic_readiness`。逐项验证 axis/loop/domain 和对应 region/
periodic annotation 引用一致。新增解析不以重建另一套 DAG 替代这一正式链路。
同一投影同步检查 launch、buffer/domain shape、access.region_shape 和循环范围，不只替换一处字符串。
按使用区域与查询上下文隔离结果；同名表达式在不同迭代/分支不能共享一个全局求值缓存。
输入内容只用于查询数量与选择执行场景，不能把实际 kernel 中的 load/arithmetic 改写成常量并删去其成本。
已知谓词的模型选择单独记录为控制事实的派生结论，由统一查询接口消费，不对原 operation 表达式做常量折叠。

## 3. 首轮接口

```python
profile_source_file(..., input_values=None)
profile_source_primfunc(..., input_values=None)
```

`input_values` 使用实际 PrimFunc 外部参数/参数 buffer 的唯一名称作为用户入口；绑定后立即转换为参数位置与事实 ID。
重复/歧义名称报错；列出合法键。不允许 `s_num_input` 等 workspace 参数，不做别名前后缀替换。
既有 factory_args/specialization 仍用于构造与特化，input_values 不改变实际选择的 PrimFunc。

内容采用可稳定 JSON 编解码的形式：

```json
{
  "lengths": {"kind": "tensor", "shape": [3], "values": [1024, 2048, 1024]},
  "starts": {"kind": "uniform_tensor", "shape": [4, 8192], "value": 0},
  "ends": {"kind": "uniform_tensor", "shape": [4, 8192], "value": 1024}
}
```

标量采用 JSON int/bool/有限 float。tensor values 为按行主序展开的一维具体值列表，长度须匹配 shape；
uniform_tensor 是用户对实际统一内容的明确声明，不是程序生成的上界假设。
shape/dtype 与已知事实冲突、非法键、非有限数、不能用于所需整数数量的值，均报输入错误。
不自动序列化 GPU tensor；第一轮 Python API/CLI 共用此小型值描述，CLI 增加 `--input-values JSON|@FILE`。
内容无需原样重复写进 HTML；JSON 保存值描述/摘要与参数身份，足以重放。

核心内部记录（初稿，实施时采用 frozen dataclass）：

```text
ValueDemand: fact_id, expr_id/field, region_id, purpose, consumer
QuantityResolution: demand, exact_value, lower, upper,
                    expression_ids, input_ids, rule_ids, source_kind,
                    selected_value, selection_policy, unresolved_reason
WorkloadValueAnalysis: schema_version, original_digest, inputs,
                       classifications, resolutions, overrides, assumptions
```

精确值与范围互相一致；selected_value 只有在精确或有明确数量上界策略时存在。
同一表达式可有不同用途与使用上下文，不缓存成全函数唯一值。解析只读原事实，不用 Python eval。

身份补充使用现有 FactSource.details：参数 buffer 记录 PrimFunc 参数位置与对应 buffer ID，
自由 scalar 参数记录参数位置；已有 `bound_axis_fact_id` 和 `definition_id` 继续用于轴与局部变量。
符号 shape、extent、axis_min 记录其表达式引用；自由 shape symbol 若非直接 scalar 参数，记录其所属
参数 buffer 的 shape 维度身份。外部构造参数只在唯一外部 symbol 对应成立时绑定，不能匹配局部 state。
旧包缺少必要身份时，明确需要重新提取，不根据显示名称回补内部身份；不需要这些字段的静态旧包可以继续分析。

## 4. 首轮求值与状态规则

- 支持已有整数/布尔常量、外部标量、定义引用、算术、min/max、比较/逻辑和 select；
  条件可知时只求有效分支。整数 cast 按目标类型语义处理，不把 reinterpret 当作任意恒等转换。
- 循环变量使用 axis fact 身份和显式 min/extent；单次循环也不默认起点为 0。
- 输入读取按参数身份与索引查询；索引不确定但内容统一或有可计算范围时，可提供值或范围。
  显式内容表示入口时刻的值：外部 input/output/inout 对象同样受后续写入影响，不能因它是参数就认为永不变化。
- 内部直接初始化/更新按读的位置追溯：初始化值不能跨后续写入使用；不同索引不自动等同；
  只有确定前驱与参与条件时才给精确值。循环和条件更新不明确时保留范围/未知，不能选最后一条文本赋值当真。
- `min(state, cap)` 等可在 state 内容未知时提供有依据的数量上界；循环次数使用 TIR 的非负执行语义。
  不把这个上界绑定回 state 的全局实际值。
- 原子操作的状态/返回值默认不恢复线程执行次序；若不影响数量则不求值，若影响数量则使用可证明范围。
  无有效范围也未能由输入确定时，准确报错，不能新增“atomic 默认计数”。
- 已知最大次数且带 break：保留原范围与退出目标，模型按最大次数，报告忽略提前退出。
  不再因普通 break 自动将原循环标为 persistent 工作分派。真正需要旧分派关系的现有 Attention 样例必须回归。
- 普通算术数据、纯地址值不列为默认必需输入；若地址影响必要别名/缓存关系则保留符号访问及既有明确理想访存策略，
  不索取整个 Q/K/V 以求具体地址。
- 先判断已知不可达分支，再收集其中的数量需求；禁用分支中的未知输入不能阻塞有效路径。

首轮不实现任意数据算法仿真、复杂指针别名证明、随机序列仿真或无限循环终止证明。
遇到这些情况不一概拒绝 kernel，只在它们确实阻塞所需数量/结构时返回具体错误。

## 5. 结构与分支策略

循环范围、退出行为、pipeline 标注、工作分配关系分开。结构类别不成为运行 cost 的前置分类学。
用途分类只帮助挑选必需查询，不改变原始执行结构。

对整个执行单元互斥的分支，复用官方成本与现有合法 scenario 分析，在相同上下文比较完整结果，
选择较重场景并记录；不逐资源取最大后拼虚构路径，不把互斥分支串行相加。
线程分歧保留各参与域和两侧工作，不视为整个 CTA 二选一。首轮不搜索任意跨迭代分支序列；
已有场景组合不能正确表示且阻塞数量时给出明确未支持错误，不静默选择。

现有 native scenario 结果将较小值写入 periodic_best_order；不能仅添加一条“选择较重”假设后仍返回它。
新增明确的 selected scenario/result 记录，保存 scene ID、active phase IDs、对应实际 Timing、选择依据和时间。
当最大工作量策略存在多个合法整kernel场景时，公开 `results.kernel_body_latency.seconds` 使用实际较大场景；
保留原 lower/upper 和原 periodic best/worst 字段，不改变无分支控制样例的数值。
报告渲染、摘要和CLI均读取相同 selected result；不得以每资源最大值拼成不存在的场景。
复用现有 launch-invariant scenario 组合限制（排除依赖轴、内存状态、effect或未解析条件的组合，最多4096个）；
不把运行时每轮条件强行提交成launch-invariant。需要超出此范围且没有其他已约定数量处理方式时返回未支持错误。

## 6. 错误与下游接线

新增 adapter-owned 值分析异常，稳定字段至少包含 code、boundary、demand fact/region ID、所需外部参数、
依赖表达式链和原因。代码：`SOURCE_INPUT_REQUIRED`、`SOURCE_INPUT_INVALID`、`SOURCE_VALUE_UNSUPPORTED`。
Python API 抛出该异常；source CLI 保留相同 code/details 到 report.json，返回非零，不包成模糊第三方错误。
补输入后仍失败不能返回完整 latency。已有非值分析失败处理保持原义。

接线位置：`profile_source_primfunc` 建原 SourceDAG → 统一输入/值解析 → model-facing source →
`schedule_source_dag`、`build_execution_region_plan`、`model_source_native_latency`。
Work axes/domain/shape、缓存访问请求和 region 次数来自同一投影；报告 payload 新增 value_analysis。
若原 scalar binding helper 被低层直接调用，只允许明确传入值，不保留正式入口自动名称猜测。

旧路径处置：

| 旧逻辑 | 处置 |
| --- | --- |
| `_declared_uniform_buffer_value`，num_input/s_min/e_max/split_length/前后缀 | 删除自动推断；相关旧测试改成验证不再猜测，而不是维持错误行为 |
| 自动生成 loop_range/n_tiles | 由所需 IR 表达式和正式输入求解；未能证明则报错 |
| `_resolved_integer_bindings` 将 buffer ID 转全局名称值 | 正式路径不再使用；已明确输入的兼容调用不得影响正式路径 |
| 分散 expression/条件求值 | 迁到统一求值核心；薄兼容包装可保留，但不得有另一份状态规则 |
| break→persistent | 保留退出事实，取消该隐含升级；真实分派消费者按已有关系处理或明确不支持 |

完整 S03 stride/layout 产品化、所有名称轴关联迁移、全仓所有 opaque 扩展属于后续范围；
本轮只补本链路必要事实，不以一轮包办整个独立审计清单。遗留名称只用于展示/外部参数定位时无需删除。

## 7. 阶段与验收

| 阶段 | 交付 | 必须通过的验证 |
| --- | --- | --- |
| A 设计冻结 | 本方案 + 独立审阅 | 输入与内部状态边界、派生视图与原事实分离、后端消费及错误语义明确 |
| B 统一数量核心 | 分类/需求、输入绑定、表达式/状态查询、证据 | 常量/参数、不同作用域同名、非零循环起点、不同buffer索引、更新不能被初值覆盖、max-iteration策略、unknown不填默认值 |
| C 正式接线 | profile API/CLI、Work/region/cache共用、报告、旧逻辑退出 | 缺输入报所需键；补dense/uniform输入得到数量与正式结果；提供值仍遇未支持语义正确报错；不索取无关矩阵数据；CLI/Python一致 |
| D 真实代表回归 | 固定输入表、正式结果、实施报告 | GEMM方/非方、Attention/GQA、ReLU、Reduce、TopK可返回结果；与已冻结对照核查，无理由数值变化不接受；TopK允许有语义依据的修正，不追求10%精度 |
| E 独立代码审计 | 实际消费/错误/证据/打包审计 | 修复阻断项，更新正式接口说明；未关闭项透明记录 |

测试不盲目重复：沿用上一轮精确源码基线与冻结 CUPTI，只新增本轮 before snapshot；
局部合同测试随实现跑，收尾一次相关回归与 wheel 构建隔离安装。需要真实 TileLang 用183现有环境，
101只作连接失败回退；网络经本地。CPU可读取已冻结bundle复核，但至少代表公开入口要取得TIR验证新提取。

固定输入表列：case ID、入口/参数、数据形状/dtype、必要具体输入、其来源或生成方式、
模型输入摘要、选择策略、预测结果与前版对照。TopK预期 starts=0/ends=1024，由已有测例真实输入明确提供，
内部候选数量不能由输入表直接填写。若输入充分仍失败，记录为未解决问题，不将报错当成功验收。

## 8. 范围限制

不重采全仓 CUPTI、不修改官方 H200 常数、kernel 源码或测试容差；不读取 CUDA/PTX/SASS/binary。
不自动 commit/push。保留此前未提交改动及实验历史，独立审计以本轮 snapshot 而非 HEAD 全diff识别改动。
本方案独立审阅通过才开始实施；结构或值处理若需要明显扩大范围，先更新方案说明。
