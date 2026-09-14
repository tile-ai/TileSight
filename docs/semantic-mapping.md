# 语义映射如何维护

语义映射解决的是“一个 TIR 调用表达了什么操作和副作用”，不是按 kernel 名称选择模型。入口枚举可以记录原 kernel 的身份，但身份不能作为语义或成本模型的分类规则。

## 唯一的数据与执行位置

路径相对于 `src/tilesight_for_tilelang/`。

| 内容 | 权威位置 | 用途 |
|---|---|---|
| CallSurface 字段与合法性 | `contracts/semantics/surface.py` | callee身份、effect、语义/work字段的格式 |
| effect排序及集合规范化 | `contracts/semantics/effects.py` | 不含callee字符串映射的纯规则 |
| callee → surface/effect/语义字段 | `model/semantics/catalog/surfaces.py` | 唯一生产映射表 |
| 已接受的调用上下文 JSON | `model/semantics/catalog/contexts.py` | 匹配所需的冻结证据，不是另一套effect映射 |
| control节点类别 | `model/semantics/catalog/control.py` | 原有control-kind字段策略；不重新定义effects |
| descriptor、guard、occurrence与注册快照类型 | `contracts/semantics/` | 纯数据及格式校验 |
| descriptor派生和匹配 | `model/semantics/resolution.py` | 从surface生成默认descriptor并解析调用 |
| handler注册和查找 | `model/semantics/registry.py` | 根据调用身份找到处理函数 |
| TIR遍历与具体解码 | `model/semantics/extract.py` | 唯一语义事实生产者 |

`catalog/tilelang/` 仍是维护与来源审计目录，不是第二个生产effect注册表。它可以描述源码位置、selector、fallback和覆盖关系；实际语义含义来自上述surface表。模型不通过维护分类替代语义事实。

基础数学和warp shuffle规则分别维护于 `model/semantics/catalog/math_calls.py` 与 `shuffle_calls.py`，由规则对象生成surface并注册到同一张 `surfaces.py` 表。规则同时提供精确签名、语义opcode及官方通用吞吐近似说明，Work和成本绑定引用同一对象，不再复制调用名分类。Shuffle额外保留mask、width、来源lane表达式、输入值及线程域；它是线程组取值关系，不是新的CTA存储barrier。

访问归属和依赖证明分别由 `model/graph/access_relations.py`、`dependency_proofs.py` 维护。地址表达式中直接执行的读取归属于实际操作，但不追加为copy的第三个tile operand；引用已有变量定义不会重计此前读取。线程私有分支与整数地址不相交证明由统一关系查询提供给建图、依赖和验证消费者，不在最后的diagnostic处过滤。

## 扩展一种调用

1. 先确认现有surface是否已表达该调用。新的callee与effects映射只能在 `catalog/surfaces.py` 的权威表定义，不能在报告、扫描工具或成本模型里另建一份。
2. 用 `CallSurface` 的字段记录操作身份、effects和必要语义属性；descriptor由现有派生规则生成，不人工复制第二份默认descriptor表。
3. 需要新的TIR解码时，在 `extract.py` 实现通用的结构处理，并通过 `register_semantic_tileop_handler(call_identity)` 注册。operand角色由该解码规则解释；已接受上下文里的 `argument_fact_roles` 是证据，不是完整的operand布局规范。
4. 需要新增已接受上下文时，在 `catalog/contexts.py` 维护规范JSON。上下文payload格式与matcher/projector的版本是不同概念；不能用“新增一个上下文”隐式改变matcher的判定逻辑。
5. 添加语义事实、调用身份与失败边界测试，再检查下游Work/phase消费者。注册成功不代表已经能给出完整latency；不支持的结构仍应保留可审计的缺失原因。

本次重构没有增加surface或放宽匹配政策。匹配器和projector的旧版本标识保留；任何真正改变语义解释或模型行为的修改应作为独立功能变更审阅，不混在目录迁移中。

## 旧引用与证据

旧 `semantic_callees`、`call_match_catalog`、`call_semantics`、`semantic_handler_registry`、`semantic_extractor` 等模块保留同一实现的模块别名，不维护副本。

内置handler快照中的 `implementation_symbol` 保留历史公开符号 `tilesight_for_tilelang.semantic_extractor.*`，该符号仍能解析到实际函数。函数的真实 `__module__` 与源码位置是新的 `model.semantics.extract`，没有伪造；外部注册handler的符号不会被改写。维护scanner使用实际源码取得来源证据。

入口与TIR兼容代码在 `model/frontend/{entry,ir,compat,normalization,tileops}.py`。其中TileOps provider仍保留原V1/V2身份与选择约定；`KernelEntryCandidate`含现场builder/PrimFunc，属于模型前端对象。可序列化的provider描述、入口证据与normalize证据在 `contracts/source/`。
