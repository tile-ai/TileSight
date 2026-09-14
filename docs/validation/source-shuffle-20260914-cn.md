# Shuffle实施验证

基线`474b45b`，设计及[独立代码审阅](source-shuffle-code-review-20260914-cn.md)均通过；101真实TIR、两个冻结输入和四个公开示例验证完成。本记录不把只读probe计为正式支持证据。本组与依赖闭合修复一起独立发布，不包含 runtime 修改。

## 改动

- 新增`model/semantics/catalog/shuffle_calls.py`：统一index/down/xor的四参数签名、opcode、lane选择关系、collective成员载荷及成本近似说明；保留xor的原surface ID和opcode。
- `catalog/surfaces.py`：统一resolver接收参数字面量，TIR解析按真实`Call.op.name`验证32位值、full uint32 mask与固定合法width；不接受未知mask/width或错签名。
- `extract.py::_expression`：在shuffle结果表达式source保留调用ID、四参数ID、线程axis、mode、mask/width及源码有效参与假设。`_visit_evaluate`保留完整shuffle表达式节点，避免只统计语句参数。此次未改候选依赖构建部分；同文件其他依赖改动属于独立C组工作。
- `model/lowering/work.py::_expression_histogram`：Work保留所有本Operation拥有的collective成员及复用代表ID，记录shuffle成本假设。`_with_execution_count`使用成员的线程axis计入无显式thread变量的scalar_state输入，沿用既有循环归属，width不参与乘数。独立审阅指出atomic参数路径也须保留成员；`_atomic`已沿同一histogram的`reuse_evidence`传入Work attrs，未增加特殊router。
- `model/backends/tilesight/operation_costs.py`：保持官方generic CUDA吞吐，每次调用一个issue-equivalent；把非专用标定、非通信latency说明同时保存到ScalarWorkSpec与最终binding.provenance。

## 本地验证

Windows Python 3.14，无TileLang和官方绑定运行环境。最新命令`python -m pytest tests/test_source_shuffle_calls.py tests/test_source_math_calls.py tests/test_compute_expression_graph.py -q`为43 passed、20 skipped（包含补充的atomic成员传播合同测试及动态source、不同mask真实TIR测试）；跳过项需101验证，不当作通过。

本地已验证统一签名表、xor标识兼容、完整字面量位置、source/width/value变化不错误复用、同参数复用仍保留两个成员事实，以及scalar_state常量down按32线程计数和独立循环×5只归属一次。真实TIR测试覆盖条件生产→广播→使用、down定义引用不重复执行、Evaluate、opaque签名、JSON往返、动态source以及官方float32/int32/uint32绑定。不同mask负例把full mask和mask=3调用放在同一sum，要求后者保持独立opaque Operation，整个DAG及该Operation Work不能因纯表达式复用变成已支持。外层sum可以保留其自身拥有的已知工作。

首次扩展回归曾在C组文件写入中运行：7项因暂缺`dependency_proofs.py`导入失败，27 passed、35 skipped。该同步瞬态不是shuffle回归结论；统一同步完整改动后须重跑。101第一次测试也发现夹具使用`T.alloc_buffer(scope="local.var")`与当前TileLang0.1.12 API不符，已改为`T.alloc_var`直接标量读写，保持scalar_state验证含义。

101第二轮统一定向测试为112 passed、1 failed；唯一失败是不同mask负例最初错误要求外层histogram必须unsupported，而框架按独立opaque Operation保存未知调用。已按实际所有权合同修正测试，不修改生产行为。其余真实TIR的计数、JSON、官方绑定及生产→消费路径均通过。该轮快照尚未包含atomic参数成员传播小修，等待追加验证。

101追加验证69项中68 passed；atomic参数成员传播合同测试通过。唯一失败仍为负例的验证方式：`project_source_work`按合同直接拒绝非complete DAG，不能从中索取单个opaque Operation的Work。已改为断言`ValueError("source Work requires a complete SourceDAG")`，生产无需修改；随后该用例在r4中通过。

## 正式结果

两个冻结case `bb0d1e2cad86a438`、`1fed117ec1aad93c` 均保持原构造参数和TIR SHA256 `d418d96328a47ed955de8a2c53e2440001ca5dd82a18d1b63f44ec9805719552`。参数为 batch=8192、head=32、dim_k=dim_v=128、bfloat16、threads=32、v_tile=16、raw_group_size=2；源码未改动，未执行GPU。

两者均由正式 source API 输出complete、32 phases / 24 dependencies / 2 carries，完整kernel-body预测均为 **4902.381104761904 µs**。六步流程中的8条关键生产/消费路径逐项通过；三个shuffle各计32次，两段64轮累加的carry保留。结果是官方通用CUDA吞吐近似的模型值，本轮未进行CUPTI比较。

四个公开示例在最终集成代码下的`results`、`semantic_summary`、`execution_region_plan`序列化JSON与数学修复前冻结基线逐字段相等。回归与证据位置统一见[依赖组集成验证](source-dependency-closure-implementation-20260914-cn.md#集成验证与证据)。
