# Source coverage Stage A 独立设计审阅

结论：**DESIGN PASS**。允许按下面已确认的细化实施 Stage A；B、C 仍分别在实施前审阅各自细化设计。本结论是设计审阅，不代表实现或回归已经通过。

审阅基线：`5fe53208f260e3da1734a34519745f552832474b`，分支 `fix/source-coverage-20260914`。主计划为 [source-coverage-repair-20260914-cn.md](source-coverage-repair-20260914-cn.md)。审阅未修改实现，也未修改既有 dirty 文件或冻结诊断。

## 事实核对

- `model/lowering/work.py::_reduction` 仅在操作 shape 为空时解析 `tvm_thread_allreduce` 参与轴。因此 GEMV 外层 `mi` 形成的 `(1,)` 会绕过解析，得到零 combine。该分支现有按变量名称、所有线程轴或首轴回退也不能保留。
- `_with_execution_count` 将原 `operation.domain_id` 的轴认作 intrinsic。只把 reduction shape 换成 `(256,)` 仍会漏乘外层 `mi`：必须同步改变 allreduce 的执行次数归属。现有 `tl.work.intrinsic_execution_axis_ids` 可排除参与线程轴，并让独立线程组重复。
- `model/semantics/extract.py::_call_payload` 已保留原始 predicate 参数；`visit_attr_stmt_` 只记录属性 value，未保留 `reduce_scope` 的 `CommReducer` node。因此现有 Work 的默认 sum 没有完整源事实支持，需要在语义边界补齐。
- `model/queries/values.py::SemanticValueIndex` 已能沿 definition/reference 找到绑定轴。但 `bound_axis_ids` 返回表达式依赖的轴集合，不能单独证明实参就是该轴：例如 `tk % 2` 也依赖 `tk`。
- 官方成本构造按 Work 的 domain、axis、reducer 创建 `make_reduce`，再在 `_bind_operation` 中应用 `official_repetitions`。该路径可以复用，无需新增成本数据或按 kernel 路由。
- `_phase_timing` 在零资源过滤后有两处空 `max`：构造 Timing，以及后续完成时间一致性检查。冻结 GEMV 错误记录中的异常对应第一处。冻结 `dense.py` 的源 builder 在 `reduce_scope` 内执行单值 sum，并把 `tk` 传作参与线程轴，与主计划根因一致。

## 已确认的实施边界

1. allreduce 始终按 intrinsic 合同解释参数，先验证结果数量，再确定 predicate、结果参数与尾部参与轴；第一轮支持单结果、已知 true predicate。多结果、未知条件和不明确参数形式产生有原因的 incomplete。
2. 参与轴要求实参沿定义引用最终确认为作用域内线程轴身份，不把任意依赖该轴的表达式当作轴。排除名称回退和全轴/首轴猜测。实现可支持明确的多参与轴，或对未实现形式明确 incomplete。
3. 在语义提取的局部 `reduce_scope` 作用域中保存标准单值 sum/max/min 的结合表达式证明及源 annotation ID，传给 allreduce payload；未知 reducer 不默认 sum。作用域退出后恢复外层 reducer，避免相邻或嵌套属性污染。是否存在官方成本支持仍由原官方绑定决定。
4. allreduce 的参与域独立于原操作 domain；执行次数只排除其参与轴与已由后端展开的 lifted loop。外层 serial/vectorized 循环及独立线程组必须重复。Work 总 combine 为 `repetitions * (participants - 1)`，官方 ReduceOp 保留单次 domain，官方 service 只应用一次 repetitions。
5. 零 Timing 仅对应已完成的官方绑定，且其 service 是有限非负数。对合法零计算明确构造 `Timing(latency=0, resources=())` 并完成相应一致性校验；unsupported、缺失或非法 service 不进入这个分支。保留 phase、依赖、同步及独立访存路径。

这些细化是对主计划已有要求的具体落实，足以解除 Stage A 的设计疑点，无需另行扩大为寄存器级归约模拟、生成 CUDA 分析或性能重新定标。

## 完成后审阅所需的最小证据

复用主计划验收集即可：四个冻结 GEMV 原 builder/config 的正式入口重放；1/32/256 参与者；外层多轮循环与独立线程组；轴重命名、定义引用及一个依赖轴但非轴身份的反例；非 sum/未知 reducer、未知条件与多结果拒绝；零计算、零计算加访存、正常计算和 unsupported 不变零。核对 Work 与官方 binding 的计数，并验证代表 kernel 的结构/时间变化。独立代码审阅通过后进入 Stage B，不增加全仓 CUPTI 重跑。
