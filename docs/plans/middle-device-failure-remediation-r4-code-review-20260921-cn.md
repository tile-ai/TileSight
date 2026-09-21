# R4 整数 div 区间子项：独立代码审阅

日期：2026-09-21。结论：**限定 CODE PASS，无阻断发现。** 仅针对 `model/values/resolver.py` 新增的整数 div 区间分支和 `tests/test_workload_integer_division.py`；manifest、尚在实施的 R1 及 R4 其他子项不在本次审阅范围。设计依据见 [分组设计审阅](middle-device-failure-remediation-design-review-20260921-cn.md)。

## 实现核查

- 新分支位于既有精确算术分支之后，不改变已有精确整数除法，包括负除数的既有行为；原 floordiv 分支未改。
- 新增支持域确为 int8/int16/int32/int64 与对应 uint 标量类型。被除数两端必须是 Python int、顺序正确且落在 dtype 范围内；除数是正的精确 int 且未超出该 dtype 最大值。浮点、向量、其他位宽、不确定/零/负除数及越界区间不会通过此新区间规则。
- 正除数下向零截断单调，按端点计算的区间正确。使用 `abs(n) // d` 和符号恢复，无浮点中转；INT_MIN 的绝对值在 Python 整数中计算，不引入定宽溢出。新区间分支不处理 INT_MIN/-1。
- 结果经原 `_merged` 合并 facts/inputs，没有重新解释调用或更改工作量消费者。新增规则可能把 `[-3,-1]/4` 收敛为精确零，这是区间内每个值的正确结果。

## 测试及独立证据

新增测试覆盖正负及跨零区间、64 位大数、无符号大数、float/vector/未知 dtype、端点/除数类型、非正或不确定除数、部分边界、已有 exact 与 floordiv 行为，并检查结果 facts/inputs 保留。

准备后集成反例实际调用数量准备和 ContextualLoopBounds：保存 `95 / maximum_workload`，具体坐标产生 `1、64` 与 `32、33`，均合计 65；缺少数量记录、替换 expression_id、旧 model_digest 均拒绝。该 fixture 显式绕过完整 bundle 校验且没有完整 kernel/timing 图，因此证据限定为数量准备与上下文计数接口，不表述为 CTA census、同步展开或 kernel 端到端测试。既有 `test_contextual_loop_execution.py` 已覆盖更多原根、数量记录及缺失上下文保护，当前实现未改这些消费者。

主 session 报告定向测试 **60 passed / 3 skipped，约 5 秒**；本审阅读取了测试源码，没有独立重跑该套件或读取其原始 XML，skip 不算成功。

审阅者另独立执行无编译器的纯 Python 数值诊断：对八种 dtype 的小范围区间逐整数求值，以 floor 除法加负余数修正作为独立 oracle，合计 **7,040 个区间检查通过**；另 **6 项边界检查通过**，包括 signed/unsigned 最大除数、INT64 最小端附近、超 dtype 除数和逆序区间。未导入或运行 TileLang lowering、GPU、NVCC、TileSight latency。

## 限定与后续

当前无须新增整数代数求解器或改写 ContextualLoopBounds，也不据此批准 R4 其余未查明类别。

### 真实准备阶段复核关闭

审阅者随后独立读取本地原始 `C:/Users/AG/AppData/Local/Temp/r4-targeted.xml`：**63 passed / 0 skipped / 0 errors / 0 failures，6.508 秒**。这是远端真实 CPU 环境结果，不能与本地 60 passed / 3 skipped 混称同一次执行。

独立读取 `C:/Users/AG/AppData/Local/Temp/r4-causal-preparation.log`：真实 `unmapped-gqa-ws-persistent-causal-8192` 输出 `status=prepared`，总计 **45.6316895 秒**，lowering 3.2473641 秒、semantic_graph 10.4777773 秒、values_work 26.4111310 秒。三条 extent resolution 分别保留 expr:0070、expr:0429、expr:1038 的原表达式与 evidence_ids，均为区间 `[1,95]`、选择值 95、`maximum_workload`；inputs 为空，未伪造用户输入。原 values_work 的 SOURCE_VALUE_UNSUPPORTED 已不再阻断准备，**真实准备阶段验收关闭**。

主 session 说明执行位于隔离目录 `/home/ang.gao/r4-division-20260921-ROnIlZ`，基于 manifest 末版及仅 resolver 补丁；审阅者读取原始日志/XML，没有重跑该任务。该结果不含 TileSight latency、GPU 或 codegen；没有将 prepared 称为 kernel complete，也没有声称真实 kernel 的 CTA census/同步计数已由此验证。65 次关系仍由前述消费接口反例证明，后续 kernel 分析的其他阻断须另报。

本次仅新增此审阅文档，未修改产品或测试，未提交。
