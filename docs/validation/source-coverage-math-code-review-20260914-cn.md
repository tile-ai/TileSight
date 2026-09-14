# 基础数学调用独立代码审阅

结论：**CODE PASS**。本轮22个数学调用测例的语义、Work、官方吞吐绑定与完整时间恢复达到设计要求，未发现阻断交付的代码问题。shuffle 与两个依赖问题仍需单独处理。

审阅基线 `039d86a`，分支 `fix/source-coverage-math-20260914`。审阅对象为新增 `model/semantics/catalog/math_calls.py`、`tests/test_source_math_calls.py`，以及 `surfaces.py`、`extract.py`、`work.py`、`operation_costs.py` 的本轮差异。依据 [数学调用设计审阅](../design/source-coverage-math-review-20260914-cn.md)。本次仅新增审阅文档，未修改生产代码或重跑22项完整分析。

## 代码结论

- 八条规则是签名、CallSurface、唯一 opcode、类别和近似说明的共同来源。只有精确 operator/callee 被识别；FP32 限制及 NaN min/max 的 FP16/BF16 扩展符合设计。
- 表达式、Evaluate、`_record_call` 三处都调用 `resolve_tir_call_surface`，不会在错签名时留下 exact Call 与 unknown expression 相矛盾的状态。未知 extern 仍产生 opaque Call；既有 observability 查询看到未明调用效果时禁用私有 Work 消除，未添加名称豁免。
- 新 opcode 的类别查询优先于旧 SFU 子串分类。copysign 为 arithmetic/CUDA，round 为 conversion/CUDA，NaN min/max 为 compare/CUDA，两个 log identity 为 SFU；八个 opcode 均保持其独立身份，不把 log1p 改成 log(1+x)。
- 工作量沿用操作内纯表达式代表、逻辑元素数和外层 multiplicity，没有新增第二套重复次数或整项 Pow 计数。数值 resolver 对这些新 opcode 保持不支持求值的既有协议，不以名称猜测 log/max 或默认常量。
- `ScalarWorkSpec.attrs` 与输出 `ThroughputBindingEvidence.provenance` 都显式携带规则成本说明。官方 engine/dtype 容量、SFU fallback 与 BF16 alias 路径仍复用固定 TileSight 数据；无 explicit capacity、附加系数或新定标。

## 独立复核的验收证据

证据目录：

`C:/Users/AG/新建文件夹/tilesight-scan-101-20260911/incomplete-diagnosis/math-results`

审阅者读取 `summary-complete.json`、22份 `.profile.json`、22份 `.compute.json`，并与上一级各测例冻结 JSON 对照。结果如下：

| 核对项 | 结果 |
| --- | --- |
| 冻结测例数及新完整 profile | 22/22 complete |
| 原 TIR SHA 与原 config | 22/22 一致 |
| 本轮调用解析状态 | 全部 exact |
| 新数学 binding 数量 | 30条，覆盖全部8个 opcode |
| 每条新 binding 的 count | 等于 signature 每元素调用数 × logical_elements |
| 每条新 binding 的近似披露 | 全部具备，详见下文 |

30条新 binding 均记录 `capacity_contract=official_generic_scalar_throughput`、`dedicated_operation_calibration=false`、`issue_equivalents_per_call=1`，并保留相应 surface ID 与数学语义说明。此结论来自导出的 binding provenance，未仅依据文档或临时内存对象推断。

相邻 `math-tests.xml` 的 JUnit 记录为 **115 tests，0 failures，0 errors，0 skipped**，包含19项新增数学测试与96项既有合同。新增测试覆盖八种真实 FP32 TIR→codec→Work→官方绑定、合法/错误签名、未知 callee、类别、count、engine 与官方 capacity 来源。相关既有合同覆盖线程 collective、执行次数、有效访存范围与 observable Work。审阅复用该真实环境结果，未重复执行整组。

审阅者另将 GEMM/GQA/Sum/GELU 的新序列化 profile 与既有 `gqa-bwd-diagnosis/core` JSON 对照，`results`、`semantic_summary`、`execution_region_plan` 三项逐字段相同；四份 `.diff.json` 中对应列表均为空。仓库外 `compare_math_regression.py` 对选定三个完整字段递归比较，没有在字段内部过滤差异。早期 `.comparison.json` 比较内存 tuple 与 JSON list，不作为业务回归差异证据。

早期附加 Work 导出调用了不存在的 `payload()`，该问题发生在完整 profile 已生成之后。当前22组 `.work.json` 和 `.compute.json` 已补齐，未将该导出异常混同为模型失败，也未改写冻结输入记录。

## 交付边界

通过表示22个测例可在原身份输入上取得有来源的完整时间。当前数学函数成本是设计批准的架构吞吐近似，不是逐函数专用校准或生成微指令耗时；已有通用 pointwise FLOPs 字段仍遵循原约定，不应解释为新函数的物理浮点指令数。此次不宣称性能误差门槛达标，不把22个测例误写成22类 kernel，也不计入尚未完成的 shuffle 或依赖修复。
