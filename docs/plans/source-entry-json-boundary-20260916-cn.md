# 源层模型参数的 JSON 边界修复

独立审阅：`semantic_closure_design_review` DESIGN PASS；实施后 CODE PASS。原测例与四代表回归结果另记于验证文档。

## 已知问题

接续输入比较修复，原 32 项重跑暴露 23 项相同来源的问题：16 项 profile 写出含 `_FrozenJsonMap`；7 项 WorkEvidence 的 JSON 数据检查拒绝冻结 Mapping。`KernelEntry` 的冻结是正确的；错误在于模型 API 以浅拷贝向下游传递参数。

## 方案与边界

在 `model/api.py` 的入口处，使用既有 `canonical_json` 加 JSON 解码，获得独立的普通 JSON 数据副本。统一用于 `model_parameters`、`specialization` 和 file 入口的参数记录。file 入口先保留 `KernelEntry` 冻结及校验、resolve/get_tir 流程，再转换模型参数；direct PrimFunc 入口也做同样转换，避免两个入口漂移。转换保留对象/数组层次、顺序、标量值和类型，不保留 list/tuple 的 Python 表示差别；规范化前后内容摘要保持一致。

不修改 `KernelEntry`、WorkEvidence 的冻结检查、DAG、成本或 kernel。不要在 JSON 写出时使用 `default=str`，不要逐算子补丁，也不要仅在 tools 中掩盖产品 payload 的问题。`input_values` 已有独立解析合同，不改变其校验规则；需要显式证实从该入口读取的数据不会重新引入冻结对象。

不改变全局 `to_jsonable` 或 canonical JSON 规则，不增加默认值。公共 file 入口仍由 KernelEntry 拒绝不合法参数；下游的普通 dict 合同保持原样。

## 验证

1. 先独立审阅设计，通过后实施。
2. 使用真实 KernelEntry 构造嵌套参数，验证 file 与 PrimFunc 入口转换、内容摘要、隔离性、JSON 写出、WorkEvidence 构造；真实错误不被隐藏。
3. 跑相关参数、work 合同和工具测试。
4. 在 183 新隔离副本以原始参数重跑这 23 项 `batch --model-only`；保留每项结果。若暴露工作量、语义、容量等后续阻塞，仅记录。
5. 对 GEMM、GQA、Sum、GELU 四个已有代表测例作正式模型回归，确认数值不退化；不进行 GPU/NCU/CUPTI 采集。
6. 独立审阅实现和结果；记录覆盖变化与剩余问题。本轮不 commit/push，等待用户指示。
