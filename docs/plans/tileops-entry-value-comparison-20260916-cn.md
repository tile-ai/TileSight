# TileOps 测例入口输入比较修复

基线：`e4569be`；固定 TileOps：`ec7637d9bc886aceb861a4c99782ac9b42c614cf`。

## 问题与边界

原 272 项模型扫描中，32 项在 `source_entry.source_case` 报输入不一致。静态复现确认：`KernelEntry` 将嵌套 dict/list 冻结为 Mapping/tuple，工具直接与 YAML 读出的 dict/list 比较，内容相同仍被拒绝。

仅将工具中的比较改为已有 `contracts.canonical_json` 的内容比较。对象键顺序无关；数组次序、shape、字段、数值、标量类型仍须一致，非有限值仍拒绝。错误发生在 builder 调用之前。

不改公共冻结合同、源层解析、DAG、成本、kernel 源码或测例输入。原始采集副本与旧结果不覆盖；不顺手修复新出现的下游问题。

## 审阅与验证

独立 session `semantic_closure_design_review`：DESIGN PASS。

1. 真实 KernelEntry 冻结往返；shape/值/数组次序/字段缺失或新增/类型错误的反例。所有不一致必须在 builder 前拒绝。
2. 全部 272 项测例 mock builder，验证工具入口内容比较通过；这不算模型成功。
3. tools 相关合同回归。
4. 183 新隔离目录，以正式 batch `--model-only` 重跑原 32 项。隐藏 GPU、禁用 TileLang cache，不运行 NCU/CUPTI。保持原测例，逐项保留模型结果和失败原因；不能将通过入口当成完整 latency 成功。
5. 实施后独立代码复审，更新结果文档；不在本轮扩展到剩余 25 项。
