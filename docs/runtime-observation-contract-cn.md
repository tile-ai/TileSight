# Runtime 合同入口

当前 NCU 产品采用独立 [runtime v2 合同和指南](../runtime/README.md)；与下述 CUPTI v1
并列，不能按 v1 complete 的 CUPTI统计字段解释 NCU observation。

当前已落地的 `RuntimeRequest`、`RuntimeResult`、Protocol与not_run占位见[Runtime预留接口](runtime.md)。执行器尚未实现；原CUPTI工具不自动成为该接口的实现。

原v0.5设计稿已[归档 (frozen history)](https://aisw.aigcic.com/aisw/infra/kt-tilelang/kt-tilesight/-/blob/5fe53208f260e3da1734a34519745f552832474b/docs/archive/pre-refactor-20260911/runtime-observation-contract-cn.md)。它是历史讨论，不是当前v1代码的字段定义；后续接入应基于实际合同单独评审。
