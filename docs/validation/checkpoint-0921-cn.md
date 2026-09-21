# 0921 基线：中间层主入口与可选 device 信息

日期：2026-09-21。此状态按用户要求冻结，供后续方案讨论、对照和回退；不是全仓验收通过声明。

Git 标记：`checkpoint/0921-middle-ir`。标记落在包含本文的快照提交；父提交为 `fe5630959b1709dcad626c25d211b08c81f2b731`。只在本地保存，本轮未授权推送。

包含此前未提交、已分别审阅的 manifest 集中化、出现位置索引、整数表达式求值、依赖证明、可选 device 执行环境及 copy 中间层回退修改。保留原设计、审阅与实际验证记录，不将不同批次证据合称一次全绿。

- 原高层入口参考：adapter `7cfa9f45d634f98d724848d5fe62c2e66c954077` 加已记录的 TileSight preview 兼容变更；272 项中 240 complete，88.24%。
- 本基线最近一次完整中间层扫描：272 项中 194 complete、34 unsupported、41 failed、3 timeout。后续已有定向新增成功，但未重新全仓统计。
- 最近一轮：37 个原失败目标仍未得到 latency；23 个 copy 目标完成正式尝试，14 个中间多 launch 复用已核对捕获证据。
- GEMM/GQA/GELU/Sum 四代表均 complete，最近一轮 latency 与前一轮精确一致。
- 全套原始结果：1618 passed、3 failed、284 skipped、209 subtests passed；经独立审阅修正两模块的测试适配后，18 passed、72 subtests passed。原失败证据保留，没有宣称全套一次全绿。
- adapter/runtime 0.4.0 双 wheel 隔离安装通过；本轮没有真实 NCU/CUPTI 或新版联合观测重放。

完整范围及证据见 [合并验证记录](middle-device-fallback-integration-validation-20260921-cn.md)。该文档引用的远端/本地原始大产物仍保留在原处，不包含在此 Git 快照中。

后续方向是在新分支以 get_tir 高层分析作为基础，逐层增强证据；必须先设计、独立审阅。不得移动本标记来覆盖新结果，也不应把整个仓库回退至旧版从而丢失 runtime/report/合同修复。
