# 当前支持边界

正式重构基于冻结提交 `2357b769` 的真实代码与输入证据，保留其模型行为。这不是新一轮全仓GPU精度验收，也没有合入独立 GELU/CTA 实验分支的算法改动。

## 模型

- 主要入口分析Python/TIR，使用固定版本TileSight官方H200能力。一次处理一个明确选中的kernel，不自动拼接算子发起的多个kernel。
- 语义、phase/依赖、Work、访问与数量证据都需达到相应路径的条件。缺失证据、未支持结构或成本投影会在结果中体现；不保证每个能构建TIR的kernel都能给出完整latency。
- 输入数据影响工作量时，需要明确输入值证据。未知数据相关条件不能伪装成静态常量。
- 现有缓存/流量、有限与周期调度能力受原实现边界限制；不承诺预测所有bank conflict、访存冲突或实现质量损失。
- 时间是模型估计，不是实际执行测量；误差需要同身份、同计时范围和可核对环境的独立实验判断。

## 报告与 runtime

已有source/兼容compiled结果可转成统一视图和HTML/CSV。新runtime结果格式也可展示显式提供的CUPTI证据，但当前runtime只有Protocol和 `NotImplementedRuntime`，不会编译、采集或运行GPU。

仓库里的CUPTI/NCU扫描脚本是已有实验工具，并不等于runtime产品已实现。历史扫描计数和complete数量都带有各自的版本、输入和分母，不能作为当前全仓支持率或误差承诺。

## 环境与验证范围

包声明Python >=3.10；本次本地合同测试在Python3.14运行，不等于每个版本、平台和TileLang组合均做过kernel执行测试。参考source环境固定TileLang0.1.12及TileSight `48e4158459bee5df830ae4ab7dda541edaa3dc4d`，运行分析前需准备兼容依赖。

本次迁移用不可变小型输出、真实172-phase GQA图以及针对性Work/成本差异检查保持行为；后续报告/工具阶段不重复无关的大图或GPU扫描。历史快照与当前producer摘要不符的测试仍如实保留，不重录fixture。

具体迁移证据见[阶段记录](refactor-20260911/progress.md)，过往覆盖和测量见[历史索引 (frozen history)](https://aisw.aigcic.com/aisw/infra/kt-tilelang/kt-tilesight/-/blob/5fe53208f260e3da1734a34519745f552832474b/docs/archive/README.md)。两者都不能代替你当前输入的结果状态。
