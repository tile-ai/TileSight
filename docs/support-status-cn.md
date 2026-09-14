# 当前支持边界

正式重构基于冻结提交 `2357b769` 的真实代码与输入证据，保留其模型行为。这不是新一轮全仓GPU精度验收，也没有合入独立 GELU/CTA 实验分支的算法改动。

## 模型

- 主要入口分析Python/TIR，使用固定版本TileSight官方H200能力。一次处理一个明确选中的kernel，不自动拼接算子发起的多个kernel。
- 语义、phase/依赖、Work、访问与数量证据都需达到相应路径的条件。缺失证据、未支持结构或成本投影会在结果中体现；不保证每个能构建TIR的kernel都能给出完整latency。
- 输入数据影响工作量时，需要明确输入值证据。未知数据相关条件不能伪装成静态常量。
- 现有缓存/流量、有限与周期调度能力受原实现边界限制；不承诺预测所有bank conflict、访存冲突或实现质量损失。
- 时间是模型估计，不是实际执行测量；误差需要同身份、同计时范围和可核对环境的独立实验判断。

### 2026-09-14源层覆盖更新

- Shuffle目前支持已明确识别的index/down/xor、32位值、完整mask及合法常量width，采用官方CUDA通用吞吐近似；不是shuffle专用通信延迟定标。未知签名仍保留不支持状态。
- 同一线程私有存储的固定分支、直接地址读取归属及有证据的整数地址不相交已接入统一依赖查询。BMM FP8和TopK原有未定依赖已消除。
- **待解决：BMM FP8的非均匀CTA尾部。** 固定输入中`132*w + bx < 16384`使不同CTA有效工作轮数不同；当前异步流水投影要求的统一次数条件不成立。源DAG完整，但完整时间仍为`projection_unsupported`，不能把依赖修复描述为BMM端到端延迟已支持。后续应处理执行次数/尾部组合，不按kernel名字绕过检查。

具体结果、输入身份和审阅记录见[shuffle验证](validation/source-shuffle-20260914-cn.md)及[依赖修复验证](validation/source-dependency-closure-implementation-20260914-cn.md)。本轮没有进行新的CUPTI精度比较。

## 报告与 runtime

已有source/兼容compiled结果可转成统一视图和HTML/CSV。新runtime结果格式也可展示显式提供的CUPTI证据，但当前runtime只有Protocol和 `NotImplementedRuntime`，不会编译、采集或运行GPU。

仓库里的CUPTI/NCU扫描脚本是已有实验工具，并不等于runtime产品已实现。历史扫描计数和complete数量都带有各自的版本、输入和分母，不能作为当前全仓支持率或误差承诺。

## 环境与验证范围

包声明Python >=3.10；本次本地合同测试在Python3.14运行，不等于每个版本、平台和TileLang组合均做过kernel执行测试。参考source环境固定TileLang0.1.12及TileSight `48e4158459bee5df830ae4ab7dda541edaa3dc4d`，运行分析前需准备兼容依赖。

本次迁移用不可变小型输出、真实172-phase GQA图以及针对性Work/成本差异检查保持行为；后续报告/工具阶段不重复无关的大图或GPU扫描。历史快照与当前producer摘要不符的测试仍如实保留，不重录fixture。

具体迁移证据见[阶段记录](refactor-20260911/progress.md)，过往覆盖和测量见[历史索引 (frozen history)](https://aisw.aigcic.com/aisw/infra/kt-tilelang/kt-tilesight/-/blob/5fe53208f260e3da1734a34519745f552832474b/docs/archive/README.md)。两者都不能代替你当前输入的结果状态。
