# 测试数据的来源与保留规则

仓库中的 `artifacts/` 保存体积较小、可以人工检查的实验结果。CUDA 源码、编译日志、SASS、数据库和
性能分析器原始文件不应作为发布内容长期保留。

## 当前仍在使用的数据

| 路径 | 产生方式 | 用途 |
|---|---|---|
| `artifacts/gemm-component-contract-v1.json` | GEMM 定标脚本 | GEMM 组件合同测试 |
| `artifacts/attention-dag-contract-v1.json` | Attention 依赖图脚本 | Attention 依赖图合同测试 |
| `artifacts/vnext-real-kernel-regression-v1.json` | H200 上重新编译 GEMM/Attention | 真实 kernel 结构回归证据 |
| `artifacts/h200-gemm-goal-20260825/` | TMA、WGMMA 和 GEMM 的 CUPTI 测量 | GEMM 定标与数值验证 |
| `artifacts/attention-primitive-calibration/` | QK、PV、softmax 和双 warpgroup 测量 | Attention 定标与数值验证 |
| `artifacts/h200-work-calibration-20260901/` | 锁频 H200 上的访存、逐元素、归约和矩阵乘测量 | 当前 H200 定标包的数据来源 |
| `artifacts/tileops-h200-prefill/comparison.json` | TileOps prefill 的模型与 CUPTI 对照 | Attention 验证 |

实际用于运行时分析的定标包在 `calibration_packs/`。包内的清单记录 GPU、频率、数据摘要和生成版本，加载
时会校验摘要；`artifacts/` 只是可复查的测量来源。

## 仍保留但不再定义当前行为的数据

`artifacts/dag-lowering-stage0-*` 到 `stage6-*` 是旧开发阶段的测试输出。当前代码和文档不再引用它们，
它们也不会随 wheel 安装。本轮只整理文档，暂不顺带删除实验数据；后续应单独核对是否有外部审计需要，
再整批删除或移入历史发布包。

## 保留规则

1. 每份长期保留的数据必须能找到产生它的脚本和当前使用者。
2. 数值测量必须记录 GPU、频率、输入大小、计时方法和软件版本。
3. 用于自动测试的行为合同只能有一个当前版本；更新时同步修改测试。
4. 目标 kernel 的完整运行时间只能用于验证，不能反向填写它自己的阶段耗时。
5. 文件中不能保存私有密钥、访问令牌、无法移植的绝对路径或大体积编译产物。
6. 没有当前使用者的数据，确认无审计保留要求后从工作树删除；Git 历史仍可追溯。
