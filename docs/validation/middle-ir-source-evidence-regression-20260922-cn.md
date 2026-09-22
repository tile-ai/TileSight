# S0d 原生输入与源证据分离：正式回归

2026-09-22。对应 source-evidence-ownership 设计及独立代码审阅。

S0c 的 JSON 编译输入造成真实 GEMM LayoutInference 回归，原 S0c 批准已撤回。
S0d 不复制编译输入，源快照仅作证据；保留全部一致性检查，输入对象可能被上游改变。

183 CPU-only，`/home/ang.gao/middle-main-20260922-RX6Blh`：

- `s0d-contracts-r1.xml`：45/45，10.13秒，包含真实自定义Layout GEMM及输入被刻意
  改变后的成功/late-failure/证据篡改测试。
- `s0d-public-r1`：公开 `examples/run.py all --mode model` 全部完成，未改参数或示例。

| 示例 | 当前 kernel body（微秒） | 前检查点（微秒） |
|---|---:|---:|
| GEMM | 3302.427094456787 | 3302.427094456787 |
| GQA | 516.8973663419234 | 516.8973663419235 |
| Sum | 36.62140952380952 | 36.62140952380952 |
| GELU | 71.23139047619047 | 71.23139047619047 |

GQA最后一位差异为浮点舍入，未发生可见预测回退；GEMM已有高估问题由另一诊断记录
跟进，本批不改其成本/分组。

`s0d-regression-r1`：NSA selected complete，54.176943微秒，40.524213秒；补充carry
stages1 complete，460.049508微秒，36.121469秒。原carry仍因真实容量失败（44.183632秒）。
两个sliding恢复正式device lowering，不再受JSON Layout误差阻断；后续停于census参数
角色缺口，分别14.537286/22.553979秒，仍未计入成功。

无GPU执行，无NCU/CUPTI重测。这只恢复本批集成回归，不代表54项验收完成。
