# 第 4 步实施与验证：官方成本和正式文件入口

日期：2026-09-10。状态：Stage 4 独立 CODE PASS。
前置：[设计及补充](../gqa-pipeline-stage4-cost-entry-plan-cn.md)、
[独立代码审阅](gqa-stage4-cost-entry-code-review-20260910-cn.md)。
完整用法和源流水解读见[使用说明](../gqa-source-pipeline-guide-cn.md)。

## 实现

没有新建 GQA 专用 cost，也没有读取 kernel 编译产物。
`source_pipeline_costs` 复用现有 SourceWork、官方 operation/memory binder 和 OpGroup；
`source_pipeline_grid` 将官方有限 CTA 时间及逐资源总服务交给官方 native 空间组合。
formal `schedule_source_dag` / `model_source_native_latency` 按异步结构是否被覆盖选择此通用路径。

正式文件入口的包根目录和外部 shape 输入漏接已修正；入口仍只调用 `get_tir`。
每个阶段都有独立设计/代码审阅，没有按 GQA 名称、固定 phase 编号或特殊成本常数选择分支。

审阅发现并关闭了两项实质问题：

1. 同一源 phase 的 hash 不能证明实际 cache 逐轮不变。现输出静态 Work/domain/operation/memory/Timing
   身份及实例集合，明确首中尾统一名义 cache 成本是假设，而非动态缓存轨迹证明。
2. 数量归约可能把上界变成整数且清掉原 trip-count expression。现由 `SourceDAG.quantity_context`
   携带已有 WorkloadValueAnalysis，验证 model digest 和 exactness；新路径拒绝最大工作量冒充统一值。
   旧 bundle 和旧数值公式不变，历史 bound 快照缺 context 时须从原始 source 重绑定。

输出中的 CTA 摘要只用于 grid，不代替原 phase、cache、同步或 liveness 证据。
官方 provenance 中的数据类使用现有确定性 JSON 转换，不通过 `str()` 丢失结构。

## 真实正式入口验证

服务器：183，SSH 配置名 `tileops-dev`；Python 3.12.13、TileLang 0.1.12 开发环境。
固定源码/参数/摘要见[机器可读清单](../manifests/gqa-dense-ws-source-pipeline-20260910.json)。
TileOps 来自本机转发的固定源码归档；远端无 .git，核对 kernel 文件 SHA256，不虚报远端 checkout 身份。
TileSight 为固定官方 clean checkout，未修改。

`tools/verify_gqa_source_file_pipeline.py` 调用真实 `profile_source_file`，捕获实际 get_tir 的 TIR；
测试期间禁止 `tilelang.compile/lower`。这不是 GPU runtime gate，没有 CUDA event/CUPTI/ncu 测量。

| Sq=Sk / 配置 | 每逻辑轮 II µs | 有限 CTA µs | kernel-body µs | 状态 |
|---|---:|---:|---:|---|
| 8192 / noncausal | 0.940563 | 61.220502 | 339.491146 | complete |
| 16384 / noncausal | 0.940563 | 121.318809 | 1357.964583 | complete |
| 8192 / noncausal / softcap50 | 1.599237 | 103.539296 | 603.448555 | complete |
| 8192 / causal | — | — | — | SOURCE_VALUE_UNSUPPORTED：循环起点非精确 |

三例均为两轮周期；搜索 best/worst 相同但 `search_complete=False`。
禁止解释为全局最优或实测硬件可达。源容量选择 2 CTA/SM，忽略寄存器和 lowering 后的 shared reuse。
causal 失败具体为 `axis:0058` / `expr:0377`；不新增临时最大值替代，不宣称 causal 已支持。

## 测试与复算

- 基础合同、分支/访问/值/工作量/同步与 entry：127 passed、5 skipped、2 subtests passed。
- 官方后端、源有限图/周期/正式入口/数量上下文，以及两项旧官方成本合同：36 passed。
- 其中独立审阅专门复核的 cost/quantity 反例：17 passed。
- 五例旧冻结回归完整 periodic/native JSON 逐对象保持不变，不只是时间相等。
  case ID：`4fa795f3ed9ca01f`、`5d6f01d7c8f3ce50`、`68c498f3aa727601`、
  `89fb6fdbc806d77f`、`af789b3a82ecc22f`。
- `summarize_gqa_source_pipeline_gate.py` 验证归档源码与当前 src 字节一致、original/model数量身份、
  metadata 无工作且零成本、每实例唯一 Timing、资源用户无重复、逐资源摘要与有限结果一致。
- 冻结源码核对 167 个 Python 文件；9 个本轮新增/相关文件 Ruff 通过，`git diff --check` 无错误。
- 独立审阅从 JSON 读取 CTA 摘要并直接调用官方 `model_native`，三个结果均复现。

旧测试有部分测试模块使用另一份 TileSight checkout；合同测试与固定官方后端测试分别运行，
不放松后端对重复/错误 import 身份的检测。三项既有 Phase 0 问题不纳入本阶段修复，
以上不是“全 repo 测试均通过”的声明。

## 保存位置

- `artifacts/gqa-dense-ws-20260910/stage4-reviewed-final/`：每例 gate、原 TIR、original bundle、
  bound bundle、profile（失败例只有已得到的文件）。
- `stage4-src-reviewed-working.tar.gz`：远端正式验证使用的冻结源码，清单核对全部 src 文件。
- `stage4-regression-final/`：五例最终回归与源码摘要。
- [结果归档](../manifests/gqa-dense-ws-source-pipeline-20260910.tar.gz)：上述最终原始结果的便携归档。

便携归档 SHA256：`c65055a692bb035f0cedb5d4c8b73272a4ccb15a4b508bdbc00f7adfb45fe4ab`。

本轮没有运行全仓扫描或 CUPTI 对比，也未 commit/push。
最终目标审计另见[独立审计](gqa-pipeline-final-independent-review-20260910-cn.md)。
