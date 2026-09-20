# 上下文循环解析：实施与验证记录

日期：2026-09-20。基线 `9065a32`；分支 `fix/contextual-loop-execution-20260920`。

设计见 [实施计划](../plans/contextual-loop-execution-20260920-cn.md)，审阅见 [设计审阅](../plans/contextual-loop-execution-review-20260920-cn.md)。

## 范围与当前状态

本轮先完成 A：按显式 CTA 坐标、外层循环坐标和 actor 私有状态，递归求实际循环次数及退出范围。不是另建表达式解释器，也不是以最外层循环识别 CTA。

B 的正式有限 DAG/成本接线及 C 的遗留测试迁移尚未完成。旧 Attention 的同步依赖环尚未解释清楚，不能将循环解析成功称为端到端成功。

## 设计阶段的真实输入核查

输入固定 TileOps `95ba6cae78856ec2f610535fde3d44df198d39e8`，TileLang `0.1.12`；分析不读取 CUDA、PTX 或二进制。不运行 GPU kernel。

以下来自仓外只读探针：在原 walker 外包装精确次数及定向 break，复用原 FiniteScalarState 和同步协议。它不是正式实现验收结果。

| CTA | 每个 actor 的内层次数序列 | K/V 次数 | Q 次数 | 退出 |
|---|---|---:|---:|---|
| 0 | 1、16、5、12 | 34 | 4 | 无 |
| 124 | 5、12 | 17 | 2 | 三个 actor 各退出所属外层循环一次 |

九个时间轴由动作实例负责次数后，现有单次 Work 投影 129/129 完整：矩阵乘单次 2,097,152 FLOPs，搬运单次 16,384/32,768 bytes。此结果只验证 Work 解释器可复用，不验证后续 latency。

精确展开后仍存在 `named:1` 的 128/256 到达及 `synchronization_event_cycle`。同步投影拒绝继续，因此数据依赖和成本层未通过。不得删边、补造到达事件或修改成功预期来绕过它。

## 正式实现验证

A 已实现并通过独立代码审阅，产品测试与基线的差异核对未发现新增失败。新增 `contracts/source/iteration.py::LoopVisit` 和 `model/values/iteration.py::ContextualLoopBounds`，扩展原同步 walker，不另建树遍历器。归一化保留原循环次数表达式，记录其数量上下文身份；固定循环不要求不存在的动态解析记录。

`executed_iterations` 表示实际进入 body 的次数，包含进入即 break 的当前轮；不代表该轮全部操作完成。具体工作量按实际动作实例计。直接 `break_loop_if` 本轮明确拒绝，已解析分支内的无条件 break 按所属 loop 退出。仅上下文可求出的动态起点仍由原前端拒绝，未扩大该支持边界。

### 定向测试

本地新增 14 项，联合现有同步、状态、数量上下文及 workload 测试共 **73 passed / 3 skipped**（本地缺 TileLang）。覆盖三层递归、同名不同身份的轴、二维 CTA、空间轴不作时间展开、零次、嵌套退出、进入即退出、状态重入、无事件循环预算、原式及数量证据删改、固定循环兼容、动态起点拒绝和 JSON 往返。

### 183 真实 TIR

原生 `build_source_synchronization_plan` 验证已通过，不使用设计阶段 wrapper。CTA 0/124 的循环次数、每个 actor 的状态、动作坐标集合及退出 control 均与上表一致；129 项单次 Work 完整。

| CTA | 原生动作数 | 同步事件数 | 内层次数 | 同步状态 |
|---|---:|---:|---:|---|
| 0 | 2129 | 4480 | 34 | incomplete，原依赖环保留 |
| 124 | 1074 | 2260 | 17 | incomplete，原依赖环保留 |

证据目录为本地仓库同级 `contextual-loop-validation-20260920/contextual-a-real-cta0-124/`，其中 `environment.json` 记录输入、源码路径及版本，`summary.json` 汇总验证范围，`cta-*-audit.json` 与 `cta-*-sync.json` 保存实际访问和同步证据。
本次真实运行覆盖两种代表性 CTA，未逐一展开全部 132 个 CTA；4352 总次数是设计手算目标，不将其冒称全 CTA 运行结果。

### 四个正式示例

183 使用 `examples/python_api.py`，关闭 TileLang cache，屏蔽 GPU；Python/高层 TIR → 官方 TileSight 成本及流水分析 → 报告完整执行，四例均 `complete`，数值与 `9065a32` 基线完全相同：

| 示例 | 预测 µs（基线及本轮相同） |
|---|---:|
| WS GEMM 8192³ | 2671.755831318539 |
| WS GQA sequence 8192 | 502.6986365502127 |
| Sum 8192×8192 | 36.62140952380952 |
| GELU 67108864 元素 | 71.23139047619047 |

远端报告目录：`/home/ang.gao/tilesight-preview-20260920-r29R3c/contextual-a-examples/`。这些是模型回归，不是 CUPTI 或 NCU 复测。

本地与 183 的六个变更产品文件及新增测试文件 SHA256 已逐项一致，清单保存在同级证据目录 `validated-source-hashes.txt`。真实 CTA 探针之后仅补了固定旧 payload 的两个空可选 key 省略规则及测试；有 LoopVisit 的真实探针数据不受影响，全套测试使用最终文件。

此前全套基线为 1523 passed、13 failed、7 skipped；13 条失败属于已记录的旧 persistent 输入问题。后续回归必须区分既有失败和新增失败，不声称当前全套测试已通过。

### 完整依赖环境回归与收集范围偏差

183 最终文件运行一次 pytest，耗时 388.79 秒，原始终端结果为 **1537 passed / 54 failed / 7 skipped / 312 subtests passed**。
本次命令未显式指定 `tests/`，额外收集了 `tools/fixtures` 中 41 个供 GPU 采集工具调用的测例。它们全部失败，原因为屏蔽 GPU、未装其所需的 TileOps `tests.ops`/`tests.kernels`/`workloads` 环境，或旧 Op 导入接口与本轮固定版本不同；没有修改这些工具或改变预期来做通过。

按 `classname + name` 与上一轮 `contracts-candidate-final.xml` 逐项比较产品测试集合：

- 基线 1538 个 testcase 节点全部保留，本轮 1552 个，新增 14 个均通过。
- 失败仍为同样 10 个函数、13 个 failure 元素；新增产品失败 0，消失失败 0。
- 七个 skip 保留，包括 classname 为空的模块级 Perfetto 依赖 skip，不因筛选遗漏它。
- 1537 个终端 passed 相比基线多 14；不把 JUnit 节点数与含 subtests 的终端统计混用。

原始 XML、日志及差异明细分别保存在同级证据目录的 `contextual-a-full.xml`、`contextual-a-full.log`、`product-suite-comparison.json`。这里的结论是产品回归无新增失败，**不是全仓绿色**。下次同范围回归明确运行 `pytest tests/`；本次已有全部产品测试证据，不为纠正收集参数重复运行一遍。

未重新运行 wheel、全仓 CUPTI 或全部 132 CTA；这些不在本次 A 的通过声明中。接下来先独立核清旧输入的 named-barrier 源协议与解释规则，再决定 B 的接线，不放宽循环数量或同步完整性检查。
