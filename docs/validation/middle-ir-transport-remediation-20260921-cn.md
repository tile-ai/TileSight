# 中间 IR：传输请求接受规则修正（R2a）

日期：2026-09-21。范围：实验分支 `experiment/middle-ir-semantics`，基线 `7cfa9f45d634f98d724848d5fe62c2e66c954077` 之后的未提交增量。正式仓库未修改。

依据：[修正方案 v0.4](../plans/middle-ir-audit-remediation-plan-20260921-cn.md)、[独立设计审阅](../plans/middle-ir-transport-remediation-design-review-20260921-cn.md)。本报告记录实施及验证；[独立代码审阅](middle-ir-transport-remediation-code-review-20260921-cn.md) 单独给出结论。

最终结论：**R2a CODE PASS**。独立审阅已核对代码、145 项合同结果、四反例和四代表例保存证据。该结论不涵盖 R2b 的实际编译事实接线。

## 1. 修正内容与边界

`model/graph/transfer_requests.py` 集中解释两类未证明请求：

| 请求 | 缺少的证据 | 当前行为 |
|---|---|---|
| TMA `emit_arrive=1` | 同次实际 lowering 对目标 barrier 的 arrival | 保留请求、访问及 Work，拒绝完整同步/流水/latency |
| copy `no_implicit_async_commit_wait=1` | 实际 ordinary/async 完成语义 | 不生成 `cp_async_issue`，不擅自作为普通 copy |

有限同步在真正遍历到操作时检查；周期入口、完整 kernel latency 入口、公开有限成本入口在选路/接受传入结果之前检查全部可能执行的请求。调用者提供旧的 complete periodic projection 也不能绕过。局部 Work 仍可检查，不等于已获得完整 latency。

`leader_scope_threads` 保存在已有 PrimitiveArgument 中；缺省保持缺省。当前固定 TileLang 的公共接口只接受正的 32 倍数整数，本轮按这一合同验证；未实现符号 leader scope 求值，也不由 expected-arrivals 反推实际到达数。

静态 managed 请求集合只用于提示进入同步检查，不再授权 mixed 协议、wait 范围或 commit。混合检查依实际遇到的提交方式；旧非 managed async copy 仍仅支持 wait(0)，空 commit 保留合法序号。删除了按请求生成的到达事件及对应假设说明。

## 2. inactive 与输入一致性

- 常量/绑定条件明确不执行、零轮循环可豁免；未知不能豁免。
- 使用现有 SourceSemanticIndex 和值解析；不增加另一套循环解释器。
- prepared 树的真值和循环范围属于已保存输入。存在相关请求时，新输入参数必须与保存上下文一致；新增/冲突参数或非空旧式 scalar-buffer 覆盖要求从原 source 重新 prepare。不沿用旧 False/零 extent。
- 外部参数不得绑定内部线程、CTA 或循环轴的名称（包括查询器使用的小写形式）；单个轴坐标不代表整个 launch。
- 已证明不执行的请求从异步选路需求中排除。真实 TIR 的“死 TMA 分支 + 普通 copy”已验证可由正式 native 入口得到 complete，不仅是过滤函数返回空集合。

独立代码初审指出了轴名和 inactive 选路两处遗漏，已修正并增加针对性测试。没有改全局参数解析规则或成本模型。

## 3. 四个原审计反例

复用原 `audit_async_contracts.py`，写入新目录，不覆盖旧证据。四例 source assessment 都保持 complete，读取/写入的访问记录仍在。

| 反例 | 后续官方 IR 对照 | R2a 同步结果 |
|---|---|---|
| TMA leader 32 | bulk1D 有 expect_tx/load，没有目标 barrier arrive | incomplete：`tma_bundled_arrival_unproved:operation:0000` |
| TMA leader 64 | 同上，线程选举参数不同 | 同上；明确保存 leader=64 |
| managed float16 | 普通 shared store，无 cp.async | incomplete：`managed_copy_actual_completion_unproved:operation:0000` |
| managed float32 | 有 cp.async | 同上：对照看见不等于产品已建立同次来源绑定 |

四例 lowering 均完成。没有执行 GPU 或 NVCC；输出侧 `tma_store_arrive` 不是读取侧 mbarrier 到达。此步骤消除错误 complete，不宣称已经恢复 actual transport 支持。

## 4. 合同测试

183 一次合并运行以下 11 个文件，**145 passed，0 failed/error/skipped，19.527 秒**：

```text
test_transfer_request_acceptance.py
test_middle_ir_semantics.py
test_managed_copy_groups.py
test_source_async_copy.py
test_source_synchronization.py
test_actor_execution_steps.py
test_sibling_thread_partitions.py
test_nested_thread_partitions.py
test_contextual_loop_execution.py
test_contextual_cta_partition.py
test_periodic_slot_streams.py
```

覆盖请求全在 annotation 中、传入旧 complete projection、直接有限成本入口、inactive/未知条件、输入冲突、零轮、内部轴名、显式 TMA arrive、普通 copy、非 managed async、空 commit、R1 actor/状态及周期槽关系。

原 managed 请求直接作为实际 async 的正例改为明确拒绝并验证 Work 不丢失。CopyGroups 的分组、空提交、等待及发布单元测试保留；显式 TMA 的 AND-join 正例和破坏边的负例保留在 `test_source_synchronization.py`。不是删除测试消除失败。

初版测试 83 passed/3 failed：两项测试中的常假表达式被 TileLang 提前折叠，未留下要验证的请求；改为显式参数与 prepare。另一项有限入口只给出泛化的同步失败信息，补统一入口检查后报告具体原因。最终 145 项包含这些修正后的测试，不与早期重复次数累加。

## 5. 四代表例回归

使用原固定 case 配置，只运行一轮 fresh pre-LowerTileOp 捕获和正式 TileSight 分析，**4/4 complete**。所有例子的 semantic assessment complete、partial compute/access 都为 0。

| 测例 | 预测 kernel body（µs） | 相对 R1 | 原始 resolved phase / dependency 数 |
|---|---:|---|---|
| GEMM WS FP16 8192³ | 2356.085920 | 完全相同 | 23 / 6 |
| GQA WS FP16 S8192 H16 KV4 D128 | 856.017917 | 完全相同 | 163 / 521 |
| GELU register-copy BF16 67,108,864 元素 | 71.231390 | 完全相同 | 3 / 2 |
| Sum FP16 8192×8192 | 36.049200 | 完全相同 | 5 / 4 |

GEMM II `5.636864947111432e-7 s`，GQA II `1.6465392847023115e-6 s`，均与 R1 一致。GELU/Sum 无周期 II，不补造循环流水。

逐阶段工具耗时（秒；这是分析耗时，不是 GPU 执行时间）：

| 测例 | 取 TIR | lowering 至观察点 | 建树 | 值与 Work | TileSight | 分析合计 |
|---|---:|---:|---:|---:|---:|---:|
| GEMM | 2.907 | 1.310 | 0.792 | 0.458 | 8.548 | 14.017 |
| GQA | 3.213 | 7.361 | 9.855 | 13.807 | 137.784 | 172.022 |
| GELU | 2.670 | 1.345 | 0.884 | 0.571 | 2.056 | 7.528 |
| Sum | 2.837 | 1.353 | 0.493 | 0.120 | 1.507 | 6.311 |

只读对比 R1 与 R2a 的完整保存 JSON：四例 bundle 分别有 245、2111、446、33 项差异，全部是 stable_id 或 facts_digest；其他字段一致。GEMM/GQA native 各只有 3 项摘要差异（两个 finite_result_digest 和一个 periodic_schedule_digest），其余字段一致；GELU/Sum native 完全一致。由此没有发现保存的 Work、依赖、Timing 或结果数值变化，但**不声称跨运行摘要稳定**。摘要变化沿用 R1 的 open question。

## 6. 环境与证据

183 根目录 `/home/ang.gao/gemm-lowering-inspect-20260921-JCqml0`：

- Python：`/home/ang.gao/tilesight-source-venv-final-gvyoKK/bin/python`。
- TileLang 0.1.12，源码提交 `2d63708c8ad57196051c4636a1167c5453c73a48`。
- TileSight preview：`/home/ang.gao/tilesight-preview-20260920-r29R3c/upstream`，`7dd2179f0e8f89039cd1296b184750cde759fa5d`。
- TileOps 固定快照 `ec7637d9bc886aceb861a4c99782ac9b42c614cf`。
- 环境 `CUDA_VISIBLE_DEVICES='' V2P_NUM_SMS=132 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:.`；目标 sm_90a。
- 测试 XML：`transport-remediation-r2a-final-tests.xml`。
- 反例目录：`transport-remediation-r2a-counterexamples/`。
- 四例目录：`transport-remediation-r2a-representatives/`。

本地归档位于仓库旁 `gemm-lowering-inspection-20260921/` 的同名文件/目录。比较脚本 `compare_transport_r2a.py` 只读取 R1 和本轮已保存 JSON，不再运行模型；完整比较记录为 `transport-remediation-r2a-comparison.jsonl`。

以下十文件与 183 实际测试文件 SHA256 逐项一致（路径以 `src/tilesight_for_tilelang/` 为前缀，tests 除外）：

| 文件 | SHA256 |
|---|---|
| model/graph/transfer_requests.py | `cca2bae41ffd08aebada2815b7c0286bbef3522966d4657cbe4b48bd1b33edc2` |
| model/graph/synchronization.py | `4595f17dfc4abce142e06520f730bef814c72ddedd6080cd9c879686be34e430` |
| model/semantics/catalog/tma.py | `95752d37c8817c2fbda5b2bfabf703615e10c05d06a6da71d0652ba34be41573` |
| model/semantics/catalog/async_copy.py | `57d94ec668ebbe8fca8b4b3ad2dde191bf8d38403d59c76bfadae56c8a68589b` |
| model/backends/tilesight/periodic.py | `3ec5f181320f0407aa11e5d5ee8fbc95da77ae33ad586f9ada9fe73882852e93` |
| model/backends/tilesight/native.py | `3461adc0c880949ea93bd1fb67c4803f6d29f38eb9e4f7c5bbc979b8ff90f123` |
| model/backends/tilesight/source_pipeline_costs.py | `7a73242610394ff081d57614cdcf66b99bfdb0e71ff6b58a33781df193c739cc` |
| tests/test_transfer_request_acceptance.py | `bc2a6c7666a87a6f77a23824f5464f3ae46dbc282bb3e030d38dfe6719ec4023` |
| tests/test_middle_ir_semantics.py | `c695994ed882a56eb7ae975c7a8d5bba5d5bde993b53ea490d2ea3f4c5107e03` |
| tests/test_managed_copy_groups.py | `29fb7059eb65d21a473311c1c6f702b7bdb3c869b264fbc64ab0089e1e09285c` |

## 7. 未完成范围

自动 WS GEMM 的 `emit_arrive` 路径暂不被作为完整同步接受；它不是四例中使用独立 arrive 的手写 WS GEMM。R2b 需要先通过编译事实的来源关联验证，再恢复实际 arrive/ordinary/async 的接线。当前来源探针仍未通过，不新增人工可信字段、不复制 TileLang lowering 选择规则。

R1 的递增状态 Work shape 和跨 fresh capture 摘要变化仍按既有 open questions 保留。未做全仓模型扫描、NCU/CUPTI、wheel 验证、commit 或 push，不能把本轮合同测试等同全仓验收。
