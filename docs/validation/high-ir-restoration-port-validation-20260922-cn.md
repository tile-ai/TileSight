# 高级 IR 最小恢复：移植验证与交接

日期：2026-09-22。分支 `feat/high-ir-coverage-20260922`，冻结基础 `cc51c9f`。
范围是已获独立 DESIGN PASS 的准备组件，不是公共 auto 路由或全仓覆盖完成。

## 1. 实现和测试范围

- 独立 JSON 证据快照只给高级语义遍历使用，绝不交给编译器；保留 script、完整模块 JSON、root 和目标声明身份。
- 高级 source 复用现有 `build_source_dag` 和纯语义 Simplify，不调用目标 lowering。
- 输入准备逐行抽取旧 API 的 scalar/shape/显式输入绑定代码；公共 API 接线由主会话负责。
- 高级来源进入 source proof；不借入中间层执行选择、device context 或 runtime feedback。
- transfer 沿用现有传输/完成协议，只将来源明确标为 `high_level_ir_assumption`；没有编译证据时不采用 compiler wait publication。
- 本轮没有改 Work、DAG/native、架构成本或测例参数，也没有新增补充配置。

产品文件：

```
contracts/source/high_ir.py                  新来源合同
model/frontend/source_snapshot.py           新独立证据快照
model/frontend/high_ir.py                   新高级来源准备/校验
model/input_preparation.py                  旧输入准备机械抽取
model/analysis.py                           可选 source_evidence
model/frontend/normalization.py             打印 FFI String 在边界转普通 str
model/frontend/device_execution.py          来源纳入校验；高级反馈隔离
contracts/source/transfer_modeling.py        高级来源标注/编译证据隔离
model/graph/transfer_requests.py             设置高级来源
```

另迁入历史已审阅 `9dd8b13` 的 `tools/tileops_cases/model_guard.py`，不修改原 ncu/run 的路由。

## 2. 实际验证

独立部署：`/home/ang.gao/tilesight-high-coverage-20260922-FonT3m/repo`。
Python：`/home/ang.gao/tilesight-source-venv-final-gvyoKK/bin/python`。
官方 TileSight：`/home/ang.gao/tilesight-preview-20260920-r29R3c/upstream`，revision
`7dd2179f0e8f89039cd1296b184750cde759fa5d`。

没有覆盖共享运行目录，没有调用 GPU、NCU、CUPTI、nvcc 或重新定标。

| 验证 | 结果 | 记录 |
|---|---|---|
| 本地合同/guard/transfer/wait | 67 passed、16 依赖 skip、14 subtests | 无 TileLang 的跳过不计实证 |
| 183 同组真实测试 | 82 passed、1 可选依赖 skip、14 subtests | `high-contracts-final.xml` |
| 追加精确 Work 对账后的高级专项 | 14/14 passed、无 skip | `high-extended-contracts-final.xml` |

183 首轮失败均已记录：一个 target 测试沿用了新版 TVM 已移除的 CLI 字符串；后续真实 Layout/同名轴对账发现了第 3 节的既有身份口径。
没有放宽产品 target 校验，也没有把跳过改为通过。

真实专项包括：修改调用者 module 不污染快照；修改证据 module 被 verify 拒绝；目标冲突/多 root/root 不一致拒绝；高级准备禁止 capture/lower/compile；输入绑定与旧公开路径一致；缺输入拒绝与显式输入消费；GEMM 自定义 Layout 的源码语义、工作量和域归属一致；同名轴保持不同 axis identity、Bind 定义关系一致。

四例使用原 `examples/configs`，`tests/high_ir_examples_probe.py` 仅为内部准备组件的验证探针，不是新增公开入口。
该探针同时计算原对象和独立快照，成本统一用当前官方后端；model guard 在导入 kernel 前安装，并另外禁止 `lower_to_host_device_ir`。

| 原 example | 独立快照预测 / μs | 原对象对照 / μs | 历史高级路径 / μs |
|---|---:|---:|---:|
| GEMM | 2671.962441143505 | 2671.962441143505 | 2671.962441143505 |
| GQA | 502.6986365502127 | 502.6986365502127 | 502.6986365502127 |
| Sum | 36.62140952380952 | 36.62140952380952 | 36.62140952380952 |
| GELU | 71.23139047619047 | 71.23139047619047 | 71.23139047619047 |

这不是精度校准，也不把高层成功覆盖到中间层失败台账。每例保存两份 native payload 和阶段耗时；`total_wall_s` 从 get_tir 起至两条同版本对照结束，不含 Python/依赖导入，不是单次公开 API 耗时。

| 原 example | 双路径总 wall / s | 快照 periodic / s | 原对象 periodic / s | 全部 Timing 对账 |
|---|---:|---:|---:|---|
| GEMM | 28.9642 | 9.7044 | 8.1177 | 27/27 完全相同 |
| GQA | 302.7183 | 131.2574 | 129.2760 | 1812/1812 完全相同 |
| Sum | 2.2652 | 1.3458 | 0.0214 | 5/5 完全相同 |
| GELU | 5.3781 | 1.2696 | 0.0374 | 3/3 完全相同 |

首条与第二条路径的耗时包含同进程官方组件加载/缓存差别，不用来比较解析器性能。
核对的是完整 `phase_timings` 数组（包括 occurrence、源 phase、latency、各 resource 和状态），不是只比较条数。
本地复核材料保存在独立工作区 `C:/Users/AG/新建文件夹/tilesight-high-coverage-20260922/docs/validation/high-ir-evidence-20260922/`，包含两份 native payload、每例 summary 和 JUnit；未复制到本仓。集成后的独立部署、原始产物位置和摘要见 `parallel-ir-coverage-progress-20260922-cn.md`。

## 3. 独立快照后的身份边界

现有 `model/semantics/extract.py::_structural_token` 使用
`tvm.ir.structural_hash(node)`，对子表达式的自由 Var 使用当前对象身份。
JSON 隔离后，部分 `stable_id` 及其派生 `facts_digest` 与原对象不同。这也意味着不能承诺跨进程依靠这些旧字段稳定命中缓存。

本次没有修改该全仓算法，不能拿历史 bundle 摘要冒充当前快照摘要，也没有放宽任何正式 decoder/来源校验。
验证分层进行：

1. 原对象/快照的 script 和 raw module 在 snapshot.verify 中严格核对。
2. 测试只将上述两个身份标签单列，其他源字段仍逐项比较，包括实际 occurrence id、axis/definition 引用、scope、操作、访问和依赖；不是删除所有 ID 后比较。
3. GEMM 完整 `SourceWorkProjection`（含域归属、multiplicity、逐操作 Work、phase 归属与 accounting）直接对象相等。
4. 四例分别运行官方 DAG/native，最终状态/latency 全部相等；全部逐 phase Timing 也完成独立对账。

公共选择的 analysis digest 必须绑定本次实际快照；高层首版仍 `not_eligible`，不能以该限制为由放宽 runtime 归属。

## 4. guard 移植边界和待主入口补验

保留原语测试和当前已有 batch 集成测试。旧
`test_both_workers_reject_swallowed_violation_without_complete`
使用已不存在的 `ncu._prepare` / `run._model_worker`，没有机械迁入，也不声称覆盖已完成。
其职责仍须由统一入口集成测试覆盖：即使 provider 捕获了误编译异常，sticky violation 也必须使任务失败，不能输出 complete 或采用模型产物。

## 5. 尚未完成

- 独立 CODE review（本实现者不自批）。
- 主会话统一 prepare/profile/auto、manifest/report/joint 接线和正式入口回归。
- 原全集一次扫描，以及由同一结果派生原 240 恢复账本和固定 54 覆盖账本。
- 其余高级覆盖缺口按独立有界计划处理；历史 S4/S5 的未闭合部分没有自动纳入本轮。
