# Runtime 与当前主路径整合验证

## 范围

主分支 `a99c68f`（Perfetto、shuffle、依赖及地址读取）与 runtime 分支 `8d082f5` 合并。两个原始分支历史保留。Git 自动合并没有文本冲突；人工重点检查 `memory_costs.py` 的补充地址读取与 `observed_inputs.py` 的访存权重交互。

本次没有新增模型公式或扩大回灌支持范围。新增 7 项交叉测试，更新 README、架构和导航，纠正“runtime 仍全部未实现”的陈旧描述。旧 CUPTI v1 占位与新 NCU v2 独立组件分开。

## 交叉测试

`tests/test_runtime_source_access_integration.py` 使用既有间接地址语义 fixture；操作的直接 operand 仍只有数据访问，地址读取通过共享归属查询进入同一 Phase 的独立访存记录。

- 8 个 CTA，每次地址读 4 字节、数据读 12 字节；总观测 512 字节，分配为地址 128、数据 384，Phase 的每 CTA 增量为 48 字节。
- 直接 L2 流量与同口径 LSU 命中计数两条入口都采用相同计数和唯一归属规则。
- 缺失或重复访问归属、未证明的外层执行次数，明确不应用。
- 条件禁用的地址读取不因回灌重新变为非零成本。
- 地址路径未知时不使用 LSU 子集命中反馈；可见 `unclassified_global_read_counter_contributor`，不假称已覆盖。
- 没有观测输入时返回空覆盖，纯模型访存事实不修改。

以上是组件集成测试，使用可控 footprint，不冒充 GPU 对间接访问的测量。

## 测试及安装

同一组定向测试覆盖 runtime、交叉计量、source pipeline、驻留、同步、shuffle/依赖、Perfetto：

| 环境 | 结果 | 缺失说明 |
|---|---|---|
| Windows 本地 | 121 passed，27 skipped，18 subtests passed | TileLang、指定 TileSight、Perfetto 导入依赖缺失 |
| 183 双 wheel 安装环境 | 147 passed，1 skipped，18 subtests passed | 仅 `perfetto.trace_processor` 未安装 |

此表不是全仓 full suite，也不重复计数两套结果。双 wheel 不包含源码 checkout，测试从 site-packages 导入实现。另建 Windows runtime-only venv，确认根包不可导入，仍成功从真实 observation 生成 HTML/CSV。

测试 wheel：

- 根包 SHA256：`79b4c1a50907bd7c27c4ebe03899949f60ec86914b6c1a8026b823ac851b3d5d`
- runtime SHA256：`ef6cb10e9897071080683c6455c6670d89274fa84986caccef233a4a38a5119d`

轮子构建后只继续修改文档；其模型/runtime 实现与本次提交一致。

## 正式模型及联合入口

四个仓库示例在 183 从 Python 入口解析并调用官方 TileSight，prepare 与模型使用的源身份一致，预测秒数与 runtime 合并前完全相等：

| 示例 | 参数概要 | 模型 latency |
|---|---|---:|
| 显式 WS GEMM | M=N=K=8192 | 2671.755831319 µs |
| GQA | Q=KV=8192，B=1，H=16，KV H=4，D=64，非 causal | 502.698636550 µs |
| Sum | M=N=8192，block_m=2，threads=128，FP16 | 36.621409524 µs |
| GELU | 67108864 元素，threads=128，16 元素/线程，BF16 | 71.231390476 µs |

本步重放既有真实 GELU NCU observation，不新采 GPU。新安装包执行 `run_joint`，纯模型 71.231390476 µs、联合 71.246403348 µs、NCU 83.456 µs；联合数值与合并前完全相等，相对差异 -14.62998%。环境比较为 unknown，未宣称精度通过。

四个采用集合为 `ddr/read/all`、`ddr/write/all`、`l2/write/all`、`l2/read/lsu_global`；每组分配守恒，原始数据保留，memory projection 摘要与 native 实际消费摘要相同。零命中 GELU 不证明非零命中性能修正效果；该情况由组件测试验证。

## 证据

本地：`runtime-integration-20260914/`（与仓库并列）。包含 local-tests.xml、remote-tests.xml、source-matrix.json、gelu-joint.json、integration.log、verify_integrated.py、wheels 和独立 runtime 报告。

183：`/home/ang.gao/runtime-integration-20260914-5P1J6kUk`。保留新 venv、相同文件以及 joint-report/、runtime-report/；官方源码 `/home/ang.gao/tilesight-official-clean-48e4158-sw7etf/TileSight_author`。原 GELU 证据在 `/home/ang.gao/ncu-runtime-amendment-20260914-AkmruzsX/gelu-capture-r2`，未改写。

## 后续与边界

下一步新采 GEMM/GQA/Sum，再逐项报告采用范围。persistent、非平凡 cluster、不同外层执行次数、未分类访存等不因本次合并自动获得回灌支持。spill 归属、Phase 实测起止/重叠仍不支持。Perfetto 当前继续消费纯模型报告，未把 NCU 汇总计数变成实测流水。

独立 session `runtime_main_integration_review` 最终 PASS：只读代码审阅及独立 CPU 定向测试 21 passed；另核对四例数据、GELU 四组各 32768 次的流量守恒、实际消费摘要、两份 wheel 摘要和远端测试 XML。该 session 未重复 GPU 采集。

非阻断项：`diagnostics._baseline_group_bytes` 对 `source_no_reuse*` 记录（含 supplemental 地址读取）不计算 baseline-flow ratio。这些访问可以进入采用量分配，但对应报告比值仍可能是 insufficient_evidence；当前保留该范围，不为本次合并扩展诊断公式。
