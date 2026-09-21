# R1：actor 全片段执行修正与验证

日期：2026-09-21。依据：[修正方案](../plans/middle-ir-audit-remediation-plan-20260921-cn.md)与 [R1 设计审阅](../plans/middle-ir-audit-remediation-design-review-20260921-cn.md)。实施和回归已完成，最终独立裁决见[代码复审](middle-ir-actor-remediation-code-review-20260921-cn.md)。不宣称 R2a/R2b 已实施。

## 修正内容

新增内部 `model/graph/actor_execution.py`，让同步解释与 CTA 工作量统计使用同一份只读执行步骤：原 actor 片段与影响其私有标量的通用操作按源结构顺序交错。同步生成器逐段执行，不能提前执行后面的写；通用状态步骤不创建 Phase、同步动作或第二份 Work。

多片段 actor 保持整个已证明线程域，不再单独细分某个片段；单片段的既有嵌套分区逻辑不变。不对不同顺序 pipeline 复用的线程做全局互斥限制。

相对审阅冻结输入，仅修改 `partition.py`、`synchronization.py`、`cta_census.py`，新增共享视图与一份测试。值解析器、Work schema、TMA/copy 接受规则、TileSight 成本和实验扫描工具均未修改。

## 针对性验证

183 环境，隐藏 GPU，只运行解析和模型分析。JUnit 保存于仓库旁 `gemm-lowering-inspection-20260921/`：

- `actor-remediation-r1-tests.xml`：82 项通过，14.04 秒。
- `actor-remediation-r1-final-tests.xml`：补充断言与两项测试后，最终 8 项通过，4.10 秒。

按 classname/name 对账，两次交集 6 项，合计 **84 个不同测试 ID 通过**，不是 90 项，也不是全仓测试。第一组包含 actor、sibling/nested 分区、原同步、contextual loop 与 CTA partition 回归；第二组只重跑新测试文件。

已确认：

- 原 AV-1：`prepare_source_values → 同步 → Work/census` 得到 2 轮；三片段常量变体分别得到 2、3 轮。
- state_writes 与循环开始时的 state_sequence 对应；通用写在两个 actor 中各应用一次，generic Phase Work 只计一次。
- AV-2：不会生成参与线程相交的独立 actor。
- 未兑现的外层时间循环、有关通用写上的条件或时间循环明确未完成，不被跳过。
- 原语义树和 operation/region 身份未被测试或执行视图改写。

递增反例 `state = state + 1`：原始 `build_source_dag → 有限同步` 得到正确的 2、3 轮。但既有 `prepare_source_values` 仍报 `SOURCE_VALUE_UNSUPPORTED`；直接 Work/census 报 `unresolved_work_quantity:domain:....shape[0]`。最终测试保留这两个失败状态，不伪造具体 shape、不修改 resolver，也不宣称递增变体端到端通过。

## 四代表例

从相同固定 TileOps case 配置重新取得 LowerTileOp 前的 IR，没有读取旧模型结果代替执行。保存完整 case、manifest、原始/中间 IR、bundle、native 结果。

| 测例 | 状态 | 预测时间（µs） | 分析总耗时（秒） |
|---|---|---:|---:|
| `gemm-ws-f16-8192` | complete | 2356.0859203220186 | 13.7421 |
| `gqa-ws-f16-s8192-h16-kv4-d128` | complete | 856.0179174004867 | 169.2837 |
| `gelu-regcopy-bf16-67108864` | complete | 71.2313904761905 | 7.3693 |
| `sum-simple-f16-8192x8192` | complete | 36.0492 | 6.0607 |

与修正前 r3 比较，latency、II、phase/dependency counts、工作量完整性状态均相同。耗时是工具分析时间，不是 GPU kernel 时间；各阶段耗时在逐例 result.json 中。GQA 上次总耗时 170.6364 秒，本次 169.2837 秒，不据单次运行宣称性能优化。

原始证据目录：仓库旁 `gemm-lowering-inspection-20260921/actor-remediation-r1-representatives/`；183 对应目录在 `/home/ang.gao/gemm-lowering-inspect-20260921-JCqml0/` 下。

对保存的 JSON 做只读递归字段对照，没有第二次运行模型：四例 bundle 差异仅为 stable_id 和 facts_digest；GELU、Sum native 全字段相同；GEMM、GQA native 各有两处 finite_result_digest 和一处 periodic_schedule_digest 变化，其余保存字段相同。比较摘要为仓库旁 `actor-remediation-r1-comparison.jsonl`，脚本为 `compare_actor_r1.py`。不声称原始摘要不变，也未改写原始文件消除差异。

## 代码身份和范围

基线 `7cfa9f45d634f98d724848d5fe62c2e66c954077`，工作区仍未提交。

| 文件（产品文件前缀为 src/tilesight_for_tilelang/） | SHA256 |
|---|---|
| `model/graph/actor_execution.py` | `3c84c1da9a48c47dbbed7679e9f8eab47a113e57cd0b53ac43f8e3a38ce230e3` |
| `model/graph/partition.py` | `3c7bb380873fbe4b2d994310c437a35f54f016eb23eee25e9003db0f50d6d5c4` |
| `model/graph/synchronization.py` | `521f6a88cec198653b206e8bc5b5c540cd4c1f5bfe10b958acbc4062c347ca61` |
| `model/work/cta_census.py` | `37f6a131f5423792102d0b7a13cf472c4ef0cfd9e4418f52faacea4966c428d3` |
| `tests/test_actor_execution_steps.py` | `72e03b5422139db9fe2d6d80576cd6b6032d2944370b8417c2eb3c10d4b791ae` |

以上五文件与 183 实际文件逐项相同。四例运行期间产品文件未变，之后仅补测试断言。远端仍有此前披露的 preview 兼容覆盖，不声称 wheel 与整个 checkout 一致。

未做全仓扫描、GPU 执行、NCU/CUPTI 采集、NVCC 编译、commit 或 push；正式仓库未改。

## Open questions 与后续

1. 递增有限状态可以由同步解释器执行，但静态 Work shape 准备尚不能接收该关系。保留明确未完成，后续有真实测例需要时统一处理，不在 R1 修改值解释器。
2. fresh capture 的 stable_id 与派生摘要变化尚未定位原因，已保存字段比较。本轮模型结果和保存的非摘要结构相同；不扩展为身份系统重构，也不称跨运行摘要稳定。
3. R2a 设计已通过专项审阅，下一组处理传输请求的错误接受与周期/native 入口旁路。R2b 来源验证仍未通过，不能提前接线。
