# 公共 IR 路径接线：独立代码审阅（第一批）

日期：2026-09-22。审阅者：独立 session `identity_test_fixture`。

## 1. 范围与当前结论

本次审阅公共路径接线，不重新审阅该审阅者此前实施、已由另一 session 审阅通过的 high IR 组件；GEMM 聚合和 S4a 也不属于本记录的代码范围。

范围为 `contracts/analysis.py`、`analysis_path.py`、`results/source.py`、`codec/source_manifest.py`，`model/api.py`、`preparation.py`、`routing.py`，`report/joint.py`、`summary.py`、`perfetto.py`，以及 `tests/analysis_paths/` 和相关旧测试 mock 位置调整。依据为 `ir-analysis-fallback-design-20260922-cn.md` v0.2 及其独立设计审阅。

结论：**第一批公共接线限定 CODE PASS**。两个输入身份问题及输入冻结的类型边界均已修复并复核，当前范围没有剩余代码阻断。真实 TileLang 最终回归仍由主会话运行并补录；本结论不签整个 fallback 项目完成，也不将本地缺依赖的测试计为通过。

## 2. 已确认的接线边界

1. 未提供 `analysis_path` 的请求继续使用 request v1 和 middle 路径；显式路径才使用 v2。解码旧请求不自动升级。v4 manifest 明确拒绝 v2，而不是写入不能可靠关联的新身份。
2. auto 的候选容器不是最终 prepared 或 manifest。文件入口只解析和调用 builder 一次；在中间 lowering 前保存独立源快照，high 候选延迟准备并使用同一快照。选择的是完整 source/profile，未组合两层 phase 或局部 DAG。
3. 回退依赖已登记 typed code 及阶段，不使用异常文本匹配。未分类 native unsupported、输入错误、未知编译器异常不自动变成高层成功；异常 cause 与尝试记录保留。
4. 成功选择以实际 native complete、有限正的 kernel-body latency 为条件，不要求一定有 periodic II。selection 的 latency 与公开模型结果校验一致。审计耗时不进入稳定模型身份。
5. high 不借用中间层 capture/device 映射取得 runtime 资格。尚未选择的候选不能导出 manifest。高层源快照校验与公共 quantity context 校验均保留。
6. joint 未采用观测或不具资格时，报告明确显示原模型 baseline，而不输出冒充联合分析的 latency。HTML、Perfetto 和 JSON 使用相同的选择记录；Perfetto 的失败说明是展示锚点，不是虚构执行时间。
7. 共享输入准备由既有逻辑抽出。旧测试仅迁移 mock 的实际消费者位置；原 scalar identity 和 JSON 拒绝断言仍运行。

## 3. 审阅发现与修复复核

### R1：延迟候选引用调用者的可变输入

修复前 `_prepare_auto_source_primfunc` 的闭包保存原始嵌套输入和编译配置。独立 CPU 反例在 prepare 后将 scalar input 从 3 改为 9：不可变 request 仍记为 3，但 high 候选收到 9。中间候选自身也可能改动共享字典。

当前修复将输入保存为 canonical JSON，编译配置取自冻结 request，每个候选获得独立 JSON 副本。新增测试同时覆盖调用者修改和 middle 修改。独立定向复跑通过。

首版 auto 在建立快照前拒绝非空 live `runtime_arguments`，要求显式输入表；这是可接受且明确的边界，不通过读取 GPU 或隐式克隆 tensor 来模拟冻结。显式 middle/high 仍保留既有 runtime arguments 行为。

输入冻结的补充类型边界也已修复：auto 在规范化前保留 `input_values is None or Mapping` 检查。新增 `[]`、`0`、空字符串和键值对列表四个反例均在 snapshot 前以 `SOURCE_INPUT_INVALID` 拒绝；不会经 `or {}` / `dict(...)` 把错误输入改成合法字典。独立复跑通过。

### R2：高层 prepared 的实际消费输入未被注册证明覆盖

修复前独立使用真实 TileLang CPU 环境构造 scalar high prepared，分别改动 `parameters['alpha']` 和 `buffer_shapes`，`validate_prepared_source` 均接受；请求仍保留原输入。中间层原来的 workload digest 能阻止此问题，高层无 device selection，不能依赖那条校验。

当前 `_request_proof` 已包含 `parameters`、`buffer_shapes`、`model_parameters`，并保留原请求、输入表、绑定来源、quantity 与来源证据检查。未改变 request v1 的 wire。新增三个真实高层参数化 mutation 测试检查实际消费字段被修改后拒绝；本地因无 TileLang 跳过，最终真实环境结果需另行补录。

## 4. 独立验证

在本工作树运行：

```powershell
$env:PYTHONPATH='src;runtime/src'
python -m pytest -q tests/analysis_paths tests/test_manifest_contracts.py tests/test_scalar_parameter_identity.py tests/test_source_entry_json_boundary.py --tb=short
```

R1/R2 首次修复后为 113 passed、10 dependency skipped、1.83 s；补齐输入类型边界后的最终独立复跑为 **117 passed，10 dependency skipped，2.06 s**。包括嵌套输入隔离、live arguments 提前拒绝、四个非法输入类型、请求版本与 manifest 边界、完整路径选择与报告一致性测试。跳过项不能记为真实高层验证通过。

主会话已在新的 `m9evp3` 隔离目录启动最终真实合同矩阵（含三个 R2 变更拒绝测试）与 high 四示例报告验证；出结果前，本记录不预先声明该批通过。此后无需因仅补录测试证据重审已冻结代码；若产品继续变化则另行复核。

主会话另提供修复前远端批次 `public-path-contracts.xml`：175 passed、1 skipped、14 subtests、44.33 s；该批次位于 `/home/ang.gao/ir-path-integration-20260922-JtcDAP`，尚未包含随后 GEMM 合入及本次 R1/R2 修订，只作为先前集成证据，不替代最终修复回归。

## 5. 明确保留的后续工作

此批不包括 v5 manifest 与执行/分析双身份接入、runtime 正式编排、native typed 拒绝原因生产者、CLI/examples 的完整发布接线，以及中央 54 项全量验收。当前支持的 typed prepare 回退不能据此宣称所有 middle unsupported 都会退回 high；正式 API timeout 回退也不在本批。

本审阅未修改产品、未运行 GPU/NVCC 或全仓扫描，未自行提交或 push。高层组件、GEMM 和其它同步/访问修复仍引用各自独立审阅记录，不能以本记录覆盖其范围。
