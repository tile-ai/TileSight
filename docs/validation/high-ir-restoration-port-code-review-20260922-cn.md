# 高级 IR 最小恢复移植：独立代码审阅

审阅日期：2026-09-22。审阅对象：`tilesight-high-coverage-20260922` 工作树，基础提交 `cc51c9f4ee47b0099ffff1bcf3b5ae201e7424ed` 上的未提交最小移植。实施者与审阅者分离；本审阅者未修改产品、kernel、成本或测试期望，未执行 GPU、NCU、CUPTI 或新全仓扫描。

## 1. 结论及边界

**限定 CODE PASS：本批准备组件可以交由主会话整合。未发现本差异内需要阻断整合的产品问题。**

此结论仅覆盖已获 DESIGN PASS 的最小移植，不代表公共 `prepare/profile/auto`、报告及 joint 路由已完成，不代表原 240 恢复、固定 54 项或全仓端到端验收通过。普通 middle 路径不增加高级回退；公共选择和运行时资格仍由主会话独立实现、审阅和验证。

以下限制保留，不作通过项扩张：

- 高级 IR 是源码意图，不是编译后设备证据；不能凭高级模型消费未关联 runtime feedback。
- JSON 快照不承诺现有全部 `stable_id`、派生摘要与原对象相同或跨进程稳定命中缓存；正式身份必须使用当前实际快照。
- 真实合同组有一项因 `pinned TileSight required` 跳过；跳过不算通过。四个真实模型探针另外显式使用官方后端并完成。
- 本批没有公共 worker 的新接线；误编译异常被 provider 捕获后仍不得交付 complete 的入口集成测试，保留给主会话。

## 2. 审阅依据和范围

完整阅读：

- `docs/plans/high-ir-restoration-port-20260922-cn.md`
- `docs/plans/high-ir-restoration-port-design-review-20260922-cn.md`
- `docs/validation/high-ir-restoration-port-validation-20260922-cn.md`

已检查工作树及上级适用位置，未发现 `AGENTS.md`。核对了基础提交、工作树状态、全部新增实现和五个既有产品文件的差异。

产品范围（均相对 `src/tilesight_for_tilelang/`）：

| 文件 | 本次变化 |
|---|---|
| `contracts/source/high_ir.py` | 高级来源证据合同 |
| `model/frontend/source_snapshot.py` | 模块 JSON 深隔离和快照自校验 |
| `model/frontend/high_ir.py` | 高级 source 构造、来源和设备证据隔离校验 |
| `model/input_preparation.py` | 原输入准备代码机械抽取 |
| `model/analysis.py` | `SourceDAG.source_evidence` 可选字段 |
| `model/frontend/normalization.py` | FFI 打印字符串在边界转普通字符串 |
| `model/frontend/device_execution.py` | 来源进入同进程 proof；禁止高级设备证据借入和反馈 |
| `contracts/source/transfer_modeling.py` | 高级 transfer 来源与 publication 限制 |
| `model/graph/transfer_requests.py` | 高级 transfer 来源选择 |

另审阅 `tools/tileops_cases/model_guard.py`、两个新增测试模块及内部四例探针 `tests/high_ir_examples_probe.py`。公共 API/preparation/routing 不在本批差异；未将其他工作树的改动混入审阅。

## 3. 逐项审阅结果

| 检查项 | 代码和证据核对 | 结论 |
|---|---|---|
| lowering 前独立快照 | `save_json/load_json` 建立独立模块及 PrimFunc；记录 script、完整 module JSON、目标来源和摘要。`verify` 逐项核对当前内容及唯一 root。真实测试证明修改调用者模块不污染快照、修改证据模块会被拒绝。 | 通过 |
| 模块/root/目标边界 | 多 root、与选择函数不一致的 root、目标架构冲突、非 CUDA 目标拒绝；无声明时显式记录 H200 模型默认来源。并未编造设备查询结果。 | 通过 |
| Layout、同名轴和定义保留 | 真实 GEMM 自定义 Layout 经过 JSON 隔离后保持提取语义；同名不同轴及 Bind 定义关系保留。GEMM 完整 `SourceWorkProjection` 直接对象相等，未只比总 FLOPs/总 latency。 | 通过，摘要身份限制见第 5 节 |
| 不编译证据快照 | 高级准备只调用现有语义提取及 Simplify。真实专项禁止 capture、目标 lowering 和 compile；四例探针在导入 kernel 前安装 guard，并额外禁止 `lower_to_host_device_ir`。 | 通过 |
| 共享输入语义等价 | 抽取块与原 API 逐行比较（仅 helper 名替换）；真实标量/构造参数对照比较绑定结果和完整 analysis bundle。显式值驱动的工作量仍消费输入，缺输入仍拒绝；没有引入另一套绑定规则。 | 通过 |
| 不借入设备证据 | 高级校验拒绝 execution selection、device context 和 runtime feedback；`source_evidence` 进入 `_source_proof`，已登记的高级来源删字段后不能通过相同的同进程校验。 | 通过 |
| 普通 middle 不变更路由 | 普通来源未设置新字段时 proof 保持原表达式；本差异不改捕获、公共路由和异常回退策略。 | 本差异通过；公共整合另验 |
| 高级 transfer 来源 | 高级选择使用 `high_level_ir_assumption`，保留现有 transport/完成协议；合同拒绝高级选择携带 compiler wait publication。有效高级 source 没有 execution selection，既有 compiler publication selector 不会产生该证据。 | 通过 |
| 不改成本/核函数 | 工作树产品差异限于上表；未改 Work、DAG/native、成本算法或原 examples 配置。单位测试的合成 IR 仅验证组件不变量，不作为非法 kernel 的替代覆盖 case。 | 通过 |
| model-only guard | 检查 JIT/编译/codegen/GPU 初始化/外部编译器拦截、失败恢复和 sticky violation。通用 guard 允许 IR-only lowering，高级探针另外禁止该调用；不是声称防御恶意代码的沙箱。 | 组件通过；公共 worker 接线另验 |

## 4. 独立验证及原始证据

审阅者没有重跑远程长模型批次；直接解析实施者归档的原始 JUnit、四例 summary 和八份 native JSON，并在当前本地工作树补跑聚焦测试。

本地复核命令（PowerShell；显式指定当前源码，避免其他 editable checkout）：

```powershell
$env:PYTHONPATH = (Join-Path (Get-Location) 'src')
python -m pytest -q tests/test_high_ir_preparation.py tests/test_tileops_model_guard.py tests/test_transfer_modeling.py tests/test_compiler_wait_publication.py
```

结果：**46 passed、12 skipped、14 subtests passed，3.27 秒**。本地缺 TileLang 的跳过不作真实 IR 证据。首次未指定 `PYTHONPATH` 的执行误导入相邻旧 editable checkout，出现三项收集错误；定位当前源码后上述执行通过，该环境路径错误不归因于本产品差异。

远程材料位置：`docs/validation/high-ir-evidence-20260922/`。部署和 Python 路径见移植验证记录；官方 TileSight revision 为 `7dd2179f0e8f89039cd1296b184750cde759fa5d`。

| 原始材料 | 审阅者核对结果 |
|---|---|
| `high-contracts-final.xml` | JUnit 97 个记录：82 passed、14 passed subtests、1 skipped；0 failure、0 error；8.733 秒 |
| `high-extended-contracts-final.xml` | 14 passed、无 skip/failure/error；5.257 秒，含追加完整 Work 对账；与前组存在重复，不相加作为独立测例总数 |
| `*-summary.json` | 四例 snapshot/original 均 complete、reason null，后端 revision 一致；明确标记 compilation forbidden |
| `*-original.json`、`*-snapshot.json` | 四例完整 `phase_timings` 与 `region` 逐字段一致；差异例外仅见第 5 节 |

合同组唯一跳过：`test_dead_tma_request_does_not_force_ordinary_copy_into_async_native_route`，原始原因 `pinned TileSight required`。未把此项计入已通过。

| 原 example | snapshot / original 预测（μs，两者一致） | 完整 phase timing 条数 |
|---|---:|---:|
| GEMM | 2671.962441143505 | 27 |
| GQA | 502.6986365502127 | 1812 |
| Sum | 36.62140952380952 | 5 |
| GELU | 71.23139047619047 | 3 |

这是既有配置下高级准备的同版本隔离对照，不是 GPU 实测精度验收，也不是公开入口端到端验证。历史高级结果一致的陈述由实施者验证记录提供；本次独立复核直接对照的是上述当前归档原对象/快照两组原始产物，不用历史数字替代新证据。

## 5. 非阻断限制：摘要身份与整合责任

现有 `_structural_token` 对子表达式调用 `tvm.ir.structural_hash`。独立对象的自由 Var 身份可影响旧 `stable_id` 及派生 `facts_digest`。本批没有改这一算法，也没有从正式 decoder 或身份校验删除这些字段。仅测试对照将这两个标签单列，其余 occurrence id、引用、顺序、访问、依赖和域归属仍比较。

独立复核 native JSON 的具体结果：

- GEMM、Sum、GELU 的整份原始/快照 native 文件内容相同。
- GQA 整份文件不相同，差异只在 `source_pipeline.periodic_schedule_digest` 及两条 `source_pipeline.grid_summaries[].finite_result_digest`。其余 native 字段相同，包括所有 1812 条 phase timing、region、grid timing、source residency 和最终结果。
- 因此只能声称计量结果及上述语义对账通过，不能声称 GQA 整份 payload 或全部派生摘要相同。源标签的既有限制及这三处结果摘要差异都须保留，不能据此拼接旧缓存/旧 runtime 身份。

主会话整合时仍需验证：共享输入由正式入口统一消费；选择/analysis digest 绑定当前快照；高级首版 runtime 资格维持 `not_eligible`；普通 middle 不发生无声回退；worker 的 sticky violation 不被结果处理吞掉。以上是已批准设计的既定后续步骤，不要求本批额外实现新框架或扩张覆盖范围。

本记录不签署整体产品验收，不授予 commit/push、重新降低门槛、替换非法 kernel 或追加 GPU 批次的权限。
