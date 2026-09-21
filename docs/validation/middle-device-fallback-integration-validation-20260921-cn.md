# Device 可选增强与 copy 中间层回退：集成验证记录

日期：2026-09-21。**状态：本轮约定范围完成，两个子项均取得限定 CODE PASS，正式定向扫描、全套测试及后续测试适配、wheel 验证完成。** 本轮没有新增成功输出 latency 的冻结失败测例，不以更换拒绝原因代替支持率提升。

## 范围与基线

- 主仓库：`tilesight-middle-ir-experiment-20260921`，HEAD `fe5630959b1709dcad626c25d211b08c81f2b731`；保留已审阅的 manifest、R1、R3、R4 未提交修改。
- 设计：[总方案](../plans/middle-device-fallback-integration-plan-20260921-cn.md)；两个子项分别已有独立 DESIGN PASS。
- TileSight preview：`7dd2179f0e8f89039cd1296b184750cde759fa5d`，继续 DAG/model_native；TileLang 0.1.12。
- 只使用 CPU lowering 与模型分析，不新增 GPU、NVCC、NCU 或 CUPTI 执行。
- 原冻结扫描共 272 个测例配置：194 complete、34 unsupported、41 failed、3 timeout。本轮定向分母为 F01 的 23 项与 F02 的 14 项，不生成未经全仓复测的新成功率。

## 已完成的只读核查

原 F01 的 23 份 bundle 全部仍保留。按原 guard 读取受管 copy/TMA 请求、原始参数及线程轴，未重新 lowering、修改 bundle 或运行流水分析。结果在 183 的 `/home/ang.gao/r3-dependency-20260921-gm3eBN/frozen-copy-requests-v2.json`，每项带原 bundle SHA256。v2 将不可变映射输出为真实 JSON 内容，取代初版诊断脚本的映射对象 repr；没有改变原始 bundle。

这些请求均未显式指定 `leader_scope_threads`，需要依据中间层可证明的当前参与范围处理默认值，不能直接假定整个 CTA。线程记录包含长度为 1 的 y/z 轴；一维适用域按真实 thread binding 与非退化维度判断，不按变量名或轴记录数量判断。该核查不是新支持率或同步正确性验收。

## 实施中阶段记录（不替代最终验收）

kernel capture 第一小步在 183 的真实 TileLang 环境运行 5 个定向正反例，5 passed，2.62 秒；目录 `/home/ang.gao/optional-device-20260921-T35Ln9`，JUnit `optional-capture-first.xml`。覆盖完整模块/精确调用位置、无法关联时不选择、模块/selection 改动拒绝、中间重复 launch 位置拒绝。此时 Prepared/成本/工具接线尚未完成；后续新增范围外 wrapper 副作用反例尚不包含在该 5 项记录中。

随后同目录 `optional-contracts-third.xml` 的可选 device 与既有 device 合同定向测试为 35 passed，9.76 秒；主会话已直接核对 XML，含无 device 增强时的简单模型完成、runtime manifest 拒绝及选择记录一致性检查。该数不与前述 5 项相加。独立代码初审仍提出 host 控制范围、source/module 关系及多路径工具状态三处待闭环，故此阶段不作 CODE PASS 结论。

## F02 的完整分类结果

183 同目录 `f02-capture-v1/` 已完成 14/14 单次 lowering 捕获。**14 项全部在原始中间 IR 内有多个独立 launch 范围（2–5 个）**，得到 `MIDDLE_LAUNCH_SCOPE_UNSUPPORTED`，没有新增 latency。它们不是仅缺可选 device 元数据的单 launch 输入，不能借回退策略将多个 launch 拼成一个。

每项保存 source/middle/host/device 四份完整原始模块、编译配置、源文件 SHA256、错误位置及耗时。normalized 尚未执行，不补造第五份产物。主会话已读取逐项记录及汇总；单项耗时之和 48.56 秒，不等同整个批次墙钟时间。原始证据还保存在本地 `Temp/optional-device-evidence-20260921/f02-capture-v1/`。

最终集成复用这 14 项分类证据；主会话核对分类 JSON 所列 capture_selection.py、capture.py、occurrence.py 的 SHA256，三项均与当前源码一致。不重复运行在同一准入边界停止的 14 项。F01 的 23 项已另行完成正式入口新捕获重放，合并台账明确区分两类验证步骤。

四代表 `representative-adoption-v2/` 已完成 prepare/adoption 检查，均保持 device adopted；这不是正式成本/latency 回归：GEMM 256 线程、动态 shared 98304 字节、总声明 shared 98352 字节；GQA 384 线程、动态 shared 98304 字节、总声明 shared 98376 字节；Sum 128 线程、动态 shared 32768 字节；GELU 128 线程、shared 为 0。数据来源为该阶段的 device IR，不是实测 occupancy。

## 最终合并验证清单

| 验证 | 要求 | 当前状态 |
|---|---|---|
| kernel device 选择合同 | 正常采用、缺证不采用、真实矛盾拒绝；中间层单 launch 独立判断 | 定向完成，子项限定 CODE PASS；四代表均保持 adopted |
| copy 选择与协议 | transport/completion 同源、Work 唯一、等待与发布不补造 | 定向测试通过，独立限定 CODE PASS，CF-1 至 CF-3 关闭 |
| 37 项定向核查 | 固定输入、完整分母、各阶段状态/时间、原始产物；更换错误不等于成功 | F02 14 项捕获分类、F01 23 项正式回放均完成，仍全部 unsupported |
| 四代表正式模型 | GEMM/GQA/GELU/Sum 的 IR、Work、依赖、Timing、驻留和 latency 不退化 | 全部 complete；五份 IR 与 latency 精确一致，完整 profile 差异留档 |
| runtime/joint | 模型可完成与关联资格分离；无唯一执行目标不回灌 | not_eligible 合同与报告 65 项通过；非真实采集 |
| 报告 | JSON/表单/HTML/Perfetto 明确中间假设及未采用 device 的原因 | 定向测试通过，冷报告 nested plan 与消费记录篡改被拒绝；独立审阅通过 |
| 产品测试 | 合并末版全套，记录依赖跳过及失败，不重复加总定向测试 | 原始全套 1618 passed / 3 failed / 284 skipped；经审阅仅适配两测试模块，补跑 18 passed，原三项失败全部消除 |
| wheel | 合并末版构建、隔离安装、导入与包依赖检查 | root/runtime 0.4.0 wheel、新 venv 安装、pip check、仓库外冷导入及 codec 通过 |
| 独立代码审阅 | 两子项及共享集成结果 | kernel 与 copy 子项限定通过；copy 终审独立复核共享集成证据及 tests-only 适配 |

runtime 复用只有在编译/输入/产物身份仍匹配时才允许；capture schema 变化导致旧记录不匹配时如实记录，不声称完成真实 joint 回放。

## 正式定向扫描结果

冻结代码归档 SHA256：`f4cc0c30441603011e8dc39bac6dd9abd7828dd778c6810fa58b25731f43af41`。183 目录 `/home/ang.gao/middle-fallback-integration-20260921-mh6tY1`，结果 `formal-replay/`。本批次 2 个 worker、每项 360s 上限、27 项一次执行：**4 complete、23 unsupported，0 failed、0 timeout**。完整测例参数、源文件 SHA、IR、profile、耗时和日志随结果保留。

环境：`CUDA_VISIBLE_DEVICES='' V2P_NUM_SMS=132 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:.:runtime/src`；`TILESIGHT_SOURCE_ROOT=/home/ang.gao/tilesight-preview-20260920-r29R3c/upstream`。Python 为 `/home/ang.gao/tilesight-source-venv-final-gvyoKK/bin/python`，入口 `-m tools.scan_middle_ir --output formal-replay --workers 2 --timeout 360` 加冻结 23 项及四代表 `--case`。没有 GPU 计时。

| F01 当前正式入口阻塞 | 数量 |
|---|---:|
| 有限同步关系尚不完整 | 14 |
| 访问数据版本尚未证明 | 2 |
| 不同 buffer view 共用 storage，映射尚未证明 | 1 |
| 通用阶段执行次数尚未绑定 | 4 |
| 非均匀流水不满足现有驻留/单 wave/cluster 支持条件 | 2 |

以上 23 项均已进入 `tilesight_native` 阶段；回退不替代同步与数据关系求解。F02 另 14 项仍为原始中间层多 launch。`targeted-comparison.json` 汇总全部 37 项，明确标记 23 项为 `formal_model_attempt`，14 项为 `reused_verified_capture_rejection`；本轮不更新全仓 272 项的成功率。

| 代表测例 | 本轮 latency（μs） | 与 R3 基线 | 本轮单项分析耗时（s） |
|---|---:|---|---:|
| GEMM | 2356.0859203220186 | 精确相同 | 15.07 |
| GQA | 856.0179174004867 | 精确相同 | 195.56 |
| GELU | 71.23139047619047 | 精确相同 | 8.88 |
| Sum | 36.04919999999999 | 精确相同 | 5.81 |

基线来自 [R3 合并验证](middle-device-r3-integration-validation-20260921-cn.md)。四代表的 source/middle/normalized/host/device JSON 全部精确一致；bundle/native/profile 并非字节相同：capture v2、新的 execution selection/runtime eligibility、身份及其派生摘要、捕获耗时改变。完整未过滤字段差异存于 `representative-comparison.json`，不能把身份变更写成整个报告完全不变。

本地合并证据目录：`C:/Users/AG/AppData/Local/Temp/middle-fallback-integration-b4022010025f4a108bf715dafb066a84/`；`local-gates/` 保存全套原始日志、JUnit、wheel SHA、构建/隔离安装及冷导入命令和结果。逐项大产物留在上述归档目录，不塞入源码树。

## 全套、测试适配与安装验证

独立 session 在冻结产品上仅运行一次全套：**1618 passed、3 failed、284 skipped、209 subtests passed，338.96 秒**。初末源码/测试 SHA 完全一致。跳过：222 项缺少 TileLang/TVM、57 项缺固定 TileSight、4 项为 opt-in、1 项缺 Perfetto；不能将跳过算通过。

三项失败已逐项定位并经独立审阅批准 tests-only 适配：

1. `test_contextual_pipeline_costs.py` 的空 Work 简化对象缺少新 selector 所需的语义输入。增加 typed empty `KernelPlan`，保持真实 selector 与原有一次 Work/一次 finite graph 断言，不改产品。
2. `test_refactor_vnext_contracts.py` 的两项断言仍认定 registry 为 71 类型且全部属于旧 facade。保留旧 facade 106 个导出/69 个 dataclass 的冻结边界，明确新增 canonical-only `KernelExecutionSelection`；验证唯一类型归属、registry 72 类型及冷导入不触发 model/backend。

两模块补跑 **18 passed、72 subtests passed，3.71 秒**，`test-adaptation.xml` 保留结果。原三项失败均通过，其他全套已通过节点不变；未再运行全套，因此不写成“全套一次全绿”。末次产品没有变化，未重跑四代表和 wheel。

双 wheel 均为 0.4.0，外部 staging 构建、全新 venv 无索引安装、`pip check`、仓库外 `-I` 冷导入及 AnalysisRequest/ManifestV4/KernelExecutionSelection codec 均通过；导入来自该 venv，没有加载 model/TileLang/TVM/TileSight。

- adapter wheel SHA256：`38c0956ba60f56456a79056bf9e7a45b786a1a4cfc8eba572706fb42788bd07b`。
- runtime wheel SHA256：`0c31899cb1f41f5468167b0dfed1a6c607608d9537b5aa7e43f6db3700c7e5f8`。

本次不声称新版 capture v2 已复用真实 NCU 观测完成联合回放；runtime/joint 验收仍是合同、资格与报告分流测试。

## 独立终审

[可选 device 代码审阅](../plans/optional-device-context-code-review-20260921-cn.md) 与 [copy 代码终审](../plans/middle-copy-fallback-code-review-20260921-cn.md) 均为限定 CODE PASS。copy 终审独立确认 CF-1 至 CF-3 关闭、五个关键产品文件 SHA 与冻结点匹配，复核 27 项正式结果/37 项对账、四代表完整差异及测试适配 XML，并运行小模块 39 passed / 4 skipped。未发现新增阻断项；该结论不涵盖真实 joint 采集、37 项剩余解析缺口或全仓支持率提升。

本轮不提交或推送；实现与证据完成后按用户指示发布。
