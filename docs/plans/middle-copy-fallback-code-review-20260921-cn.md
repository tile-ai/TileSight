# Copy 中间层回退：独立代码审阅

2026-09-21。最终状态：**限定 CODE PASS；CF-1、CF-2、CF-3 已关闭，共用集成 gate 在本子项范围闭合**。以下初审问题保留作历史记录，末节记录冻结产品复核与最终证据。本轮冻结失败集新增 latency 成功数为 **0**，不代表 37 项已修复。

范围仅为已通过设计审阅的 copy 回退：中央 transfer 合同、选择、同步、有限成本/cache/topology、profile 与报告出口。kernel optional-device 由另一 reviewer 负责，不重复审阅。审查按用户授权允许 middle_ir_assumption，不要求 actual lowering 正证；没有运行 GPU、编译器、全套或昂贵模型。

## 初审必须关闭项（历史记录，最终处置见末节）

### CF-1 / P1：不同 buffer ID 的同 storage 别名绕过异步覆盖检查

初审时 `transfer_selection` 检查读写作用域与 requested transport，但未检查受管 buffer 的同 storage view。`synchronization.py` 将 CopyGroups footprint 的身份设为 access.buffer_id；`pipeline_data.py` 后续也按 buffer_id 分组，不能补足这一缺口。

审阅者已用纯 CPU typed fixture 复现：完整 CTA 32 线程，两个 global→shared managed copy 分别写 A/B 的第 0 个元素；A、B 为不同 buffer ID，但 `source.details.storage_identity` 相同。之后单 commit、wait(0)、完整 CTA shared barrier。当前得到 **sync complete 且 access-version data complete**，把底层可能重叠的在途写当作独立存储。

必要最小修改：仅对本次新 fallback 目标检查已知同 storage 的其他 buffer view；未支持 view 映射时明确 unsupported，附目标 op/buffer/别名身份。首版可全部拒绝这些别名，不需要修改非目标路径或建立全局 alias solver。回归需包括不同 shape/offset 的真实 view 身份、以及同 storage 覆盖写或提前读；不能仅测试同 buffer ID 的不同 slot。主 session 已确认此项是本轮必要边界。

### CF-2 / P1：实际成本消费对账尚未落齐

初审所见 cache/topology 的 `access_transport_choices(semantic)` 只重算静态选择并返回 transport 字符串；入口装饰器 `record_transfer_modeling` 负责附 plan。已有 sync plan 与入口重算 plan 的一致检查是必要条件，但不能单独说明最终 cache binding、transfer 标签及 Timing 来源确实消费了该选择，也不能代替唯一 Work owner 核对。

实施者已确认该部分正在补，并非声称当前已冻结完成。最小 gate：在既有 finite cost/cache/topology 结果上，按被执行目标 op 检查 selected transport 与实际 binding/Timing 来源、issue/completion 对应和一次 Work owner；随已有结果保留消费凭据。只复用既有 digest/结果身份，不另建审计平台，不重构普通 copy。最终审阅必须检查真实输出，不能只测试 monkeypatch/callback 返回同一个 plan。

### CF-3 / P2：冷报告只对齐顶层副本，遗漏实际同步消费计划

初审 `validate_source_report_payload` 只比较 report_facts 与 native/periodic 顶层 transfer_modeling。审阅者从现有小型 report fixture 构造合法顶层 plan，再把 `tilesight_periodic.source_pipeline.costs.synchronization.transfer_modeling` 换为另一 binding_context_digest 的内部自洽 plan（同步 action 的 selection 标签一并重算），JSON dumps/loads 后，校验仍接受。

必要最小修改：当既有实际 cost/sync payload 已存在时，检查其中的 transfer plan/消费记录与顶层记录一致；缺少计划应按声明 fallback 与否区分，不误伤无新字段的旧报告。不要重跑 selector，也无需验证整个历史报告任意字段。新增“顶层一致、嵌套消费计划不一致/丢失”的冷 JSON 反例。主 session 已要求此项关闭。

## 非阻断范围澄清

同步实现当前限制同 barrier/slot 一个固定 elected domain，且 bundled arrival 的 expected_count 必须为 1，比“每个 op 单选举组”更窄。主 session 同意首版保守拒绝多域/expected2；实施者须明确记录支持域与具体拒绝原因，不需要扩展新同步协议，也不能将此限制称为用户要求证明 actual lowering。

## 已确认及初步验证

- 静态 selection 的 basis/device 字段明确为 middle_ir_assumption/not_adopted；kernel device object 不升级逐 copy 来源。
- 新 managed 路径选择 cp_async_issue，复用既有 group commit/wait/publication 状态机；TMA 对前序 emit_arrive=0 producer 也纳入候选，验证首个合资格 warp 的候选 payload/slot，一份抽象 elected arrival，不固定实际 lane。
- 已有 topology/cache 变更至少集中复用同一静态 selector，有限成本开始核对 sync plan；四入口已从旧总 guard 向支持域检查迁移。上述不是 CF-2 已关闭的结论。
- HTML 显式审计表、summary、Perfetto 元数据与 phase operation 关联已有接线；完整冷消费一致性仍受 CF-3 阻断。
- 审阅者独立运行两个小模块：`test_transfer_modeling.py` 与 `test_transfer_request_acceptance.py`，**34 passed / 4 skipped，3.32 秒**。跳过不算通过；该结果仅对应初审时点，不追认为后续修改或真实 23 项全部覆盖。

本轮只修改本审阅文档、运行 CPU 小测试及只读构造反例，没有改产品或测试。待以上问题修复、末版冻结与原始证据齐备后重新核查，不提前作最终 CODE PASS。

## 冻结末版复核与最终结论

审阅者重新读取修复代码、定向正反例和原始 XML/JSON，独立运行 `python -m pytest -q tests/test_transfer_modeling.py tests/test_transfer_request_acceptance.py`：**39 passed、4 skipped，3.78s**。未运行 GPU、编译器、完整模型或重复全套。五个关键产品文件 SHA256 均与 [copy 验证记录](../validation/middle-copy-fallback-validation-20260921-cn.md) 的冻结表逐项一致。

### CF-1：已关闭

`transfer_selection` 对新 fallback 目标的任一 operand 检查已知同 `storage_identity` 的其他 buffer view，明确返回 `transfer_storage_alias_mapping_unproved`，不会让不同 buffer ID 进入独立 footprint 的异步覆盖判断。该拒绝只作用于本次候选，不改变普通非 fallback copy。managed/TMA × 同形/异形四个反例均覆盖拒绝及不生成同步 action；正式 conv2d 回放也以该具体原因停止。首版不声称支持跨 view 映射，无需扩大为全局别名分析。

### CF-2：已关闭

`_verify_transfer_cost_consumption` 在实际 memory cost 与 combined Timing 生成后核对目标 global access 的唯一 cache evidence、选定 transport，以及每个实际 action 的 Work owner 和 issue/completion 端点；保存按 op/phase 的消费记录及既有 memory/Timing 摘要。既有 event projection 按 action ID 合并 issue/completion 为一个 owner，控制/发布节点不成为额外 copy Work；原零 Work metadata 检查仍在。该实现不是仅在入口附计划或由 callback 返回计划。

真实 TileLang/固定 TileSight 的小型 managed fixture 检验了完整 finite cost、两个 copy owner 和两条消费记录；定向测试修改实际 `bind_source_memory_costs` 返回的 cache transport 后明确拒绝。远端原始 `copy-targeted.xml` 为 **58 passed、0 skipped**，包含此测试，SHA256 与验证文档一致。此处采用用户授权的中间层估计，不把缓存/带宽模型证据冒称实际 lowering 或硬件测量。

### CF-3：已关闭

冷报告在既有 source-pipeline cost 与 execution-class 容器中递归核对同步 plan 和 op/phase 消费记录，拒绝与顶层选择不同的、即使自身摘要合法的 nested plan，也拒绝实际成本消费记录的 transport 篡改。读取并核对了这两个反例；JSON 冷往返、HTML 和 Perfetto 仍显示 `middle_ir_assumption`、未采纳 per-op device 证据及假设文本。该校验限定本轮选择/消费一致性，不声称为所有旧报告字段新增完整防篡改审计。

### 共用集成证据

原始证据目录为 `C:/Users/AG/AppData/Local/Temp/middle-fallback-integration-b4022010025f4a108bf715dafb066a84/`，归档 SHA256 `f4cc0c30441603011e8dc39bac6dd9abd7828dd778c6810fa58b25731f43af41`。审阅者核对 `summary.json`、`representative-comparison.json`、`targeted-comparison.json`，且后者声明的 results SHA256 与本地原始 `results.json` 相同。

- 正式 27 项为 **4 complete、23 unsupported、0 failed、0 timeout**。四代表 source/middle/normalized/host/device 五份 IR 和 latency 精确一致；完整 profile 差异为 capture v2、selection/runtime eligibility、捕获时间、既有 stable ID 及其派生摘要/签名，没有额外 Work、资源服务时间或 latency 数值差异。不能写成 bundle/native/profile 字节不变。
- 台账有 **37 个唯一 case**：23 项 `formal_model_attempt`，14 项 `reused_verified_capture_rejection`；全部 unsupported，全部无 latency。23 项剩余阻断为同步 14、access-version 2、storage alias 1、multiplicity 4、nonuniform occupancy 2。F02 的多 launch 分类属于另一个 reviewer 的准入范围，本审阅只核对其明确复用而非冒充新一轮模型完成的对账方式。
- 原始全套保留 **1618 passed、3 failed、284 skipped、209 subtests passed，338.96s**。XML 的三个失败节点恰为两处测试模块的适配问题。审阅者批准并核对 tests-only diff：空 Work fixture 新增 typed empty `KernelPlan`，不绕过 selector；旧 facade 106/69 冻结不变，新增 canonical-only `KernelExecutionSelection` 验证类型归属，cold registry 改为 72，仍检查 import 隔离。
- 两模块补跑 **18 passed、72 subtests passed，3.71s**；`test-adaptation.xml` 为 90 个含 subtest 的记录、零失败/跳过，SHA256 `7c97fc2765326fa8b3e147bb352bbc8e8632510a9264f5a4fb19049c762f57e5`。未把它改写为“全套一次全绿”。审阅者逐文件比对 `local-gates/source-sha256-after.json`，仅上述两个测试文件变化，产品/examples/tools 未变化，因此无需重跑冻结产品的 27 项或 wheel。

保留首版限制：managed full-CTA；TMA 同 barrier/slot 单固定 elected 域且 expected=1；generation 内全部 producer 各自合格；显式 wait/publication 不补造；同 storage 其他 view 拒绝。尚未证明的同步、数据版本、多 launch、generic multiplicity 和 occupancy 不在本次批准中放宽。

最终无本子项剩余 must-fix。**批准的是有明确假设和保守支持域的 copy 回退实现及其报告一致性，不是冻结失败集支持率提升或实际设备协议证明。** kernel optional-device 与 wheel 的专项结论沿用对应独立审阅，不在此重复批准。详见 [共用集成记录](../validation/middle-device-fallback-integration-validation-20260921-cn.md)。本轮仅更新本审阅文档，没有修改产品、测试或提交代码。
