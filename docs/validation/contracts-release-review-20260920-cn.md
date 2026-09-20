# Contracts 整理限定发布审阅

日期：2026-09-20。基线 `95d0ab38980a1e486abeb60d3acd348198359cbd`，审阅当前 `refactor/contracts-20260920` 待提交工作树，包括新增文件。审阅者未参与产品或测试实现，仅编写过独立失败调查/处置设计。本次只读代码、现有证据并运行定向测试；未重跑全套、未启动 GPU、未提交或推送。

## 1. 结论与授权边界

**LIMITED CODE PASS：本轮 contracts 整合、获批历史流程退役及已审测试维护没有未关闭代码阻断项，可按用户授权提交并推送，必须如实保留已知基线失败。不是全仓 PASS，不是旧 persistent 功能修复完成，也不是原 S4 全部验收完成。** 最后一次 183 全套及失败节点对照已核验，新增失败节点为零；详见第 7 节。该结论不包含未来增量，也不授权绕过受保护分支或发布流程。

用户最新决定是先提交本轮、persistent 循环解析另行修复。该决定允许保留已知失败，不允许把旧成功断言改为 unsupported、skip、xfail，或以乘 4 更新 Work 数值取得通过。本审阅检查到旧 persistent 正式入口的 `status == complete`、native/结构成功断言仍保留；本次未实施旧 anchor 文档中建议的成功→拒绝替换。该处置设计仍受独立审阅意见约束，不能把它作为已批准测试删改清单。

当前限定发布不新增对全部旧 anchor 成功的承诺，也不撤销原成功监测。后续需独立解决有限/persistent 解析、精确发生域、首尾与 guard/依赖问题；不得放宽 quantity provenance 准入或恢复 family 名称捷径。

## 2. 产品差异检查

| 范围 | 独立核查结果 |
|---|---|
| cache 字段权威来源 | `cache/shared.py` 集中共同模型参数与五个遍历字段；内部 Snapshot 继续包含 `coordinate_bindings`、保持自己的校验；公开旧 Provenance 指向共同类型，未强行把内部完整证据和展示报告合成一个对象。正式内部证据定义和 source cache 消费未改。 |
| 冻结旧 v1 | `cache/legacy.py` 仅做明确旧字段投影/别名，拒绝未知 evidence schema 和非空内部 coordinate bindings；decoder 对 v1 traversal 执行精确字段检查，连空的新字段也不能混入 wire。旧合法字段不补新字段、不重写旧摘要链。 |
| timing 权威来源 | `PeriodicEstimate` 从 profile 移至独立 `results/timing.py`，profile/performance 单向引用同一类；没有复制第二个定义、没有相互顶层导入。此前独立审阅已做 class AST 与公开 alias 身份检查。 |
| typed 异常路由 | 只将原来的两种 folding capability gap、非均匀 CTA branch 改为专用 ValueError 子类；触发条件和既有 fallback 保持。普通同文案 ValueError 不再误入 fallback，专用异常改变文案仍正确路由。非均匀时间 quantity 拒绝没有放宽。 |
| 结构校验顺序 | bundle 在依赖合法表达式图的 query 前检查 semantic 引用/环；非法输入返回原诊断，合法输入仍执行原 graph completeness 主体。没有把未知结构标 complete，也未吞掉合法结构下的 resolution 异常。 |
| catalog 与 metadata | projector canonical callable 身份映射回原 component ID；原 required IDs 没有删。两个 pointwise descriptor 仅扩充已有三项 expression reuse 元数据的 accepted_attrs，required attrs、校准 key 和成本公式没有变化。 |

完整生产 diff 中未发现 Work 算式、primitive shape、计时选择、cache 层流量或 runtime 观测算法变更。通用 `content_digest/text_digest/byte_digest` 未修改；没有为已退出 manifest 新建摘要协议。例外不是隐藏的「模型无修改」：异常分类与校验顺序确实改变错误接口行为，已以正反例覆盖，不能描述为纯移动文件。

本次独立执行 `test_memory_analysis_contracts`，验证 v1 摘要 `204f5a110df2efd7863430148ec6c0349980d1acbf3d001d545969cf5be4f5af`、完整公开 payload 的 LF/CRLF 格式化 JSON 往返、旧字段严格解码、缓存内容篡改拒绝、非空内部坐标不丢失。外层报告/model 的既有摘要校验实现未改。此前 [S1 独立代码审阅](../plans/contracts-consolidation-review-20260920-cn.md#s1-独立代码审阅) 还从旧基线 AST 独立重建过旧 evidence 投影，与新 helper 逐字段相等；不是以候选输出直接生成新的历史 oracle。

## 3. 删除与测试维护范围

第一批只退出无当前消费者的 `numeric_progress.py`、core 影子 `AdapterProfileReport`、扫描插件两个 helper 及三项专属测试；正式公开 results/profile 报告、离线读取与公开 renderer 保留。重复旧 schema fixture 收敛为参数化版本拒绝，十份当前 fixture 仅按批准的 1.36 字段/派生 digest 刷新，操作和负例诊断未改。参数版本反例用自洽 facts digest 到达 `SCHEMA_MISMATCH`；原字节内容篡改的 digest 反例仍单独存在。

R0/R1 退出与已审清单一致：八个历史工具、六份发布/观测 JSON、R0 测试文件及 R1 末两项发布测试；R1 前 17 项 provider 合同保留。正式 provider/facade、source-only/scan/CUPTI 插件、固定 `tools/tileops_cases` suite、Stage7 共享资料、历史来源 label、现行 runtime/joint 和旧合法报告读取没有随之删除。再次对 `src/tools/tests/runtime` 搜索退休模块/工具名未见活跃遗留调用；其他工具的同名 `_numeric_summary` 是不同本地函数，不在删除范围。

新 `test_tileops_suite_integrity.py` 使用最小有效单文件 suite，先真实 load 成功，再验证文件缺/增/字节变化、六类身份变化、mapping 顺序稳定、重复 case/错误 snapshot、两种输出防覆盖。未修改产品 validator，没有重建 231 行旧发布物或硬编码历史规模。输出反例同时检查原字节和未启动 worker。

测试隔离/故障注入维护的差异同样没有削弱目标：

- 固定参数身份/ABI 原断言移入每 case 独立进程，当前源码路径、退出码和诊断明确；不删除跨 checkout 身份拒绝。
- handler 有 surface 的 generic、无 surface/handler 的 opaque、handler 抛错分开验证；嵌套 RNG 真正进入表达式提取，作用域 registry snapshot 恢复。
- source-only 探针指向实际 JIT compile、TileLang lower、CUDA 访问；不存在 `create=True` 伪探针。optional comparison 可成功/失败，但真实 native/periodic/主结果保持一致；没有 stub 主模型数据流。

## 4. 最后三个测试增量复审

**GEMM typed copy：通过。** 不仅追加 CUDA tuple：保留 tensor `2×128×128×64`；由 `semantic_operation_id` 回查 source copy/access IDs；验证 fp32→fp16、base elements=128×128、execution multiplier=1，且 region ancestry 不在 trip count=4 的 K loop 内；验证 count/issue equivalents、semantic FLOPs=0、destination issue dtype 与非专属 proxy。旧 attention 的成功断言没有随此变动。主 session 报告 183 定向 1 passed；本审阅静态核对代码和真实 GEMM fixture，未在 Windows 冒充执行依赖环境用例。

**Scalar identity mirror：通过，初版错误已关闭。** 审阅期间第一次独立运行发现 `MultiplicityLedger(())` 违反现有 nonempty 合同，立即报告并保留失败 XML。修订后用 rank-zero scalar addition、真实 `_Facts`/interpreter/`SemanticStructuralDeriver`/`build_work_multiplicity` 生成合法 baseline；flops=1、logical_elements=1、identity extent/value=1，source facts/target 有真实关联；正例 validator 无错误。删除 identity entry 时其余合法 entry 保留，准确报告 missing mirror；改 target 同时报 missing 原目标与不存在的新目标。旧大 anchor mirror 测试仅移除依赖偶然 `.identity` 的尾段，前面 mutation 均保留；未放宽产品 nonempty。修订后的独立定向通过。

**Conv 单次 carry：通过。** Stage3 不再错误要求 semantic carry 为空，而是验证唯一 contraction self-carry 和 distance=1。新增 `test_single_iteration_carry.py` 把 carry evidence 追到 semantic read-write accumulator、trip_count=1 loop；真正调用固定官方有限展开，with/without carry 返回结果相等，事件数等于真实 phase 数，约束数只含 distance=0 依赖。另从正式 SourceDAG→execution plan→official native 检查 8 个唯一 phase occurrence、contraction 一次。只用单位 timing 隔离次数/结构，不将其声称性能预测或实测。独立审计 [原始证据](contracts-conv-carry-20260920-cn.md) 记录 8 事件、6 普通边、0 carry 边；主 session 报告新增测试 183 为 1 passed。未修改 semantic carry 或展开算法。

## 5. 验证证据与不能外推的结论

| 证据 | 可以支持 | 不能支持 |
|---|---|---|
| 本审阅独立 Windows 定向：最终 **56 passed / 4 subtests**，2.05s | memory/v1、结构顺序、suite 完整性、wheel 比较器、scalar identity、typed 异常路由和实际 folding gap 负例通过 | 全仓或依赖于 TileLang 的所有集成通过 |
| 本审阅另一独立选集：**42 passed / 9 subtests**，164.23s | contracts 依赖/身份边界、model performance 报告、真实 canonical projector 扫描、Phase0 serialized fixtures 与公开 renderer 通过 | 全仓零失败或旧 persistent 已支持 |
| 既有 Windows 全套：1286 passed / 211 skipped / 278 subtests | 当时 Windows 有效执行集合无失败 | 211 skip 等同通过；最终新增测试已包含于此数 |
| 既有 183 全套：17 failed / 1517 passed / 7 skipped / 312 subtests，384.71s | 真实 checkout 与固定依赖集合的完整失败清单；failure 含 subtests | 17 个独立 kernel；最终新增维护后仍使用旧数字作为新全套结果 |
| 最终 183 全套终端总结：**13 failed / 1523 passed / 7 skipped / 312 subtests**，384.00s | XML 独立确认 10 个失败函数、13 条 failure，全部已见于基线；五项指定维护测试真实执行通过 | 全仓 PASS；将终端 subtest 插件计数等同于 XML testcase 节点计数 |
| 四个正式示例 baseline/candidate 精确比较 | WS GEMM/GQA/Sum/GELU 的 results、semantic summary、phase/dependency 与指定预测数值相等 | 所有旧 attention 输入成功、模型预测精度或 GPU 新采集 |
| 根 adapter wheel 完整 fresh-venv 验证 | 五份冻结输入 payload/view/HTML 和全量 71 张 CSV 与本次构建源码一致；导入来源隔离、无 backend、CLI/alias/metadata 检查保留 | 与历史呈现快照完全相同、模型正确性、独立 NCU runtime wheel 已验收 |
| 五份既有真实 NCU 观测回放 | 原身份/receipt/artifact 验证通过、原观测未改；独立 runtime 7/7、历史 joint 36/36 输出逐字节相等；fresh joint 全部数值/结构叶精确相等 | 新采集或完整指标观测；fresh joint 所有 identity 字符串/派生摘要与渲染引用均已闭环 |

本审阅定向 XML：仓库同级 `tilesight-preview-validation-20260920/contracts-release-review-targeted.xml`（初版 identity 失败，55 passed/1 failed）、`contracts-release-review-targeted-final.xml`（修订后 56 passed）与 `contracts-release-review-boundaries.xml`（42 passed）。不覆盖、删除或改写首轮失败证据。`git diff --check` 和后续 staged `git diff --cached --check` 通过；CRLF 提示不是差异错误。

最终根 wheel 证据 `m6-wnmp2gah/result.json` 的 status=pass、CSV=71、HTML=5、backend dependencies absent；SHA256 为 `7da89f3aa30abec18f9255fb5d33fb50652bc383fe3d9943c1605536476fd8c0`，大小 805020 bytes。本审阅独立计算实际 wheel 文件 SHA256 与记录相同，核对安装侧与 `source-reference.json` 的完整 reports 字典完全相同，并对比**当前 325 个包内 Python 文件与构建副本 `m6-wnmp2gah/s/src`**：两侧数量均 325，逐文件 SHA256 无差异。此前 `m6-rma7j0ki` 同样通过，但在 `shared.py/timing.py` 清除 EOF 多余空行后主 session 重新构建，发布引用此次最新产物，不把旧字节摘要混作新产物。本审阅只核验产物，未自行重复构建。`runtime/` 文件零 diff，但这只缩小变更风险，不构成独立 runtime wheel 安装验证；不新增该项通过声明。

真实 runtime 证据的限制仍按 [回放记录](contracts-runtime-replay-20260920-cn.md) 保留：同基线跨进程也会出现 TVM 结构 hash 差异；补充 GEMM 350/352 个差异叶已有真实摘要输入及派生链取证，尚不能外推为其他四例和全部 HTML/CSV/Perfetto 引用的证明。剩余字符串差异不是本审阅发现的明确数值回退，但不能以“都是 hash”白名单放行成 S4.4 PASS。其后续闭环与本轮允许先提交的范围明确分开。

## 6. 最终交付条件

本轮只可使用“contracts 整理已审，可带明确保留的既有失败提交”的结论。最后一次 183 全套已经确认除已知旧 persistent/旧 anchor 责任之外无新增失败；有限 Conv、GEMM cast 和 scalar identity 的五个维护/新增测试均实际通过。文档须明确用户的新提交边界，不能保留「本轮全仓零失败已完成」或「旧 persistent 已退役」的相反表述。此前 anchor 处置文档第 5 节是未批准的下一批建议；本次用户决定及本审阅明确不执行成功→unsupported 替换。

后续 persistent 解析/Work 发生域修复、仍导出的旧 multiplicity helper 责任、runtime fresh joint 身份全链闭环和独立 runtime wheel 若要发布的验证，分别保留未完成状态。本审阅不将它们隐式打包为本次修复，也不授权为这些目标顺带改模型。若最终产品 diff 超出上表，或最后全套发现新增失败，须重新审阅对应增量。

## 7. 最终 183 结果独立核验

独立读取仓库同级 `tilesight-preview-validation-20260920/contracts-candidate-final.xml` 和 `contracts-baseline-full.xml`，以 `classname + name` 对照失败函数：最终 **10 个失败函数，全部在基线已有；新增失败函数 0**。最终 XML 的 failure 元素共 13、error=0、skipped=7，suite time=383.990s；pytest 终端由主 session 留报为 13 failed / 1523 passed / 7 skipped / 312 subtests、384.00s。

计数边界：JUnit `tests=1855` 包含 subtest 统计，而 XML 实际有 1538 个 testcase 节点，其中 1521 个节点无 failure/error/skip、10 个失败节点、7 个跳过节点。因此不能从这些 XML 节点直接反推出终端的 1523 passed；报告保留两种原始计数，不凑成同一分母。

剩余失败具体如下，均指向旧 persistent attention anchor；通用标题的跨 anchor 测试亦由该输入触发，而非 Conv/GEMM 新失败：

| 文件（测试名前缀省略） | 失败函数 | failure 数 |
|---|---|---:|
| Stage3 topology | `test_attention_first_and_last_predicates_are_concretely_specialized` | 1 |
| Stage3 topology | `test_attention_preserves_all_classes_and_only_requests_steady_middle` | 1 |
| Stage3 topology | `test_attention_proofs_fail_closed_under_independent_mutations` | 1 |
| Stage4 Work | `test_attention_pointwise_bytes_use_unique_address_projection` | 1 |
| Stage4 Work | `test_attention_pointwise_work_matches_independent_manual_formulas` | 4 |
| Stage4 Work | `test_attention_tma_gemm_and_reduction_work_match_manual_formula` | 1 |
| Stage4 Work | `test_four_supported_anchors_have_exact_operation_and_phase_work` | 1 |
| Stage4 Work | `test_multiplicity_closes_periodic_and_persistent_boundaries` | 1 |
| Stage4 Work | `test_pointwise_histogram_is_typed_and_domain_scaled` | 1 |
| H200 capability | `test_persistent_attention_reaches_official_native_dag_path` | 1 |

XML 最后一项仍明确为 `projection_unsupported != complete`，reason 包含 `nonuniform_source_pipeline_quantity:axis:0008.extent`；这直接证明旧成功断言仍执行，没有以 skip/xfail/改 expected 隐藏问题。multiplicity 失败正文明确其他三个 anchor 错误列表为空，只有旧 attention 十项 factors 不一致。

以下五个 testcase 在最终 XML 中均存在，且 failure/error/skipped 均为零：`test_gemm_and_attention_compute_work_uses_official_h200_costs`、`test_reduce_and_conv_are_full_native_without_fake_periodic_axes`、`test_typed_multiplicity_mirrors_reject_changed_targets`、`test_scalar_identity_mirror_is_required_and_has_a_real_target`、`test_conv_source_carry_has_no_extra_finite_occurrence`。

最后一次全套开始后仅整理 `shared.py/timing.py` 各两个 EOF 空行；本审阅对比旧构建副本与最终源码，确认两文件除尾部换行外文本完全相同。主 session 已同步 183 并报告 memory/performance 定向 28 passed / 9 subtests，未将其伪称又跑一遍全套。最终 wheel 已按第 5 节对应最终字节重新构建验证，故提交源码、wheel 和依赖验证间的这项差异是明确记录的纯格式变化。

最终结论维持 **LIMITED CODE PASS / 可提交并推送本轮审定集合**；原全仓绿色门禁和 S4.4 仍未满足，不在提交信息、用户交付或后续文档中改称已经满足。本审阅没有执行提交或推送。
