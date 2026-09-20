# Contracts 清理候选与具体测试处置

日期：2026-09-20。只读盘点，未修改实现或删除测试。范围为 cache/results/public_contracts、报告、runtime/joint 及其工具调用；全仓测试数量和 Linux 失败分类由主 session 另行登记。结论依据当前调用、公开支持说明和可发现的回退，不依据测试通过与否。

## 一、实际交付边界

正式模型入口是 `model/api.py` 的 source API 和 `source_cli.py`。输出合同为 `contracts/results/source.py:SourceProfilePayload`；正式 runtime 联合入口 `runtime/src/tilesight_tilelang_runtime/joint.py` 也调用该 source API，并消费 native 的真实 memory projection。它们不生产旧 `AdapterProfileReport` / `CacheHierarchyReport`。

内部缓存证据仍在正式路径：`model/backends/tilesight/memory_costs.py:823` 调用 `evaluate_cache_projection`，消费 `MemoryHierarchyEvidence` 的命中率、流量和假设，再形成 `TileSightMemoryCostProjection`；因此不能把 `contracts/cache` 视为旧报告附属物删除。source 报告没有因为旧公开缓存报表的存在就需要新 v2。

旧报告仍有公开读取边界：根包 `__init__.py` 导出 `AdapterProfileReport`、`NumericRequestResult`、`RequestMemoryAnalysis`；`report/view.py:743` 接受旧对象/字典，旧 `report_view.py` / `report_renderers.py` 还执行严格模型校验。`docs/reporting.md` 明确承诺读取已有编译报告和兼容旧输入。`public_contracts.py` 仅五行模块别名，不是第二套实现。保留旧读取承诺不意味着要为旧格式发展新的生产能力。

`report` 的正式新报告包和 Perfetto 支持 source/joint 数据，`report/analysis.py` 承担当前六类诊断；旧 `diagnosis.py` 的完整报告诊断只见测试调用，但四个区间计算辅助函数还被 `tools/build_gemm_runtime_reference_tables.py` 使用。不能整文件删除后让实际工具断开。

## 二、清理候选

| 对象 | 观察到的使用 | 建议与前置条件 |
|---|---|---|
| `numeric_progress.py` 的 `NumericRequestPlanItem` / `NumericProgressObserver` | 全仓搜索只有定义，未见生产、工具、测试或现行文档调用 | 明确退役候选。删除文件及空余导入即可，无需为不存在的功能补新测试 |
| `tools/tileops_scan_pytest_plugin.py:_numeric_summary`、`_renderer_probe` | 无生产调用；后者有 `ReportRendererTest.test_tileops_probe_exercises_both_product_renderers` 一个旧测试调用；现行 `_profile_kernel` 已走 source hook | 可删除死函数及其专属旧测试/无用导入；保留插件本身，`run_source_only_tileops_scan.py` 仍加载它 |
| `contracts/core.py:AdapterProfileReport` | 与 results/profile 同名却不同字段；仅 `test_user_entry_contracts.py` 通过 models 使用旧类，未见生产构造 | 退役影子类候选；不要把不同构造签名静默 alias 为新类。保留同文件正在被 frontend、runtime/joint 使用的 KernelEntry/EntryArtifact/Diagnostic 等 |
| Phase0 清单中的四个 `artifacts/*` 路径 | 只参加存在性/raw hash 循环，未用于后续语义正反例 | 这四条历史产物记录可退出当前测试，无需恢复或逐格式迁移。保留后续真实 codec/校验反例；记录历史输出未跟踪、非数值真值 |
| Phase0 为每个旧小版本保存的拒绝 fixture | 大部分仅被清单 hash 循环触达；当前 decoder 统一拒绝非现行版本 | 合并为少量明确错误版本参数用例；无需为每个已退出版本永久保存文件。保留确有不同语义拒绝原因的用例 |
| 旧报告的 CacheTraversalProvenance/CacheModelAssumptions 重复字段 | 旧 decoder/报告合同实际读取，公开输入支持仍存在 | 可消除重复定义、保留最小读取合同；不能直接删旧读取，也不能以此要求正式 source 支持旧报表 v2 |
| `public_contracts.py`、results/legacy.py、results/profile-memory-performance-validation 旧报告族 | 根包导出、公开 renderer/validator 消费、文档承诺、wheel alias 检查 | 整族退出属于公开支持范围变更，须明确说明影响；无正式生产者不等于无离线消费者。维持读取时可冻结 v1，不新增 v2 生产功能 |
| `diagnosis.py` 旧完整报告诊断 | 旧合成报告测试；辅助函数被实际 GEMM 表生成工具调用 | 可退出未交付的旧诊断计算分支，先迁出仍有调用的四个纯辅助函数或迁移工具；当前 source 六类规则与阈值不作等价替换 |
| `contracts/runtime` 与 adapter/runtime 占位 v1 | docs/runtime.md 明确支持请求、已有 CUPTI 数据读取与 not_run；report adapter 和 wheel probe 使用 | 不属于正式 NCU v2/joint 核心，但有公开承诺，不能按“占位”直接删。若明确取消该公开功能，其专属协议测试可一起退役 |
| R0/R1 扫描工具和清单 | 补查确认只有专属旧发布/阶段观测 CLI 消费，现行入口已是 tools/tileops_cases | 第二次独立审阅已批准精确退役；15个文件及R1末2测试退出，共33个基线测试节点。当前provider17项保留，并以现行suite反例监测身份、快照完整性和输出保护；见第二批调查第6节 |

上述“可删除”是具体 S0.5 候选，不代表已执行删除。公开支持范围若另有明确决定，按该决定更新名单；不维护没有消费者的新兼容层。

## 三、具体测试处置

长期功能责任矩阵统一采用 [现有功能测试策略](current-function-test-strategy-20260920-cn.md)，此处只补充审阅得到的具体边界，不维护第二份矩阵。

- `tests/test_user_entry_contracts.py::UserEntryContractsTest::test_overall_status_is_derived_from_requested_stages` 和 `test_report_contract_is_json_serializable` 使用 `models.AdapterProfileReport`，即 core 中旧影子类。类退役时可以退役这两项；同文件的 `EntryArtifact` 身份、编译 key、参数规范化等测试不能顺带删除。
- `tests/test_report_renderers.py::ReportRendererTest::test_tileops_probe_exercises_both_product_renderers` 是 `_renderer_probe` 的旧测试调用，应随无生产调用的 probe 退役；这不是当前公开渲染器本身的退役依据，同文件公开 HTML/CSV 及安全输出测试保留。
- `tests/test_vnext_phase0_contracts.py::Phase0FixtureManifestTest::test_manifest_paths_and_digests_are_immutable` 是混合责任测试。拆除四个 artifacts 的存在性/hash 责任，保留后半段当前有效 bundle、facts_digest 篡改、purity/topology/identity/lane/loop-context 等诊断。旧版本文件若只验证统一 schema 拒绝，可合并参数反例，不逐历史版本迁移。
- `tests/test_catalog_inventory_b2.py::SymbolProjectorInventoryTest::test_declared_symbols_and_scheduling_critical_projectors_close` 仍监测真实投影声明。`catalog/components.py` / scanner `_PROJECTOR_ROOTS` 使用旧 facade 字符串，而 `model/graph/resolve.py` 真实调用 canonical dependency/periodic projector；应验证当前目标身份和调用，不删 required IDs 换取通过。scanner 复杂别名反例只有在扫描器仍被支持时才需要保留，重复排列可以合并。
- `tests/test_catalog_contracts.py` 的 `test_all_builtin_semantic_surfaces_have_live_handlers`、`test_surface_output_and_coverage_closures_fail_closed` 仍能发现“宣称支持却没有 handler/生产者”的当前回退，应保留。`test_rule_test_decorator_claims_match_catalog` 需要随已审定的测试退役同步更新声明，不能反过来让旧 test ID 永久锁住无用用例。
- 旧 `test_memory_analysis_contracts`、`test_model_performance_report_contracts` 只有在继续支持旧报告读取时才保留读取完整性、篡改拒绝及代表输出测试。损坏的“v1 标签+新增内部字段摘要”合成对象不能成为增加 v2 的理由。`test_refactor_report_validation` 中对私有 helper 同一对象和细碎错误先后顺序的锁定，可随清理合并；公开已约定的非法输入拒绝和数据不变性保留。
- `test_model_diagnosis` 针对旧诊断阈值/策略的分支可随旧计算路径退出；其中 `_fold_interval/_union/_length/_intersection_length` 仍有工具消费者，迁出辅助函数后保留其有意义的周期折叠/去重反例。当前 `test_perfetto_primary_report` 的六类规则及 source/joint 时间选择不受旧规则束缚。
- `test_refactor_runtime_contracts` 保护 adapter 的旧 CUPTI v1 请求、not_run 和已有数据展示，不能把它登记成正式 NCU v2/joint 的覆盖。正式联合覆盖由 `test_ncu_runtime*`、`test_runtime_source_identity`、`test_runtime_*occurrences` 等承担；旧 v1 是否保留按其公开支持范围决定。
- `test_tileops_scan_r0` 随整条已替代的R0发布协议退役。其专属lineage/promotion/receipt规则不迁到当前产品；身份、快照完整性及输出保护由现行suite反例承接，精确清单见 [第二批调查第6节](contracts-test-triage-20260920-cn.md#6-r0r1-精确退役范围待独立审阅后实施)。

## 四、验收解释

有效测试范围须在实施前审定并记录具体 node ID 的保留/合并/迁移/退役数量及理由；本表按功能归组，不能拿它当未经逐项核对的批量删除脚本。只保护已经退出功能且无当前监测价值的测试可以直接退役，不要求给每条旧测试造替代品。真实功能的关键反例、同版本数值、身份与摘要完整性必须仍有覆盖。

S4 的“全仓通过”应指审定支持范围下剩余和新增有效测试的完整执行，不是原数量恒定，也不是只跑修复子集。附旧/新 collection 差异和场景映射，当前 source/model/runtime/joint 的冻结结果对照要求不变。只有保留的文件清单需要内容摘要迁移；退役的纯历史清单无需为跨平台修复另建三套协议或旧版本读取器。

183 新全套基线由主 session 记录为 46 failed / 1481 passed / 7 skipped / 300 subtests，但运行载体是 `git archive` 展开目录。Git 工作树身份、属性、跟踪文件与修订绑定测试必须在真正 checkout 上运行；wheel/archive 的安装与离线使用测试则必须不假设 `.git` 存在。不能因为在错误载体上失败就退役有效测试，也不能将这 46 项直接等同于产品缺陷。最终结果要按运行载体和功能归因。
