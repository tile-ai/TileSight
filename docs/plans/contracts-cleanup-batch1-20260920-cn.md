# 第一批清理：精确退出范围与验收

状态：已实施并通过独立代码审阅。基线95d0ab3；不撤销已公开的旧报告读取。定向验证44项通过、4个子用例通过；不代表全仓最终验收。

## 删除与保留清单

1. 删除 `src/tilesight_for_tilelang/numeric_progress.py`。两个 progress 类型在产品、工具、测试中没有调用，无现行交付功能。
2. 删除 `tools/tileops_scan_pytest_plugin.py` 中无生产调用的 `_numeric_summary`、`_renderer_probe`；只清其专属无用导入。随 `_renderer_probe` 退役 `tests/test_report_renderers.py::ReportRendererTest::test_tileops_probe_exercises_both_product_renderers` 及专属 import（审阅发现它仍有这一旧测试调用，纠正“仅定义”说法）。保留同文件公开 renderer 测试、插件和实际 source hook。
3. 删除 `contracts/core.py` 尾部的影子 `AdapterProfileReport`，不替换成另一个签名不同的 alias。保留公开 `contracts/results/profile.py:AdapterProfileReport` 和根包/public_contracts 对它的导出。
4. 退役 `test_user_entry_contracts.py` 的 `test_overall_status_is_derived_from_requested_stages`、`test_report_contract_is_json_serializable`，仅监测上述影子类。正式 source 状态/JSON、公开旧报告编码测试不变；同文件其余4项不变。
5. 将 `Phase0FixtureManifestTest.test_manifest_paths_and_digests_are_immutable` 拆为当前 bundle codec 正负例测试和版本拒绝参数测试。退役仅要求历史 TIR/CUDA/四个未跟踪 artifacts 文件存在且 raw hash 固定的检查，不删除仍有其他测试消费者的源码 fixture。
6. 删除 `tests/fixtures/vnext-phase0/manifest.json`（只服务上述混合历史清单检查），以该目录 README 明确当前正负例用途；保留所有当前语义正负例，facts_digest 篡改检查与所有预期诊断不减。
7. 删除只用于统一 schema 拒绝的12份完整 JSON：`vnext-invalid-previous-schema-1.23.json`，`vnext-invalid-immediate-previous-schema-1.24.json` 至 `...1.34.json`。改用当前有效 payload 的 schema_version 参数变异（旧版本、未知未来版本），验证显式 SCHEMA_MISMATCH；保留1.22文件，因为它还验证另一种 semantic schema mismatch 诊断。
8. 修改 `tests/generate_vnext_phase0_serialized_fixtures.py`，不再生成已删除的12份快照；保留10份有效/不同语义负例的原生成逻辑。更新该fixture目录现行说明，不改写历史审计文档中的历史事实。

## 不在第一批删除的对象

保留的10份 bundle 样例另经审阅作受控刷新：schema 1.35 更新至1.36（故意非法的1.22例外）、
新增空 variable_definitions、空 definition_id，以及相应派生摘要。逐字段复核未改变操作、工作量或依赖；
版本拒绝测试通过 replace 后重新编码生成自洽摘要，避免先被摘要错误遮住版本诊断。

- `contracts/cache` 正式内部缓存证据、source/model/runtime/joint、当前 JSON/HTML/CSV/Perfetto。
- 公开旧报告类型、facade、旧读取/解码测试（按最小v1冻结，不自动建设v2）；旧CUPTI v1/not_run承诺暂不撤销。
- R0/R1工具及有效身份/丢行/完整性测试：另作工具消费者决策，不因raw hash失败直接删。
- catalog 当前handler/投影声明的检查；目前失配要改为当前权威目标识别，不删除required IDs。
- 四份历史产物文件本身不在仓库、无可删内容；只移除它们作为当前测试前提。

## 验收

- 删除前全仓消费者搜索，删除后无活跃引用；旧影子类型不得在根包公开面被误当现行类型。
- 当前 codec 所有诊断负例、有效 decode、facts_digest 篡改、版本拒绝仍执行；测试数量变化列明，不按失败状态挑选删除。
- user-entry、semantic/schema、公开旧报告、source report、工具桥接、history-cleanup 边界定向回归；尚未修复的旧缺陷单列，不声称全套通过。
- 本批不改变算法或生产数值，后续S1–S4仍需完整验证与独立最终审阅。

## 对原计划的收窄

已明确无监测价值的历史清单直接退役，不为它增加文件摘要版本兼容。后续保留的报告/工具需要换行兼容时仍使用集中化内容摘要；原始二进制摘要不变。旧公开缓存读取维持现有v1字段及摘要链，内部新字段不自动传播到已冻结旧wire格式；真正共享字段和校验应统一，语义不同的扩展留在各自类型。无需为了修合成fixture升级公开格式。
