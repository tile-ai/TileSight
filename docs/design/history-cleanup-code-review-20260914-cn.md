# 历史路径清理：独立代码审阅

日期：2026-09-14。冻结基线：`5fe53208f260e3da1734a34519745f552832474b`。

审阅目录：`tilesight-for-tilelang-legacy-cleanup-20260914`；仅修改本审阅记录，不修改实现。

## 最终结论

**CODE PASS：本轮历史路径清理通过独立审阅。** 首轮发现的退出闭包遗漏已经修复并复查；现行 source 模型、官方 TileSight 成本与 cache 路径、报告及 runtime 数据合同没有发现本轮引入的行为退化。

这不是“所有既有测试全绿”或重新完成全仓精度验收的声明。未修改冻结基线中已有的失败断言和模型规则；相关问题明确列在[实现与验证报告](../validation/history-cleanup-20260914-cn.md)。是否 commit、合并或 push 仍由主会话与用户决定。

## 已确认保持的边界

- `model/frontend/semantic.py` 中 `_as_primfunc`、`_snapshot_and_census`、`analyze_semantic_primfunc_vnext` 的 AST 与冻结基线 `model/bundle_api.py` 对应函数完全相同。
- 现行 `model/backends/tilesight`、`model/graph`、`model/queries`、`model/values`、`model/work` 没有实现差异。因此本轮未修改官方成本、cache、Timing、DAG、驻留与完整时间组合公式。
- 既有 `contracts`、`report`、`runtime` 文件没有实现差异。新增 `contracts/architecture.py` 只承接原 `PhysicalArchLimits` 类型。
- `gpu_registry.py` 保留资源上限，移除无现行调用者的旧自测包 ID、1500 MHz 与 locked 默认元数据；没有修改 source 驻留计算。
- 旧公开编译 API 和 CLI 真正退出，没有以原名称静默转发到语义不同的新 API；source CLI 的原子 JSON 写入改为直接导入既有报告实现。
- catalog 删除了退出的物理执行器注册，保留现行语义处理器、查询与纯数据合同。动态 codec 所需类型未被整体删除。
- TileOps 桥接保留 `Op.get_or_build_kernel` 归属和真实 `Kernel.__call__` 捕获；通过当前 worker 安装的 callback 分派，不再自动调用旧 compiled profile。

## 首轮发现与修正复核

| 编号 | 首轮问题 | 最终复核 |
|---|---|---|
| R1 | 四个旧 TileOps reproducer 仍导入并调用已删除的 `profile_tilelang_kernel` | 已退出旧主程序。两组共享 `_make_case`、`_specialization` 迁入 semantic fixture；四个函数 AST 与冻结版本逐项相同，semantic gate 只调整导入。关闭 |
| R2 | `model/lowering/capability.py::finalize_result_decision` 仍调用已删除的 `project_official_artifact`，成功分支带 live artifact 时产生 `NameError` | finalizer 及其导出一并退出，数据类型保留，没有恢复旧执行器。F821 复查不再报告该错误。关闭 |
| R3 | `rebuild_work_cost_profile.py`、`model_tileops_h200_prefill_dual_wg_dag.py` 仍保留自测 pack 重建和自测 phase 成本路径 | 历史自测分析及相应专属链路已退役；直接调用上游 TileSight 的官方接口对照保留，没有按 `legacy_calibrated` 名称误删。关闭 |
| R4 | experiments 导航仍推荐已删除拟合器和 calibration pack 发布；validation 导航把历史自测记录列为支撑当前模型的首要材料 | 两份导航已重写为现行 source 分析、真实存活工具和明确的历史恢复说明。关闭 |

此外，引用更早已不存在的 `api.analyze_primfunc` 的旧 fixture producer `capture_vnext_phase0_gemm_fixture.py` 已退出。

## 已独立核查的验证

- `python -m pytest -q tests/test_history_cleanup.py --tb=short`：12 passed，0.54 秒。覆盖 source 导出、旧入口不再可导入、catalog 闭包、桥接安装/实际分派/恢复。
- 初轮 wheel 之后源码又有修正，因此未将初轮产物当作最终交付。最终重新读取 `C:/Users/AG/history-cleanup-wheel-final/m6-3m3m2crc/result.json`：构建和全新 venv 安装通过，5 份 HTML、51 份 CSV 的冻结摘要再次通过，旧校准包数量为 0，source CLI 与两项错误输出通过；测试没有借用原 checkout 或后端依赖。
- 独立计算最终 wheel SHA256 为 `f0a2412daf07e227fab1c4192c34a3ed36e330fc37f606eeb114204d096a78d8`，与记录一致；逐项读取 wheel 中的包内 Python 文件，与当前 `src` 字节比较，无差异。
- [删除清单](history-cleanup-removal-manifest.json) 中 322 个文件与实际 `git diff --diff-filter=D` 的文件集合完全一致。混合测试列出了退出方法和功能归属，共享 builder、现行 source/cache/codec/报告保障保留。
- 阅读最终差异工具 `tools/refactor/check_history_cleanup_payloads.py`：递归精确比较，不设数值容差，也不通配忽略 cost/cache/Timing 或 evidence。允许差异列为具体来源路径、stable ID 和由这些身份传播的指定摘要。
- 独立只读 101 的 `history-cleanup-UKmDu6Kb/payload-comparison.json`：27 份 JSON 全部无未允许差异；另外直接核对 core、reads、lerp 三组新旧目录的文件名集合，均完全一致，没有通过漏掉某份结果取得通过。未重新执行模型。
- 最新 preprocess 的 Work/compute/memory/streaming 逐字段对照、71 项真实 TIR 合同测试和最终 36 项本地定向测试结果见实现报告。此处没有重复这些运行，也不把 source-only 重放描述为 CUPTI 测量。
- 扫描保留 Python 的直接 import、相对 import 和部分动态字符串引用。源包残余的旧模块名称主要是防止重新引入历史路径的静态检查目标，并非执行调用；R1、R2 是另行识别出的真实悬挂。
- 轻量 `python -m ruff check src tools experiments --select F821,F822` 辅助发现 R2。其余 lazy facade 的 F822 和既有报告类型的 F821 不作为本轮新退化；没有用这次清理顺便修改现行报告合同。

审阅者没有重跑全仓测试、远端建模、CUPTI 或 NCU。已知基线失败没有被本次审阅转述为全部测试通过。

## 非阻断事项

差异工具最初按 candidate 目录枚举 JSON；本轮除独立核对新旧文件集合外，实施者已补入三个目录非空且文件集合相等的显式检查。已阅读复核，不存在漏掉结果文件仍通过的该项风险；没有因此重跑模型。

旧报告 `PeriodicEstimate` 引用、既有测试/上游 pin 失配等不是此次重构引入；没有在删除历史路径时顺带更改这些合同。后续修复应单独提交。原开发目录未提交的工具变动未进入冻结 clone，合并前仍需分别评估。
