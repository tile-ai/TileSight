# 数据格式与校验边界

本文描述当前代码的数据接口。数据格式集中维护，模型推导校验与报告结构校验分开。根包负责模型和报告；独立的 `runtime/` 包已实现 NCU 采集、导入、报告及联合分析。根包中旧 CUPTI v1 的未执行占位不是这条 NCU 路径。

## IR 路径与请求版本（2026-09-22）

| 数据 | 权威定义 | 当前使用规则 |
|---|---|---|
| 分析请求 | `contracts/analysis.py` | 省略 `analysis_path` 保持 v1；显式 middle/high/auto 使用 v2，不自动改写旧请求 |
| 路径策略、尝试及选择 | `contracts/analysis_path.py` | 保存所选层、原因、状态和 runtime 资格；审计耗时不进入稳定模型身份 |
| 高级 IR 来源 | `contracts/source/high_ir.py` | 独立源快照及其来源，不等同编译 capture |
| 源模型报告 | `contracts/results/source.py` | 可选路径选择记录；旧结果无该字段时仍按原格式处理 |
| manifest 编解码 | `contracts/codec/source_manifest.py` | 当前 v4 拒绝 v2 请求；新版分析/执行身份编排待完成 |

现场 `PreparedAnalysisCandidates` 由 `model/routing.py` 管理，不是可发布 manifest；只有完整路径选择后才产生对应模型结果。high 当前为 runtime `not_eligible`，不能把源层快照当作 device 编译关联。JSON、HTML、Perfetto 消费同一选择记录；CSV 路径元数据尚待补齐。

## 类型在哪里定义

所有路径均相对于 `src/tilesight_for_tilelang/`。旧模块继续引用同一对象，不另行复制定义。

| 数据 | 当前权威位置 | 旧引用入口 |
|---|---|---|
| 诊断、来源、旧编译入口的基础记录 | `contracts/core.py` | `models.py` |
| 语义表达式、操作、访问与区域事实 | `contracts/schema/semantic.py` | `vnext_schema.py` |
| phase、依赖、carry、pipeline 与派生证据 | `contracts/schema/graph.py` | `vnext_schema.py` |
| 编译后物理证据与约束 | `contracts/schema/physical.py` | `vnext_schema.py` |
| bundle、版本及校验结果 | `contracts/schema/bundle.py`、`common.py` | `vnext_schema.py` |
| Work、拓扑、请求、就绪状态、校准数据 | `contracts/work/` | `lowering/contracts.py` |
| transfer 数据与纯转换属性 | `contracts/work/transfer.py` | `lowering/transfer_contracts.py` |
| source 分区、区域、实例、同步、数量与工作量结果 | `contracts/source/` | 对应 `source_*.py`、`branch_partition.py` |
| 模型及内存报告、操作和内存成本证据 | `contracts/results/` | `public_contracts.py`、backend 的相应证据类 |
| cache配置/架构/策略输入与流量证据 | `contracts/cache/` | `lowering/cache.py` |
| cache共同参数与遍历身份 | `contracts/cache/shared.py` | 内部 Snapshot 与公开旧报告复用共同字段 |
| 周期时间估计 | `contracts/results/timing.py` | `contracts/results/profile.py`、`public_contracts.py` |
| native/periodic/composite/有限调度的纯证据 | `contracts/results/{native,periodic,composite,finite_pipeline}.py` | 相应backend模块 |
| 表格、时间线与报告视图记录 | `contracts/report.py` | `report_view.py` |
| source完整结果字段及原有结构校验 | `contracts/results/source.py` | `source_profile.py`、`source_report_view.py` |
| 编译结果结构与数值校验 | `contracts/results/validation.py` | 严格入口仍在 `report_validation.py` |
| 语义映射、descriptor、guard和注册快照格式 | `contracts/semantics/` | `semantic_callees.py`、`call_semantics.py`、`semantic_handler_registry.py` |
| 入口尝试和编译kernel身份 | `contracts/identity/` | `coverage_contracts.py` |
| 单kernel workload v2/v3、prediction、measurement身份 | `contracts/identity/workload.py` | `tools/tileops_cupti_validation.py` |
| RuntimeRequest/RuntimeResult及原CUPTI统计字段 | `contracts/runtime/` | CUPTI统计旧工具入口引用同一类型；请求/结果为新独立版本 |
| 既有模型/CUPTI比较结果 | `contracts/comparison.py` | `tools/tileops_cupti_validation.py` |
| JSON 规范化、摘要、序列化和类型标签 | `contracts/codec/` | 原 `contracts.py`、`serialization.py`、`vnext_codec.py` |

独立 NCU 包的请求、观测和联合反馈格式在
`runtime/src/tilesight_tilelang_runtime/contracts.py`，指标定义在同目录 `metrics.py`。
它们不与旧 CUPTI v1 共用一个格式版本，也不将 NCU 时间填写为 CUPTI 实测。

## 当前缓存证据与旧报告的边界

正式模型使用 `MemoryHierarchyEvidence`；其 `CacheTraversalSnapshot` 保存遍历方式及
`coordinate_bindings`，完整内容参与内部证据摘要。报告不能自行省略这些事实。

已支持的旧 `CacheHierarchyReport` 只保留离线读取。它的 v1 格式没有坐标绑定字段；
`contracts/cache/legacy.py::legacy_cache_evidence_payload` 集中管理其字段别名和摘要投影。
非空坐标不能转换为这个旧格式，解码也不接受未声明的新字段。当前模型报告不经过此转换。
因此不要把内部证据的摘要直接填入旧报告，也不要为了读取旧报告恢复旧模型或定标路径。

`CacheTraversal` 只定义双方共有的遍历身份；当前内部类型在此基础上增加坐标。
模型参数共同字段由 `CacheModelAssumptionFields` 定义。两侧各自必要的合法值检查仍在各自入口执行，
不因为共享字段就缩小旧报告已支持的来源值范围。

## 摘要与换行

`content_digest` 对解析后的规范 JSON 内容计算摘要。JSON 缩进、对象字段书写顺序、LF/CRLF
换行不会改变它；数组顺序、字段值、字符串内部换行仍然有意义。
因此读取报告时先解析和校验 JSON，再校验内容摘要，不对格式化报告的文件字节算另一个“内容摘要”。

`byte_digest` 保持原始字节校验，`text_digest` 保持既有源码/身份用途的文本校验。
本次整理不改变二进制产物或源码身份算法，也不为已退役的历史清单新增摘要协议。

`SourceDAG`、`SourceTileSightProfile` 以及带有 `_timings` 等现场对象的 TileSight projection 仍是模型侧对象；它们不是可跨进程传递的数据合同。传递或保存时使用已有的 `payload()`，不要序列化其中的 TVM、TileSight 对象。旧编译接口数据与 vNext 数据是历史上不同的格式，不能只因为类名相同而混用。

同理，`CacheProjectionRequest`包含模型索引/完整性行为，`CacheProjectionResult`持有实际cache problem；`PeriodicLoopScheduleEvidence`、`FiniteOrderResult`、`CompositeLatencyEvidence`中也仍有私有现场对象。它们的名称虽含Evidence/Result，但完整Python对象仍由model拥有，不能越过上述序列化边界。纯cache参数和可传递证据记录的字段只在contracts定义。

## 两层校验

`contracts/schema/validation.py` 只验证数据自身能够判断的条件，例如类型、引用、唯一性与数值。它只依赖标准库及其他 contracts 模块，不导入 model、report、TileLang、TVM 或 TileSight。

`model/validation/` 负责必须重新使用模型推导器检查的后置条件：给定事实能否产生对应的 phase、依赖和派生证据。数据层不会为了证明模型结论而反向调用模型。

严格 bundle 读写入口是：

```python
from tilesight_for_tilelang.model.codec import (
    decode_analysis_plan_bundle,
    encode_analysis_plan_bundle,
)

bundle = decode_analysis_plan_bundle(payload)  # 默认完整模型校验
payload = encode_analysis_plan_bundle(bundle)  # 写出前也完整校验
```

旧 `tilesight_for_tilelang.vnext_codec` 导出的是同一函数。`decode_analysis_plan_bundle(payload, validate=False)` 保留原行为：只跳过最终的完整模型后置条件，不绕过 dataclass 自身校验。`contracts.codec.vnext` 中 `_encode`、`_decode`、`_type_registry` 是底层内部工具，不是替代上述严格入口的公共 API。

## 工作量次数与归属

`contracts/work/` 中的 `WorkDomainOwnership` 与 `MultiplicityLedger` 分别保存解释器归属和报告账本；`contracts/source/work.py` 保存正式 `SourceWorkProjection`。格式不另起一套。

两种视图由 `model/work/accounting.py::source_axis_accounting` 的同一规则产生。`project_source_work` 返回前执行 `validate_source_work_accounting`，对照同次绑定的源 domain、执行因子、launch 轴和源 phase 归属，并核对实际 Work 数量。普通 Work 内折叠和循环外置计数都允许，但同一倍率不能同时由两处消费。未知量保留原状态，不填零。

旧 `build_work_multiplicity` / `validate_work_multiplicity` 已经批准删除，不再公开导出。现有 Work 解释器仍保留。退出与测试迁移见[工作量账本验证](validation/work-accounting-unification-20260920-cn.md)。

## 操作内表达式复用

`contracts/work/expressions.py`唯一声明`ComputeExpressionGraph`，保存操作ID、表达式出现位置到代表节点的映射和策略版本。构建逻辑在`model/work/expressions.py`，旧`compute_expression_graph`模块仅作兼容引用。它是从语义事实派生的工作量视图，不重写语义树；提交到Work中的复用策略与映射继续使用既有的证据字段，不新增第二套bundle编解码格式。

## 修改与扩展

Typed copy 的有效访问证据集中定义在 `contracts/work/valid_region.py` 的 `CopyValidRegion` 中，由 `AccessProjectionSet.valid_regions` 保存。它关联 access、operation、buffer、region 与地址表达式，区分 requested/valid/used 字节数。基础单位为单次 copy，`multiplier` 是 Work 内部倍率，实际载荷为 `used_bytes * multiplier`；grid 等外部重复不在此重复计数。

`access.status=complete` 表示有可用的计数字节，而非保证边界精确。有效交集未证明时 `valid_bytes=None`、`status=approximate`，保留 requested 字节；对应 WorkEvidence 同样为 approximate，正式 memory assumptions 会携带该解释。记录可以通过 `asdict` 写出 JSON，再按 `CopyValidRegion(**record)` 读回；它不是 semantic bundle 的新节点，不增加第二条抽图路径。

`MemoryAccessDisposition.zero_valid_region` 表示该访问没有有效 global 载荷，但操作和其他访问仍存在；`cache_status=no_global_service` 表示无需 global cache 建模，不能解读为整个 phase 没有计算或 shared 服务。

报告结构入口 `contracts.results.validation.require_structural_report_payload` / `require_structural_report` 不解码模型图。`model.validation.profile.require_valid_report_payload` / `require_valid_report` 保留严格解码及原有错误顺序。两者共用字段规则，不互相回调。历史 `public_contracts` 命名空间在 `contracts.results.legacy` 中统一维护；旧模块只是同模块引用，不再定义第二份类型或格式。详见[报告指南](reporting.md)。

1. 在对应 contracts 子域修改唯一类型定义，不在调用者、报告或工具中复制一套字段。
2. 新数据条件放在纯结构校验层；需要运行 projector 才能证明的条件放在 `model/validation/`。
3. 涉及 tagged JSON 的新类型应更新 `contracts/codec/vnext.py` 的类型登记，并检查版本、摘要、读写兼容性。注册的是数据类型，不是语义处理器。
4. 补充旧新引用为同一对象、冷导入边界、读写及输出差异测试。不要重录冻结 fixture 来掩盖数值或格式变化。

语义callee映射、上下文与处理器注册已分别迁到 `model/semantics/catalog/`、`resolution.py` 和 `registry.py`；格式定义在 `contracts/semantics/`。详见[语义映射指南](semantic-mapping.md)。JSON类型registry不是语义handler registry。

旧CUPTI请求和结果合同使用独立版本，不能伪装成source-profile/v1；纯数据payload及关联规则见[runtime兼容指南](runtime.md)。既有workload v2/v3身份摘要和CUPTI统计字段保持原样。实际NCU执行、观测导入及联合分析使用独立的[runtime包](../runtime/README.md)，不通过旧CUPTI占位执行器。
