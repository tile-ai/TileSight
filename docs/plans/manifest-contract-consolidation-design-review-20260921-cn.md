# Manifest 中央合同：独立设计审阅

日期：2026-09-21。基线 `fe5630959b1709dcad626c25d211b08c81f2b731`。审阅对象：[方案 v0.1 → v0.2](manifest-contract-consolidation-plan-20260921-cn.md)。本轮只读源码并撰写本审阅，不修改产品，不运行模型、远端 CPU 昂贵 gate、GPU 或 NVCC，不 commit/push。

## 当前结论

**限定 DESIGN PASS（v0.2）**。首轮 MR-1 至 MR-4 已在计划中闭合；下文保留原意见及末尾复核说明。根包纯合同作为 runtime 普通发行依赖，是本轮约束下合理的最小共享方式。通过仅表示可以依此实施，不表示代码或验证已经完成。没有要求第三包、通用 artifact 平台、sandbox、Program/analyze 或成本模型重构。

## 已实读证据与职责判断

已读根包/runtime 的 pyproject、根包及 contracts 的惰性导入边界、model/api 与输入 registry、runtime joint/source_identity/contracts/cli/report/comparison，driver 与 NCU 编排中的 manifest/input_specs 使用，以及 canonical codec 和冷导入/旧身份测试。

目前 `joint.prepare_manifest` 确实拼 SimpleNamespace profile；make_manifest 自行维护 source identity、配置、launch/index，而模型已有唯一 prepared。`source_identity.identity_view` 的 V3 采用排除两个字段后的全对象比较，既把 raw entry/path 和 option_sources 纳入身份，又把完整产物与 workload 相等混在同一结构。`tools/run_ncu_source_case.py` 仍把 entry.factory_args 交给 input_specs，证明本次输入分工调整有实际调用者依据，不是抽象重构。

AnalysisRequest 作为纯不可变请求、PreparedAnalysis 作为携带同次活 capture 的模型对象、RuntimeRecord 作为可持久化关联快照，职责划分成立。manifest 只投影 verified prepared，旧 API 薄转发，不再造 profile 或重建入口；解码不产生 trusted prepared，这些边界应在实现中保持。中央 schema/codec 可以校验内容一致性，不是对任意恶意进程的签名认证；无需在本轮扩展为安全系统。

## 包装选择

接受“runtime 普通依赖根发行包，但仅冷导入纯 contracts”的方向。根 pyproject 当前没有 TileLang/TVM/TileSight 硬依赖，根 `__init__` 使用 `__getattr__` 惰性加载，contracts 目前仅依赖标准库/其他 contracts。已有 AST 与冷导入测试可继续约束该方向。

在禁止复制 schema、禁止新建第三包的前提下，这比动态寻找可选根包、缺包时维护另一套身份逻辑更小。需要明确包装变化：独立 NCU 不再表示“无需安装根发行包”，而是“不加载/运行模型与可选编译器”。将整个根 wheel 安装进环境会带来磁盘上的 model 源码，但不等于加载其重依赖；不应为避免源码存在而再拆一套包。

### MR-1：发行版本与真实 wheel 安装门槛（实施前闭合）

当前两包版本均为 0.3.0，runtime 仅 joint extra 要求 `tilesight-for-tilelang==0.3.0`。如果原样移动该依赖，新 runtime 可能遇到已安装、满足同版本约束但没有 V4 合同模块的旧根 wheel。计划须明确新的兼容版本约束或受支持的能力失败策略；不能只在 metadata 看见 dependency 字符串就认为部署正确。

最小验收是构建两只候选 wheel，在不含 TileLang/TVM/torch/模型 checkout 的干净临时环境用本地 wheel 安装，冷导入纯合同、runtime CLI/report；验证依赖解析取得包含 V4 的根包，并覆盖旧根版本不被误当兼容。构建/安装测试不需要执行模型或 GPU。

### MR-2：中央合同与 NCU 指标验证的依赖方向（实施前闭合）

方案一方面将 RuntimeRecord 的 observation 关联校验放进根 contracts，另一方面保留 runtime 指标目录。需明确：根 owner 只校验版本、结构、完整摘要、身份和显式的通用字段；runtime owner 使用自己的 metrics/validate_observation 完成 NCU 指标语义及观测选择，调用纯合同结果，不允许根 contracts 反向 import runtime.metrics。否则普通 runtime→root 依赖会产生反向包依赖，与现有 contracts 冷导入规则矛盾。

## 身份与输入细节

### MR-3：V4 最小 wire 白名单与 digest 边界（实施前闭合）

方案列出的身份类别正确，但应补一张最小规范字段表，明确 request/snapshot/runtime record 中哪些字段唯一存放、哪些进入 workload identity，至少包括选中 kernel/launch、五份完整 IR hashes、effective compiler identity、已绑定外部参数/shape/值、grid/block/cluster、sm_count、shared/mechanism/fallback 事实及模型 revision/architecture。

特别要区分三个相等关系：同进程 canonical request 的严格复用检查、跨进程 workload identity 相等、完整 manifest/receipt artifact digest。原路径/声明 provenance/index 可以只在第三者里，但 source、输入、有效配置、fallback 的实际语义不能因白名单疏漏丢掉。effective 配置与 option_sources 分开不表示可以忽略 IR 改变：若改变来源同时改变完整 IR hash，仍须拒绝，不能为通过 provenance 正例删属性或放松 IR 比较。

V1/V2/V3 只读解码与同版本报告比较应保留各自原语义，不能在读旧记录时追加字段重算为 V4；新 joint 强制 V4。未知/多余字段拒绝规则应按版本应用，不把新的 V4 必需字段反向强加给历史记录。原始 JSON decoder 必须在解析时拒绝重复 key，而不是 dict 建好后才检查。

### MR-4：driver ABI 能力不随整理隐式扩大（限定补充）

现有 input_specs 明确拒绝非 buffer 参数，独立 driver 的显式 tensor 初始化只支持 uniform_tensor。改从 prepared 的有效外部绑定与 ABI 获取尺寸/值是必要修复，但不能据此宣称支持任意 scalar ABI、live 参数或任意 tensor 内容。本轮应保留各 driver 已有能力边界，并使用 source ABI parameter_index/shape identity，不能仅靠名称或完整 factory_args 推断实际参数。

新增 scalar_parameters 请求可用于模型外部参数解析，不等于所有 runtime driver 都自动支持 scalar 实参。最低反例：factory-only 同名值不能成为 driver 参数；唯一注册的真实外部值能参与 shape 解析；不同来源同一 identity 冲突拒绝；重复显示名不覆盖 parameter_index；内部轴不被赋值。原 parameter parser 与 R2a 不应为迁移而放宽。

## 验收范围意见

同意先设计、再中央纯合同与请求测试、再接 prepared/manifest/driver/legacy 消费者、再定向与四代表真实重验、最后全套与独立代码审阅的顺序。四代表必须产生本轮新结果，并核对完整逻辑 Work/profile 和 latency，不能借用上一轮产物；本地 skips 与远端真实 CPU 路径分别记录。已知提前编译/GPU 查询 builder 不在本轮重复执行，真实 runtime/joint 无新观测时明确未验收。

后续只需核实以上意见的计划闭合情况及实现直接涉及的边界，不要求重新讨论此前已确定的 device fallback、1024 模型 margin、R2a 或增加其他平台设计。

## v0.2 复核与意见关闭

已完整重读 v0.2，确认尚无产品修改，四项意见按有限范围关闭：

- **MR-1 关闭。** 两包及 __version__ 同步到本地 0.4.0，runtime 精确要求根包 0.4.0，保留 joint extra 名称兼容但不继续引用旧版本，不发布。计划新增真实双 wheel 构建、全新临时 venv 离线安装、pip check、版本和 cold import 验证；旧 0.3.0 不满足依赖。此决定不引入 TileLang/TVM/TileSight 硬依赖。
- **MR-2 关闭。** 明确根 RuntimeRecord 仅拥有严格结构/摘要/身份；runtime 先检查 NCU metric 注册和数值合法性，再关联并选择输入。根 contracts 不反向 import runtime.metrics/model；已有 contracts 仅标准库/合同依赖规则继续有效。
- **MR-3 关闭。** 新增 V4 顶层必需字段和 identity 白名单，包含 sm_count、source selection、五 IR hashes、有效配置、已绑定输入、执行事实与模型环境；analysis_request 不另存第二份 raw entry。要求 request 的构造/专门化摘要、selection 与身份互相一致，完整产物摘要覆盖 provenance/index，严格 canonical JSON 区分 bool/int 和序列顺序。实施时冗余的 device_kernel/selection 等字段只从同一投影派生并校验一致，不新增第二套计算。有效配置来源不同但 IR 真正改变时，完整 IR hash 仍使 workload 不同。
- **MR-4 关闭。** 明确通用 source driver 保持 buffer ABI + uniform_tensor，scalar ABI 在编译前拒绝；新增 scalar_parameters 只扩充显式请求/尺寸解析，不自动扩大 runtime 执行能力。factory-only 值与真实外部身份的反例纳入验收。

设计已充分明确本轮直接涉及的职责、版本与身份边界，可进入实施。后续代码审阅仍需验证中央 owner/codec 是否真唯一、全部公共调用者是否委托、旧记录只读与 V4-only joint 是否实际落实，以及请求不可变/输入完整性、无重复 prepare、四代表新结果、全套与远端定向证据。真实 GPU/runtime/joint 缺证据时继续明确未验收，不把本 DESIGN PASS 升级为 CODE 或 END-TO-END PASS。

实施前另明确：bound_inputs 的 workload 身份包括有效值与外部 parameter/shape identity，不包括“经 factory 兼容投影还是显式 scalar_parameters”这种声明渠道；后者放在 `provenance.binding_sources`，受完整产物摘要保护。它不同于实际 device/middle fallback 来源，fallback 仍进入 workload 身份。同进程 prepared 复用继续比较完整 canonical request；不能用跨进程 workload 相等绕过当前请求改变的拒绝。该澄清符合职责分离，DESIGN PASS 不变；应补同有效输入不同声明渠道的身份正例与同进程复用拒绝反例。
