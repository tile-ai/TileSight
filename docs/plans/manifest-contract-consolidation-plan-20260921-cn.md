# Manifest 中央合同与单一准备入口整理

日期：2026-09-21；版本 v0.2（独立 DESIGN PASS；实施复审补齐有效输入投影细节）；基线 `fe5630959b1709dcad626c25d211b08c81f2b731`。该基线已由主会话提交并推送；本轮不再提交/push。开始时工作树干净，仓库及已查上级目录无 AGENTS.md。

## 1. 范围与已核对现状

不是重写模型，也不是通用 artifact 平台。本轮只整理 source analysis request、prepared analysis 的序列化快照以及 runtime record 的合同、身份与调用关系。保留新 paired IR/device 主路径、逐字段 middle fallback、R2a、旧 DAG/model_native、所有逻辑 bundle/Work/依赖/报告结果；不做 Program/analyze 迁移、copy 来源、同步补全、缓存平台、GPU/NCU 全仓重采或 Python sandbox。

已读调用者：`model/api.py`、`frontend/capture.py`、runtime `joint/source_identity/associate/contracts/cli/report/comparison`，以及 `tools/run_ncu_source_case.py`、`tools/capture/{source_driver_contract,validate_ncu_joint}.py`、`tools/tileops_cases/ncu.py`。当前：

- api 的 `PreparedSourceAnalysis` 已保存一次准备结果；但 `file_request_identity` 手工复制参数，`file_request_json` 与 entry 分别维护。
- `joint.prepare_manifest` 再拼 SimpleNamespace profile，`make_manifest/context` 持有身份/维度/逻辑索引生成规则。manifest 虽已不重复 lowering，职责仍夹在 joint 编排中。
- V3 `identity_view` 除两个字段外整份比较，把 raw entry 的路径/安装位置及 compile option 来源说明也纳入跨进程身份；有效参数与解释性证据没有独立合同。
- runtime source_identity 是纯函数但版本/字段/receipt 校验散落，driver 工具另取 factory_args 作为 IR 输入，容易再次混淆 Python 构造值与真实外部 scalar/shape。
- 根包已有纯 `contracts/core`、`contracts/codec/json`、`contracts/identity`；它们不加载 TileLang/model。runtime 是独立发行包，joint 是可选根包依赖；需要明确共享合同的包装边界。

## 2. 三个职责及唯一所有者

| 对象 | 所有者 | 内容 | 不负责 |
| --- | --- | --- | --- |
| AnalysisRequest | 根包 `contracts/analysis.py` | 不可变 JSON 请求：entry 选择、factory/specialization、显式 IR 外部输入、compile overrides；规范化后只存一份 | import/factory、编译配置合并、求 Work、持有 live tensor |
| PreparedAnalysis | model 层（独立 preparation 模块；旧 PreparedSourceAnalysis 保留同类别名） | canonical request、同次 capture、原/准备后 SourceDAG、binding/value analysis、有效外部参数、输入来源和进程内校验 | 跨进程复活 TVM 对象、用序列化 trusted 标志跳过证据 |
| RuntimeRecord | 根包纯 `contracts/runtime/source.py` | manifest/driver receipt/observation 的显式关联；既有 NCU v2 payload 保持；分别保存完整产物摘要和 workload identity | prepare/build/merge 配置、推导 measured Phase、改变成本 |

同一根包纯模块集中定义 version、必需字段、严格 JSON/摘要/维度验证和身份投影；对应 `contracts/codec/source_manifest.py` 唯一编解码。`runtime/source_identity.py` 退为兼容转发，不维护第二份 V4 字段列表或算法。既有 NCU 指标目录、指标检查和采集策略仍属于 runtime，不借此搬迁整个 runtime 平台。

根包目前无硬依赖 TileLang/TVM/TileSight。拟将 runtime 对根包的依赖改为**纯合同共享所需的普通发行依赖**，仍只导入 contracts；model/joint 继续惰性加载。这样同一合同文件不复制进两只 wheel，也不创建第三个包。独立 NCU 的语义边界是无需模型/编译器运行时，不再是无需安装纯合同所在的发行包。此包装变化须在设计审阅明确确认，并增加 cold import / wheel metadata 测试；不引入模型重依赖。

两包当前同为 0.3.0，不能只增加旧 `==0.3.0` 依赖而让旧安装误满足。本轮将两包 pyproject 与 __version__ 同步到 0.4.0，runtime 明确依赖 `tilesight-for-tilelang==0.4.0`；保留 joint extra 名称作兼容（不再另列旧版本）。不发布包。测试实际构建两只 wheel，在全新临时 venv 离线安装并验证版本/合同可导入、pip check 与无模型/编译器冷导入；不只断言 metadata 文本。旧 wheel 0.3.0 不能满足新 runtime 依赖。

RuntimeRecord 的中央验证只认识严格 JSON 结构、version、嵌入 manifest/receipt 与其摘要/身份；不反向 import runtime.metrics 或 model。NCU metric 注册、数值合法性和是否可应用仍由 runtime/contracts + associate 先验证，再构造关联记录和选择模型输入；源合同不包办指标含义。

## 3. 单一路径与兼容入口

`prepare_source_file` 规范化成 AnalysisRequest 后交给唯一 `prepare_analysis`；后者沿现有 resolver → paired capture → build_source_dag → value binding → device context 流程一次执行。原 PrimFunc API 保留同一实现主体，用 kind=primfunc 的请求描述，不序列化 PrimFunc 本身；runtime manifest 仅支持有可复入 file entry 的 prepared，裸 PrimFunc 明确拒绝 runtime 复入，不猜 factory。

`profile_prepared_source`、examples/API/CLI/tools 继续消费同一 PreparedAnalysis。manifest 生产接口只接 verified prepared + 明确模型环境标识，不能接受原始 entry 然后自己解析/建树。旧 `prepare_manifest(entry, prepared=None)` 可保留薄兼容入口：无 prepared 时调用公共 prepare 一次，有 prepared 时比较 canonical request，随后只做投影；不拼伪 profile。`make_manifest(profile, entry)` 也只委托 prepared 投影。

模型拥有把 verified prepared 转为纯快照的函数，负责一次逻辑索引投影；codec 只接受该快照，校验、编码、解码。runtime joint 的 baseline 与观测覆盖使用同一 prepared；没有为了 manifest 再 resolve/build/lower。driver 新进程可以重新准备并精确匹配，但不能假装沿用前一进程的活对象。

进程对象可保留完整原树/准备树、normalization、quantity_context、execution_region_plan；本轮不因 manifest 只需要部分字段而裁剪 profile/bundle。逻辑索引只用于报告展示，不能当跨进程 phase ID 对齐。

## 4. 输入分工与冲突

1. factory_args/specialization：Python 构造/专门化输入，完整保留身份，不能直接赋值所有同名 IR 内部轴。
2. IR 外部参数：以现有 external_scalar_registry 的 parameter_index 或 shape(parameter_index,dimension) 为准；增加明确 scalar_parameters（file API）入口，旧 PrimFunc model_parameters 仍作外部参数请求。过渡性 factory→外部参数投影只允许注册表中唯一外部标识，并保存这一来源，不做 m/n/k 名字特例；没有对应外部标识的 factory 值仍仅构造输入。
3. input_values/runtime_arguments：tensor 元数据、明确值描述及 live 输入，继续交既有绑定/值分析器。prepared 保存实际解析的参数/shape及来源；多个来源对同一外部标识冲突拒绝，内部轴/外部名称歧义仍拒绝。必需 Work/结构未解仍失败。

drivers 从 prepared 的有效外部绑定与 buffer ABI 取得尺寸/值，不再把整个 factory_args 当 runtime 输入。runtime 的 JSON 持久化仍不接 live runtime_arguments；prepared 保存真实 live 来源，不能靠删 request 字段绕过。此轮不增加任意 tensor 内容快照或隐式 live→JSON 转换。

通用 source driver 仍仅支持 buffer ABI，明确拒绝 scalar ABI；值初始化仍限已有 uniform_tensor 能力。这里“外部 scalar/shape 绑定”是模型及 buffer 尺寸解析能力，不等于新增 runtime scalar 参数执行器。测试应证明 factory-only 同名值不能成为 driver binding，已注册唯一外部值可以解析尺寸，未支持 ABI 在编译前拒绝。

## 5. 有效配置身份与来源说明

配置合并仍唯一属于 capture.compile_identity，保留已核验的 target/host 冲突、opt_level=3、pass/PrimFunc/external flags 顺序。整理只投影其结果：

- effective compiler identity：target、target_host、有效 pass_configs/flags、opt_level、实际编译器 build/Python/native 指纹、影响编译的环境、capture schema。保守保留现有 tvm_build 内容，不顺便做跨机器路径弱匹配。
- compiler provenance：option_sources、请求/声明如何贡献配置；完整保存但不把“来自 builder 还是显式请求”的标签当有效配置差异。
- request provenance：原请求路径、source_root/TileSight 安装位置、progress 等执行位置/回调不进入 workload identity；callbacks/live 对象不写 JSON。请求规范化本身仍用于同进程 prepared 复用拒绝，不能仅因最后配置相同就默默接受改过的 entry。
- workload identity：严格 source/factory/specialization/所选 kernel、完整 source/middle/normalized/host/device IR hashes、有效配置摘要、已绑定外部输入/shape/值、launch与环境选择事实（包括 fallback 来源/reason）、模型 revision/architecture。声明 provenance 与环境 fallback 不是一回事：后者影响证据语义，仍进入身份。

V4 identity 采用**明确白名单且严格校验**，不是“删几个字段后剩余全算”。完整 manifest/receipt 摘要仍覆盖所有 provenance/index，所以篡改说明不能绕过产物完整性；但合法不同进程的展示索引或配置来源标签可不同而 workload identity 相同。source/index/IR 不采用近似、删 layout 或 map_free_vars 放宽。

### V4 最小 wire 与身份白名单

顶层必需字段统一由中央 codec 声明：schema_version、analysis_request、source_identity、stable_source_digest、bound_inputs、stable_context_digest、compile_identity、execution_facts、grid、block、sm_count、device_kernel、source_selection、official_revision、architecture、source_index、provenance、process_evidence、identity_scope。不保留第二份 raw entry 副本；AnalysisRequest 为唯一规范请求，model profile 自己的 EntryArtifact 是不同职责，保持不变。

| 字段组 | workload identity | 全产物 digest |
| --- | --- | --- |
| source_identity：source_file/factory_args/specialization/analyzed_ir SHA256、有效配置 SHA256、source/middle/normalized/host/device 五 IR SHA256 | 全部 | 全部 |
| source_selection：function、选中 prim_func_name、kernel_id、source_launch_id、device_kernel | 全部，不用报告 phase ID | 全部 |
| bound_inputs：parameters、buffer_shapes、输入值、binding_aliases、external_bindings；stable_context_digest | 唯一有效投影：external identity/dtype/value、buffer_shapes、非 scalar 的 tensor 描述；排除参数显示名、scalar descriptor label/声明渠道，摘要也只用同一中央投影 | 全部，保留原始值与别名关联 |
| compile_identity：已合并的有效编译配置/环境/build 指纹，不含 option_sources | 全部，且与 source_identity 配置摘要一致 | 全部 |
| execution_facts（含 fallback来源/reason）、grid/block、sm_count、device_kernel、official_revision/architecture | 全部 | 全部 |
| analysis_request、provenance（含配置声明来源/安装位置）、source_index、process_evidence、identity_scope 说明 | 不直接比较；构造值、所选 kernel 和有效输入已在上述身份组闭合 | 全部 |

schema_version 进入身份，稳定摘要由中央实现核验；三维正整数、SM数、哈希格式/完整字段集合显式检查。analysis_request 的 factory/specialization 摘要和 source_selection 必须与 source_identity 对应，不允许 request 宣称另一 kernel 却照抄身份。请求 override 经 prepare 校验后，其不同写法/声明来源不再二次充当有效配置身份。有效 bound_inputs/事实改动影响 identity；别名必须与外部 identity/dtype/value 一致，不能借声明渠道分离接受冲突。bool/int、序列顺序等按严格 canonical JSON 语义比较，不用 Python 宽松字典数值相等。

参数值来自 factory 兼容投影还是显式 scalar_parameters 的解释性标签存 `provenance.binding_sources`；相同外部标识/值不因声明渠道改变 workload。这里不删除环境 fallback 的证据来源/reason，它们仍在 execution_facts 身份中。prepared 同进程复用继续比较完整 canonical request，不能拿跨进程的有效输入相等绕过被修改 entry 的拒绝。

RuntimeRecord 不新建外部文件平台：它是当前 manifest 与已有 observation（内含 captured request/receipt）的冻结关联对象；receipt 不再重复存第三份。公共 wire 仍为既有 NCU observation v2 嵌套 V4 manifest/receipt。

## 6. 版本、持久化和拒绝边界

新增 `tilesight-runtime-source-manifest/v4` 与 driver receipt/v4，因为身份语义改变。NCU request/observation v2 不变；其中嵌套 source manifest 允许版本化。新 producer 只写 V4，新 joint 只接受 V4；V1/V2/V3 decoder 和既有同版本 report 比较规则保留为只读旧记录，不静默升级、不用补 hash 把旧记录授权为新观测。旧 V3 重用必须重新准备与实际 driver/观测取得同配置证据，本轮不写迁移器。

PreparedAnalysis 仅进程内活对象。纯快照可读/检查/比较，不被 decode 成可直接成本计算的 prepared；本轮保留完整 capture.verify + rebind 的同进程校验集合，解码状态没有 trusted 字段。persistent capture cache 仍关闭；精确摘要不一致就拒绝跨进程匹配，不强求所有 kernel 确定性。

中央 codec 拒绝未知版本、重复 JSON key、非法/非有限数值、缺字段、伪摘要、坏维度；对应身份支持版本内部的字段集合必须确定，未知字段不能悄悄被排除。RuntimeRecord 校验 manifest/receipt/observation 的完整性、身份、实际编译器/选项、kernel/launch/shared 匹配后才能选择观测。lowering失败/真冲突/多kernel不明归属/R2a仍不是缺证回退。

## 7. 实施与验证顺序

1. 本方案独立 design review 通过后，新增纯中央合同/codec与请求规范化测试，先验证 cold imports/依赖边界。旧 API 名称保留兼容转发，不双写身份。
2. 接 PreparedAnalysis/request；manifest 投影移出 joint，删除伪 profile、重复字段/JSON手拼与 driver factory-input 混用。接 V4 producer/consumer 与旧版本只读路径，保留完整逻辑结果。
3. 定向测试：请求字段完整性/immutability、三类输入/冲突/内部轴、effective一致而provenance不同、有效配置/IR/输入变更拒绝、完整摘要不可伪造、旧版本不可joint、live来源不可删除绕过、manifest不调用resolver/lowering/model、单prepared复用、cold imports/codec、runtime mock 编译只用有效配置一次。
4. 183 CPU 定向回归（与主会话先协调），继续 7dd2179…、DAG/model_native、CUDA隐藏。四个同配置 fixed代表复核完整profile/逻辑Work/latency，不用旧4例充新结果；不重跑4个提前编译builder或全仓NCU。再一次本地全套；先定向修复再跑全套，避免反复昂贵 gate。
5. 独立 code review，修正至无范围内阻断；记录最终 SHA、测试/skip、四例与真实joint缺证据。只记录与本方案直接相关的问题，不在审阅中无限扩到缓存平台/隔离系统/模型重构。

## 8. 验收限定

成功条件：中央合同/codec唯一所有者，manifest不再拥有第二种 entry/配置/建树实现；新增字段只在一处规范化；factory值与IR输入区分；provenance保留但不误当有效配置；旧记录可读但不能未经证明授权新joint；所有逻辑结果仍可用；同配置代表与合同通过。真实 GPU driver/NCU/joint 缺证据时明确未验收，不因 synthetic fixture 或本地 skips 宣称通过。纯模型入口仍不是任意 Python sandbox；早编译/GPU查询入口按已知未支持保留。
