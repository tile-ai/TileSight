# Manifest consolidation：独立代码审阅

日期：2026-09-21。基线 `fe5630959b1709dcad626c25d211b08c81f2b731`；依据 [v0.2 方案](manifest-contract-consolidation-plan-20260921-cn.md) 与[设计审阅](manifest-contract-consolidation-design-review-20260921-cn.md)。只审本轮未提交改动，不含同时进行的 census/失败分类后续计划，不改产品、不跑昂贵 gate/GPU/NVCC、不 commit/push。

## 当前限定结论

**限定 CODE PASS。** MC-1 至 MC-4 已经源码复核及下述定向证据闭合，当前审阅范围内未留下阻断项。这是合同/接线及 CPU 可验证路径的结论，不是实际 GPU 编译执行、NCU 或真实 joint 端到端通过；末版两处输入边界修正由最新远端 27 项覆盖，不冒充已经重跑完整本地套件。下面保留发现时的事实，最终关闭状态见“复审关闭”节。

已实读中央 AnalysisRequest/runtime source/codec、model preparation/API、runtime facade/associate/joint/JSON reader、两个 driver 路径、对应测试与 pyproject。当前中央 owner、普通根依赖 0.4.0、去掉伪 profile、单 prepared 转发方向符合设计；以下是需要补齐的具体合同路径。

## 首轮发现及当前修正

### MC-1 / P1：新 manifest 消费的有效输入未纳入 prepared proof

发现时 `_request_proof` 只涵盖 canonical request、device context 摘要、entry 和 live 标志。`prepared_manifest_snapshot` 新增读取 prepared.input_values/value_analysis.inputs/binding_sources，而 source driver 也改读 prepared.input_values。替换这些字段不改变 proof，capture/context 的重核也不检查它们，因而可以把与原逻辑准备不同的有效输入包装成新 manifest 或 driver 初始化值。

实施者当前已把三者加入 request proof，审阅者已复读该修改；原直接替换路径在源码上关闭。仍需真实 prepared 篡改反例证明 profile/manifest/driver 边界拒绝，不能仅用手工 fixture 的 hash 比较替代。这里只要求已有 producer 派生对象的一致性，不要求抵抗任意控制 Python 私有函数的恶意代码。

### MC-2 / P1：legacy read-only 未覆盖低层应用/生产入口

发现时 run_joint 虽拒绝 V1/V2/V3，但 select_inputs 仍经 validate_runtime_record 接受旧记录并返回 ObservedModelInputs；后者仅 V4 检查 actual compiler options，还丢失了原 V3 select_inputs 的相应校验。receipt_identity_fields 同时仍能生成 V2/V3 新 receipt，违反新 producer V4-only。

当前已将新 receipt producer 和 RuntimeRecord 可应用验证限为 V4；旧 verify_receipt/identity/report 比较仍保留。审阅者复读并看到新增反例；源码原路径关闭，运行结果待核。旧测试应使用显式历史 fixture，不能借保留旧 fixture producer 重新打开产品写入口。

### MC-3 / P1：声明请求可与实际绑定冲突而 codec 接受

审阅者用纯 Python fixture 独立复现：manifest_v4 中 bound parameter n=16，修改 analysis_request.scalar_parameters 为 n=999，identity_view 仍接受且 workload 不变。排除声明来源是合法的，但不能排除声明值与实际绑定之间的冲突检查。

当前 codec 已核对显式 scalar_parameters 与 bound.parameters 的 canonical 值，以及 request.input_values 与有效 input_values 一致，新增两个反例；该直接反例在源码上已修正。后续 MC-4 若进一步按外部 identity 规范化，必须保留这一一致性约束，不能因不再比较 raw label 而允许值改变。

### MC-4 / P1：同一外部有效输入仍有多份参与身份的表示

发现时 bound_inputs 同时把 prepared.parameters（按显示名）、prepared.input_values（含 scalar descriptor 的任意用户 label）和 external_bindings（按 parameter/shape identity）纳入 workload。现有 parse_input_values 对按 parameter_index 的 descriptor 记录身份/值但不一定向 parameters 注入显示名；按名称 scalar_parameters 则写 parameters。即使有效外部身份和值相同，单改 descriptor label，或改用显式 scalar 声明，仍可能改变 workload。

这与设计中的“有效输入与声明渠道分离”不一致，也使 external_bindings 尚未成为这类输入的唯一规范身份。应由一个 owner 将有效 scalar/shape 解析为外部 identity/value；声明 label、factory 兼容投影还是显式输入等来源放 provenance。保持 tensor 描述所需语义及现有 runtime 能力边界，不扩任意 tensor 快照。

最低验收需要真实 prepared 正例：factory 兼容/显式 scalar、同 parameter_index 不同 descriptor label 的同值输入，workload 相等而完整请求/产物不同；同进程旧 prepared + 改过的 request 仍拒绝；有效值、dtype 或外部 identity 改变则不同或拒绝。仅手工 fixture 保持 bound_inputs 不变，不能证明 producer 做了这一规范化。

实施者已提出有限修正：bound_inputs 保留原数据及 binding_aliases，workload/context digest 仅用 external identity/value、buffer_shapes 和非 scalar tensor 输入的唯一有效投影。这个方向符合设计澄清，仍须代码复核。别名必须对应合法唯一外部 identity，scalar dtype 不是解释性来源，必须核对 ABI；新 scalar_parameters 不应只验证名称就绕过既有 dtype/range 检查（旧 resolver 对 parameters 本身不等价于对 supplied scalar descriptor 的严格检查）。该问题归在同一输入合同修正，不扩 runtime scalar 能力。

## 额外有限核查

已看到 verify_driver_runtime/verify_compiled_driver 改用 canonical JSON 比较；审阅者尝试 bool/int 编译配置反例时当前代码正确拒绝，不另列残留。严格 JSON helper 初版只用 parse_constant，仍需覆盖合法指数文本 `1e999` 被 Python 解码为 inf 的路径；应在纯 decoder 边界拒绝，而不依赖某个后续消费者碰巧再序列化。

source driver 仍在 input_specs 拒绝 scalar ABI，TileOps 专用 driver 保留已有显式 scalar 执行能力；没有把两条路径混为新通用 scalar 支持。runtime_state 改用传入 prepared/capture 与同一 manifest 比较，原直接 build_source 重复路径已移除。driver 的实际 shape/value 仍需针对性 mock 和真实 CPU preparation 反例，不据此宣称硬件运行通过。

## 独立读取的测试证据

读取 `C:/Users/AG/AppData/Local/Temp/manifest-contracts-first.xml`：**132 passed / 20 skipped / 0 failures，152 testcase，3.879 秒**。该 XML 属首轮源码，早于上述补丁，不追认后续修改。审阅者只执行了几个纯合同诊断片段，没有运行整套测试或编译器。

以上为首轮证据状态；后续结果如下，不扩大到通用持久缓存、sandbox 或后续失败修复项目。

## 复审关闭：MC-1 至 MC-4

- **MC-1 关闭。** `_request_proof` 纳入实际 input_values、value_analysis.inputs 和 binding_sources，公开 `validate_prepared_source` 也拒绝将 request 改为 None 的对象。capture 精确对象验证、device 环境重绑定以及原参数/shape 校验仍先执行；私有 producer 仅在构造阶段容许尚未绑定请求。真实 prepared 的这些字段篡改反例已在末版 27 项中执行。此进程内登记不构成持久化信任开关，也不承诺抵抗任意改写私有 Python 状态的恶意代码。
- **MC-2 关闭。** 中央 `validate_runtime_record` 和新 receipt producer 均先拒绝 V1/V2/V3；legacy 身份/receipt 的读取与报告校验仍保留。runtime 先做自身 observation/metrics 合法性校验，再交中央合同关联，中央 codec 不反向导入 runtime metrics。对应 legacy 应用/producer 反例进入远端定向与本地全套。
- **MC-3 关闭。** 显式 scalar request 与 bound.parameters 按 canonical JSON 核对，request.input_values 与原始 bound.input_values 核对；随后所有 scalar alias 又与唯一外部 identity、ABI dtype、值核对。声明渠道不进 workload，不意味着允许声明值与有效值冲突。
- **MC-4 关闭。** 中央 `effective_bound_inputs` 同时服务 workload 和 stable_context_digest，唯一投影为 external identity/dtype/value、buffer_shapes 与非 scalar tensor 描述；原输入、别名及请求仍留在完整产物中。显式 scalar_parameters 复用既有 `parse_input_values` 做 dtype/range 验证。复审另发现按名称 input_values 的旧解析行只有 parameter_index、没有 external_identity，初补丁会漏掉该 alias；末版投影兼容这一既有行，未重写 resolver。真实测试覆盖同一 factory 下兼容投影、显式 scalar、两个 descriptor label、命名 input_values 共五种准备，workload 全相等、完整产物五者不同，同进程改 entry 仍拒绝；坏 scalar 类型/range 亦拒绝。

计划第 5 节表格已经与此有效投影一致。factory_args 仍按原设计保守地整体 hash；没有承诺改变 factory 配置也一定取得相同 workload。完整五 IR hash、实际 fallback 的 field_sources/reason、模型环境仍参与身份，没有借此次输入规范化放松它们。

严格 JSON 的额外问题也已关闭：decoder 现有 finite parse_float，拒绝 `1e999`；bool/int 编译选项按 canonical JSON 严格比较。通用 driver 仍是 buffer ABI 与已有 uniform_tensor 能力，未借合同迁移新增 scalar 运行能力。源码改动没有放宽 R2a 或改变逐字段 device/middle fallback 选择。

## 后续原始证据与适用边界

审阅者独立读取以下原始 XML（没有重新运行这些 gate）。远端环境及执行命令由实施会话记录；“183”指远端主机，不是测试数量。

| 原始记录（本地 Temp 副本） | 实读结果 | 限定 |
| --- | --- | --- |
| manifest-targeted-first.xml | 82 passed，0 skipped/errors/failures，42.710 秒 | 远端真实 CPU TileLang 定向，早于最后两个小修正 |
| manifest-prepared-closed.xml | 27 passed，0 skipped/errors/failures，8.221 秒 | 最新 prepared/request=None/五渠道 alias 与 device 合同；覆盖最后两处 model 修正 |
| manifest-contracts-full-tests.xml | 1768 testcase：1512 passed、256 skipped；另 280 subtests；0 errors/failures，XML time 315.672 秒 | 本地可运行完整 tests/，启动后最后两处修正不追认为本套件覆盖；skip 不算 TileLang 成功 |

远端本轮目录为 `/home/ang.gao/manifest-contracts-20260921-uwSfkN`。实施者先前报告的 82+1 中间结果不替代此末版 27 项；仅 regex 失败后单测通过也未被算作全套通过。

独立读取 `Temp/manifest-representative-comparison.json`：四固定代表新结果的 source/middle/normalized/host/device 五 IR 与 latency 均精确相等；完整 profile、bundle/native 并不字节相同。保存的差异分类为新增 analysis_request、计时与 stable_id 及派生 digest/signature。这里依据保存的比较产物，不把身份摘要变化称为完整 profile 相同，也不由 latency 相同推导任意新输入都已验收。最后两处 prepared 输入防护不重新触发四例成本计算。

两包实际构建与离线安装过程由实施会话记录，见[验证记录](../validation/manifest-contract-consolidation-validation-20260921-cn.md)。审阅者随后在 `Temp/manifest-wheel-20260921/venv` 独立执行低成本只读核验：两包已安装版本均为 0.4.0；`python -I -m pip check` 无 broken requirements；隔离进程导入 contracts.analysis、codec.source_manifest、runtime.cli/report 后，model、TileLang、TVM、torch、TileSight 的已载入模块集合为空。独立计算两份 wheel 的 SHA256 分别为 root `0f581c2e2e1d6b9fde84bd8d8cfe471fc2f43d9fd8e12a492f183c2619eaa410`、runtime `7722779b3d21db30ac44a0a5da6bfbd02395d9f8d4cf2d57b16a7197190ae753`，与验证记录相符。这不是只检查 pyproject，也不是重跑模型 gate。

已复读最终验证记录，失败收集、末版小修正与各 gate 源码时间边界均单独披露。`git diff --check` 退出 0（仅 CRLF 提示）。真实 GPU/runtime joint 端到端仍无本轮证据；synthetic/mock joint 只证明合同接线。限定 CODE PASS 不扩大到后续失败清单修复，也不授权重跑先前会在 factory 阶段提前编译或查询 GPU 的入口。
