# DeviceExecutionContext：独立代码审阅

日期：2026-09-21。依据：[v0.3 方案](../plans/device-execution-context-plan-20260921-cn.md)及[独立设计审阅](../plans/device-execution-context-design-review-20260921-cn.md)。范围为 `experiment/middle-ir-semantics` 基线 `7172e15` 之后本次未提交产品改动。

最新状态见第九轮：**限定 CODE PASS；CR-1 至 CR-6 已关闭，本地最终全套 1484 passed / 255 skipped / 0 failed、远端最新 101 项合同测试、四代表及冻结版全仓 272 项扫描结果已核验，未发现新的源码阻断。全仓仅 194 complete，其余失败/不支持/超时及 factory 提前编译事故如实保留；真实 runtime/joint 尚未验收。** 历史 CHANGES REQUIRED 记录保留用于追踪，不表示对应问题仍存在。

## 第一轮状态

**CODE REVIEW CHANGES REQUIRED。** 第一轮发现以下阻断，已逐项即时反馈实施者。实施者正在并行修改；以下位置和行为指发现时读取的版本，不表示随后修正已复审。当前不作产品代码、正式入口、全仓或 runtime/joint 完成声明。

本轮实读新增 capture、device reader、schema，以及 API/codec/bundle、native/periodic/finite、runtime identity/joint/associate、examples/CLI 和扫描/NCU driver 的差异，并核对固定 TileLang `jit/__init__.py`、`jit/kernel.py` 的真实配置处理。没有运行模型、昂贵 gate、GPU、NVCC，没有修改产品或测试，没有 commit。实施者报告的 remote 3 项和本地 26 passed / 7 skipped 尚不足以证明完整合同，本审阅没有将其提升为验收证据。

## 阻断发现

### CR-1 / P1：capture 的有效配置与真实 compile 的合并方式不一致

发现时 `model/frontend/capture.py:73` 的 `compile_identity` 只读取 builder/request 的 pass_configs 和 flags，遗漏 PrimFunc `tilelang_pass_configs` / `tilelang_compile_flags`。固定 TileLang `tilelang/jit/__init__.py:146` 会在真实 `tilelang.compile` 时合并函数属性，并对 flags 顺序追加。因此正式 profile 可以捕获与真正运行不同的 pass 配置；函数属性与外部参数冲突也未被检查。driver 的 `input_specs` 原本遇到这类属性会拒绝，故另一种结果是模型已准备、runtime 却不能走完。

另一个独立错误不依赖 PrimFunc 属性：capture 已把 `compile_flags` 放入 `pass_configs['tl.device_compile_flags']`，`compiled_driver_options` 又把这两项同时传给 `tilelang.compile`。固定 `jit/kernel.py:225–230` 会将 compile_flags 追加到已有的 `tl.device_compile_flags`，实际 flags 被重复追加。receipt 只回报传入 options，`verify_compiled_driver` 对比的也只是该回报，不能发现实际 PassContext 的变化。

修正要求：分别保存编译 API 的输入参数和合并后的有效 PassContext，按固定编译器语义处理 PrimFunc/builder/request 来源，显式检查合同要求的冲突；runtime 必须只应用一次 flags，核验真实生效配置。回归应包含函数属性、外部追加、同键冲突和带 flags 的实际编译调用边界，不仅测试 receipt 字典相等。

### CR-2 / P1：非 3 的 opt_level 在 runtime 被静默改成 3

capture 接受 `opt_level=0..4` 并纳入编译身份。`source_identity.py` 的 `compiled_driver_options` 仅输出 target、target_host、pass_configs、compile_flags；driver 调用 `tilelang.compile` 没有 opt_level 参数。固定 `jit/kernel.py:255` 使用 `PassContext(opt_level=3)`。

因此以其他 opt_level 捕获的 manifest 可以得到 options/编译器身份均匹配的 receipt，但实际编译并非声明的配置。必须让 driver 真正使用同一值，或在当前后端明确拒绝无法保持的 opt_level；其限制必须在正式准备入口或明确的 runtime 接受边界落实，不能靠报告提醒。

### CR-3 / P1：当前语义与 capture 的完整性没有被绑定

发现时 `device_execution.py:263` 的 `validate_device_execution` 仅比较 `(parameters, shapes, scalars)` 摘要和 kernel/launch 字符串 ID；bundle 构造也只核对这两个 ID。更换同 ID 的操作、Work、条件、shape 等语义内容，或重新 prepare 得到同参数但不同条件事实，仍可携带旧 device context 通过该校验。

此外 `DeviceExecutionContext` 仅要求 artifact hash 字段存在且格式合法；没有把其捕获摘要与实际 `CapturedKernelIR` 内容、当前 prepared source 派生关系相互校验。公开构造对象或复制旧上下文不等于重新建立同次来源证据。新增环境完整性不能只依赖调用者未使用 `dataclasses.replace`。

修正要求：绑定并验证 prepared 语义/必要 derived 输入的完整摘要，区分合法 observed overlay 与语义修改；profile/prepared 复用需要核验 capture 产物及来源关系。新增同 ID 改语义、旧 context 移植、artifact/配置篡改反例，必须在进入成本前拒绝。这里要求的是内部证据一致性，不要求防御任意恶意代码控制整个 Python 进程。

### CR-4 / P1：prepare_manifest 可把旧 prepared 内容包装成新请求

`runtime/joint.py:26` 的 `context` 只检查 `factory_args == prepared.model_parameters`，以及 profile 指向同一个 prepared.source_dag。`prepare_manifest(entry, prepared=...)` 接收调用者提供的准备结果；当 `input_values`、specialization、target/pass/flags，甚至 file/function 变化而 factory_args 不变时，仍使用旧 capture/source 生成 manifest。

同时 manifest 的 `entry` 与 `stable_context_digest` 从新 entry 读取，旧语义与新输入因此可以同时出现在同一身份记录中。输入改变并没有触发合同要求的重新 prepare/capture。

修正要求：公共 prepared 对象保留完整规范化请求及有效输入的不可变身份；make_manifest/profile_prepared 复用时验证请求与内容匹配，不能只查工厂参数。测试需要分别更改 input_values、specialization、target、pass/flags 和源 entry，而不改变 factory_args。

### CR-5 / P1：字段 fallback 混淆缺证据和冲突，并丢弃已有 device 字段

`bind_device_execution` 在解析任意 launch extent 遇到 `HOST_VALUE_UNRESOLVED` 时，把 grid 和 block 一起替换成 middle launch。若 grid 的新表达式暂不能读取，而 device block 已明确为 384，旧 middle block 为 128，可靠的 384 仍会被丢弃。这不满足 v0.3 的“可靠字段优先、仅该缺失字段回退”。

另有暂不支持路径被直接视为错误：`HostInputs.tensor_index` 的 `HOST_INPUT_UNRESOLVED` 不在调用者的 fallback 捕获集合中；thread_extent/body/tag 缺失目前直接命名为 ABI/thread 冲突，未区分缺少一份证据和两份可靠证据实际矛盾。初读 dtype 筛选仅按 bitwidth/lanes，float8 等未支持类型会落入 schema 的 ValueError，也不能进入 shared fallback；实施者已开始改此筛选，本轮未闭合其他子项。

修正要求：按每个可独立可信的 launch 字段保存状态和值，未知 reader 表达式与实际不一致使用不同错误类别；有证据证明的 launch/pool 冲突仍必须硬拒绝。shared 整组回退防重复计规则可以保留，但不能因此把不相关的可信 block 丢掉。测试至少构造可靠 device block + 暂不支持 grid、未知 packed tensor reader、缺字段和真实 host/device 不一致四类情况。

### CR-6 / P1：TileOps NCU 的实际调用路径仍使用旧配置/receipt

发现时 `tools/tileops_cases/ncu.py:25` 的 prepare 先调用 `prepare_manifest`，再 `load_profile`，之后又 `resolve_kernel_entry`，没有复用同一次 builder/capture/preparation。`runtime_state` 仍调用旧 `configuration` 与 `jit.compile`；其 compile_options 含 out_idx/execution_backend 等字段，driver receipt 没有新增的 `runtime_compiler_identity`。

新 `verify_compiled_driver` 要求四项 compiled options 精确一致并要求 compiler 身份。因此这条正式 suite NCU→joint 路径不会通过新 V3 validator，不能以另一条 `run_ncu_source_case.py` driver 的更新代替。

修正要求：更新该实际调用者，prepare/profile/manifest 复用同一个准备结果，runtime 的真实编译及 receipt 使用同一规范合同；支持该路径需要真实匹配观测证据，或明确报告尚未验收。不可恢复旧 receipt 的宽松接受来使该路径通过。

## 已观察到的正确方向及验收待办

公共 capture 正常继续 lowering 并保存同次 source/middle/normalized/host/device 产物；scan 已移除主动抛异常截停与独立模型链。device pool 与独立 barrier 分开读取，shared 无法完整提取时整组回退 middle，避免把整份逻辑 shared 再加至 device pool；1024 margin 与 compiler bytes 分开。WGMMA 只替代 kernel 驻留触发证据，不回写 operation exact 标签。新增调用者校验位于原 R2a helper 之前，原 active/unknown 拒绝调用仍可见，没有发现此次差异直接移除 R2a。

上述是代码结构观察，不表示相关正反例已经通过。后续复审需逐项记录 CR-1 至 CR-6 的修改、针对性反例结果和当前代码位置，并继续核对正式 API/CLI/examples/扫描/manifest/joint 的公共路径。完整四代表、全仓分层扫描与可复用 runtime 证据仍按方案验收；当前有限测试不能替代。

## 第二轮复核记录（修正仍进行中）

本轮重新阅读 capture、device reader/schema、prepared/request 校验、runtime compile helper 和 TileOps NCU 路径及新增测试源码。实施者报告 remote `tests/test_device_execution_context.py` 为 21 passed / 4.72 秒；本记录形成时尚未收到可独立读取的原始结果路径，因此只记录为实施者报告，不称独立复跑。没有运行模型或 GPU。

CR-1 的函数属性合并现已覆盖 PrimFunc/builder/request 并检查同键冲突；`compile_captured_source` 去除已合并的函数级配置属性，避免 flags 在真实 API 内重复追加，且比较 `compiled.pass_configs + compiled.compile_flags` 的有效组合。CR-2 在 capture 和 compiled driver options 均限制 opt_level=3。从源码看，原两项错误路径已修正；仍需 compile helper 调用边界的针对性验证，不能仅由 receipt 字典相等证明真实编译配置。

CR-3 已加入 prepared semantic_digest，CR-4 已加入 file_request_json；新增测试覆盖语义修改、artifact 字符串修改和多个请求字段修改。CR-5 已按每维度选择，保留可靠 device block，HOST_INPUT_UNRESOLVED 合并为可回退的读取缺口，dtype 改为明确白名单。CR-6 的 prepare/profile 已复用同一 prepared，runtime 已使用公共 compile helper 并增加 compiler receipt。

复核发现以下残留仍阻断关闭对应意见，已反馈实施者：

- **CR-3：对象/字段仍可与归档产物分离。** `validate_prepared_source` 比较 context 的 artifact hashes 与 capture.artifacts 字符串摘要，但不验证 capture.source_prim_func/middle/device/host 对象与这些归档相符。仅替换 source_prim_func 而保留 artifacts 仍可通过，driver 随后会编译被替换的源函数。更直接的公开入口反例是 `capture_kernel_ir(primA, ir_module=IRModule({'main': primB}))`：未验证 A 与模块 root B 一致，产物/语义取 B，source_prim_func 保留 A。另外仅把 context.block 从 128 改为 64，保持 semantic_digest、compile_identity、artifact hashes，当前校验仍接受改变后的驻留输入。需核验捕获对象与归档、模块 root 一致，以及环境选择字段确为这些证据的派生值。
- **CR-4：runtime_arguments 未进入 request 身份。** `prepare_source_file` 支持 runtime_arguments，但 file_request_identity 未记录它；只改变这些运行时标量或 tensor metadata 而复用旧 prepared，request 比较无法发现。应规范化 scalar/shape/dtype 身份，或在 manifest 接口明确拒绝无法验证的实参形式。
- **CR-5：缺失 dynamic 冗余属性仍被视为矛盾。** 如果真实 dynamic pool 与 host dynamic ABI 实参可靠且相等，只删除 dyn_shared_memory_buf 属性，当前 attr/tag 存在性异或仍硬报 DEVICE_SHARED_CONFLICT。v0.3 允许从其余同次证据取值或回退；只有已存在的可靠证据互相矛盾才应硬拒绝。需补缺属性正例及三方真实不一致反例。
- **CR-6：同一有效配置因来源说明不同被拒绝。** source_entry 用显式 case target 包装 builder，manifest 的 option_sources.target 为 request+builder；runtime_state 重新取得原 jit 时其 target 常为 auto，得到的来源只有 request。当前实际配置与 manifest 整对象比较包含该 provenance，因而可能拒绝完全相同的有效 target。应统一 resolver 来源，或分离有效配置身份与来源说明再按合同校验，不能把来源标签差异伪装成编译参数冲突。

第二轮状态仍为 **CHANGES REQUIRED**。本轮未新增实施授权要求，也未扩大至代码生成/GPU；剩余修正、缺失的多 kernel/后段失败等测试及正式代表、全仓、runtime 实证继续待办。

## 第三轮复核记录

本轮复读新增 `CapturedKernelIR.object_snapshots/verify`、模块 root 一致性校验、`validate_prepared_source` 重新绑定并比较完整环境、manifest 对非空 live runtime_arguments 的拒绝，以及动态 shared 冗余属性缺失时从同次 host ABI 取值。source_entry 已保留原 jit.target，关闭了适配器伪造来源导致的 NCU 配置伪冲突。

正式 profile/manifest 路径中的源 IR 对象替换、context.block 等字段替换现在能够被检查；dynamic 属性缺失与实际 pool/launch 不一致也已分开处理。新增针对性测试包含 module root 冲突、源对象/环境字段变更、dynamic 属性缺失正例与真实冲突反例，以及 late lowering failure 不得到达旧 source builder。

### 独立读取的测试证据

审阅者通过已配置 SSH 仅只读核查：

`tileops-dev:/home/ang.gao/device-context-20260921-JWu6ay/device-context-targeted-tests.xml`

JUnit 原始记录为 **22 tests、0 failures、0 errors、0 skipped，testsuite time 4.794 秒**，时间戳 `2026-09-21T16:37:09.013912+08:00`。测试名与当前新增合同测试对应。审阅者没有重复运行这些测试。

同时读取远端并计算本地 SHA256，以下七个文件在该次核查时逐字节一致：`frontend/capture.py`、`frontend/device_execution.py`、`model/api.py`、runtime `joint.py`、`tests/test_device_execution_context.py`、`tools/capture/source_driver_contract.py`、`tools/tileops_cases/ncu.py`。这是核查时的文件一致性，后续修改需新的验证；不能据此声称所有产品文件或整个运行环境均已独立核验。

### 剩余阻断

- **CR-3：直接成本入口尚未获得相同校验。** 正式 `profile_prepared_source` 调用完整 prepared 校验，但直接 `source_launch_residency`、periodic/native/direct finite 仍只调用 `validate_device_execution` 的语义/输入摘要与 ID 校验。把 context.block 改为 64、保留原语义和 artifact 摘要，直接驻留入口仍可把该值当编译证据消费。需要让所有 compiled 成本入口验证同一生产者派生环境，或只允许其接收可验证的 prepared 上下文；原无 compiled context 的低层 source 诊断可继续存在。应增加直接驻留/native/finite 的篡改反例。
- **CR-4：live 参数来源未保留，仍可在请求中省略。** 当前 context 拒绝 entry 内的非空 runtime_arguments，但 `prepare_source_file(..., runtime_arguments=非空)` 不在 file_request_json 标记这个来源。之后将该 prepared 交给不含 runtime_arguments 的 entry，仍无法拒绝。若本轮 JSON manifest 不支持 live 参数，应在 prepared 来源保存该事实并拒绝两侧任一存在 live 参数；否则须将其有效 scalar/shape/dtype/value 正式规范化进身份。

原 CR-1/2、CR-5 和 CR-6 的已列明源码问题本轮未发现未修正路径；这里的关闭仍限定于对应错误，不代表 runtime 真实采集或全仓完成。以上 CR-3/4 残留继续阻断代码终审通过。

### 本地 preview 元数据的范围

按主会话转达的新增授权，本轮只读检查 `capabilities.py` 与 capability ledger 的实际差异：仓库地址改为 Hamerlate/TileSight，预期 revision 改为 `7dd2179f0e8f89039cd1296b184750cde759fa5d`，ledger 同步这两项及 payload_sha256。该差异本身没有修改资源常量或成本公式。历史远端全部 Python 与 HEAD 的比较结论由实施者提供，本审阅未重新执行全量历史比较，也不以元数据一致代替上游代码/正式代表的验收。

第三轮结论仍为 **CHANGES REQUIRED**。四代表正式 API、全仓分层扫描和 runtime/joint 实证未在本轮取得；22 个真实 CPU 合同测试仅证明其覆盖范围。

## 第四轮：原阻断关闭与新增接线审阅

### CR-3 / CR-4 关闭

已实读 `_VERIFIED_ENVIRONMENTS` 的全部声明、写入和读取位置。当前仅 `validate_prepared_source` 在输入/语义摘要一致、捕获对象 snapshot 一致、重新绑定出的完整 DeviceExecutionContext 与原值相等之后登记 context.digest；四个低层 compiled 成本入口通过 `validate_device_execution` 检查该摘要已在本进程验证。修改 block、shared、provenance 或 capture/config/input 摘要会产生未登记的摘要，不能沿低层入口继续作为编译证据消费。测试增加驻留、periodic、native、direct finite 四个入口拒绝变更 context 的反例。

这是进程内已验证证据复用，不是序列化的 trusted 字段或跨进程 capture 缓存。外部解码的上下文若其摘要未在本进程经过完整验证，不能直接消费；相同内容在本进程已有证明时可以复用该证明。当前实现没有持久化该集合，也没有因 JSON 中 hash 字段格式正确而自动登记。上述范围内 CR-3 关闭。

`PreparedSourceAnalysis.has_live_runtime_arguments` 在实际准备时保存 live 参数来源；joint 同时拒绝 entry 非空 live 参数和 prepared 的该来源标记。删除当前 entry 中的 runtime_arguments 不再能把旧 live-prepared 包装成受支持的 JSON manifest。CR-4 关闭。本轮仍明确不支持这类 live 参数的 joint 接口，未假称其已规范化或可观测复用。

结合此前逐项复核，**CR-1 至 CR-6 对应源码阻断现已关闭**。这是错误路径修复的结论，不是本方案全部交付完成。

### construction_parameters 与 quantity_context

新增 construction_parameters 将 Python 构造值与实际外部 TIR scalar 绑定区分：默认直接 PrimFunc 模型参数不能覆盖内部轴；file/factory 入口明确传入构造参数语义。当构造键与内部轴原名/小写别名碰撞时，只有外部 scalar registry 中没有该身份的键才从 binding_parameters 剔除，原请求/model_parameters 继续保留；存在外部身份则明确拒绝。随后 prepared binding 还再次检查轴名。因此本轮未发现通过 m/n/k 特例或指定内部轴值豁免 R2a 的路径。

附加 device context 后 bundle 摘要改变，而原 workload quantity analysis 的逻辑语义、inputs、resolutions 并未改变。新代码只用最终 bundle 的 assessment.bundle_digest 更新 value_analysis.model_digest，并把同一更新对象交给 source.quantity_context；没有第二次 prepare 或删除解析记录。已核对 `ContextualLoopBounds` 和 finite cost 对最终 bundle 摘要的检查，接线方向正确。该变更不能用于掩盖真实语义变化；当前修改限定在同一准备步骤追加环境的边界。

### 第四轮可核验证据与未验收范围

独立读取远端 `device-context-contract-regression-tests-final.xml`：**97 tests，0 failures/errors/skipped，9.776 秒**，时间戳 `2026-09-21T16:43:05.161997+08:00`。六组分别为 device context 22、R2a request acceptance 25、managed copy 15、residency 12、runtime identity 16、runtime driver 7。

该 XML 不含随后新增的 `test_construction_config_is_not_an_internal_axis_assignment`，因此不能作为最新 construction/quantity 接线已经测试通过的证据。审阅者同时核对当前 model/api.py、frontend/device_execution.py、runtime/joint.py 和 device context 测试文件的本地/远端 SHA256 一致；此一致性只说明核查时的代码同步，不把旧 XML 追认为新内容的运行结果。

第四轮没有发现新的源码阻断。仍需新增接线之后的定向测试记录，以及方案要求的四代表正式 API、全仓分层扫描、可复用 runtime/joint 实证；这些未完成前不作完整 CODE/IMPLEMENTATION/END-TO-END PASS 声明。R2b 不接线状态保持，历史不支持范围和新接口限制均须在最终验证报告中列明。

## 第五轮：全仓 gate 前限定 CODE PASS

本轮只读核查最新测试源码、编译器原生库身份补充、examples 显式 target 及 CPU 验证工具；通过已配置 SSH 读取以下原始产物，没有重新运行模型、测试、GPU 或 NVCC。前述 CR-1 至 CR-6 保持关闭，未发现新的源码阻断。结论限定为 **CODE PASS / PRE-FULL-SCAN**，不是全部交付完成或真实运行时端到端通过。

### 最新定向测试

独立读取 `tileops-dev:/home/ang.gao/device-context-20260921-JWu6ay/device-context-targeted-tests-joint-fixture.xml`：**24 tests，0 failures/errors/skipped，7.047 秒**，时间戳 `2026-09-21T16:53:17.195387+08:00`。包含 construction 参数反例、最终 quantity model_digest 一致断言、低层四入口环境篡改拒绝、两侧 live 参数拒绝，以及 V3 synthetic observation 的驻留/joint 正例和 shared 冲突反例。此前 97 项回归仍是其记录时点的证据，不将它表述为最新全部改动的合并复跑。

新 synthetic 测试的实际 `joint.run_joint` 分支以 `TILESIGHT_SOURCE_ROOT` 非空为条件。实施会话提供本次执行命令：设置 `CUDA_VISIBLE_DEVICES=''`、`V2P_NUM_SMS=132`、`PYTHONPATH=src:.:runtime/src`、`TILESIGHT_SOURCE_ROOT=/home/ang.gao/tilesight-preview-20260920-r29R3c/upstream`，以 `/home/ang.gao/tilesight-source-venv-final-gvyoKK/bin/python -m pytest tests/test_device_execution_context.py -q --tb=short --junitxml=device-context-targeted-tests-joint-fixture.xml` 运行。环境记录由实施会话提供，JUnit 由审阅者独立读取。结合源码可确认该命令会进入 joint 分支：复用一个 prepared profile，禁止第二次 prepare，检查 applied execution 和 runtime shared 覆盖后的 margin=0。**观测和 driver receipt 是测试合成数据，并非真实 GPU 采集。**

本轮重新比对 model/api.py、frontend/capture.py、frontend/device_execution.py、runtime/joint.py 和该测试文件的本地/远端 SHA256，五者逐字节一致；此项仅证明核查时点同步。

### 正式入口四代表与旧 R2a 对照

独立读取远端 `formal-fixed-representatives/results.json`，四项均为 `complete`，入口为 `model.api.prepare_source_primfunc/profile_prepared_source`，边界为 `official_paired_ir_profile`，`gpu_execution=false`，partial compute/access 均为 0。与本地归档 `../gemm-lowering-inspection-20260921/transport-remediation-r2a-representatives/results.json` 逐 case_id 对比，四项 middle IR SHA256 及 kernel_body_seconds 均精确相等：

| 固定代表 | Device threads | Dynamic pool bytes | 独立 barrier bytes | 模型 latency（µs，显示值） |
| --- | ---: | ---: | ---: | ---: |
| GEMM / gemm-ws-f16-8192 | 256 | 163840 | 64 | 2356.085920322 |
| GQA / gqa-ws-f16-s8192-h16-kv4-d128 | 384 | 196608 | 72 | 856.017917400 |
| GELU / gelu-regcopy-bf16-67108864 | 128 | 0 | 0 | 71.231390476 |
| Sum / sum-simple-f16-8192x8192 | 256 | 16384 | 0 | 36.049200000 |

表中 barrier 来自独立 allocation，不是 1024 模型 margin；latency 相同说明这四个固定配置的模型结果未回归，不是预测精度或硬件性能验证。

另独立读取 examples 的四份 model.json：`formal-examples-gemm-r2/gemm/model/model.json`、`formal-examples-gqa-r3/gqa/model/model.json`、`formal-examples-gelu/gelu/model/model.json`、`formal-examples/sum/model.json`，均为 complete。其 GEMM/GQA/Sum schedule 与上述固定代表不同，例如 examples Sum 为 128 threads / 32768 shared bytes；不得把两组资源数值或 latency 混作同配置前后对照。

### 严格身份与尚未验收范围

已读 `manifest-probe-sum-1.json`、`manifest-probe-sum-2.json` 和 comparison；除合同明确排除的 source_index/process_evidence 外，审阅者独立比较两份 manifest 的 JSON 内容精确相等，与工具记录 `exact_match=true`、无差异字段一致。实施会话说明它们来自两个 fresh 进程。比较工具没有放宽 IR hash、删除 layout 或设置近似匹配；跨进程 capture cache 仍关闭。该结果只证明这一个 Sum 配置的身份稳定性，不推广到所有 kernel 或真实观测复用。

新增 compiler identity 对实际加载的 TVM `_LIB` / `_LIB_RUNTIME` 文件取 SHA256，补足本机 `tvm_build` 为空时的原生库身份；未用声明 revision 代替实际库证据。进程内已验证环境集合仍按第四轮的完整校验后登记，不是跨进程可信开关。

全仓 CPU 分层扫描由实施会话另行进行，本轮未读取或认可其最终结果。没有复用旧 GPU 观测，没有新增 GPU 采集，真实 runtime 编译/receipt/NCU/joint 链仍未验收；synthetic 正例不能替代它。R2a active/unknown 硬拒绝及 R2b 不接线边界保持。最终交付仍须清楚列明全仓结果和上述未验收范围，不能把本限定通过升级为无条件 IMPLEMENTATION/END-TO-END PASS。

## 第六轮：扫描冻结后的配置边界补充（运行验证待补）

实施会话在全仓扫描运行期间仅修改本地，未覆盖扫描使用的远端源码。本轮独立读取远端冻结版与本地 compile_identity，复核以下额外修正：

- 将 request、builder、PrimFunc target 内嵌的 host，与显式 target_host、builder target_host 一并收集并检查一致性；设备 target 的比较仍去除 host 后进行。原先只比较两个显式 host、遗漏候选 target 内嵌 host 的边界已补齐。
- 按固定 TileLang `jit/__init__.py` 中 PrimFunc/external flags 合并、`jit/kernel.py` 中追加 pass flags 的实际顺序，采用 `pass_flags + PrimFunc flags + external flags`。这不是去重操作，也不把两个有序追加来源误判为同一选项冲突。复读 canonical runtime helper 后确认，它删除已解析的函数属性及 pass flags key，再一次传入完整 flags；之后校验实际 compiled 的有效 PassContext，源码上不会重复追加。
- profile wrappers 的 `__signature__` 来自对应 prepare 函数并替换返回类型；wrapper 原有调用和参数转发未改变，属于反射元数据修正，不是额外 lowering 或模型路径。

对于**没有 target 内嵌 host、没有 pass 层 flags**的输入，新旧 host 选择、有效 flags 及 option_sources 分支逐项相同。因此这些修正不会仅因代码版本更新而改变这类配置的身份和编译参数；第五轮四固定代表中已归档的配置属于该范围。不能据此不经检查地声称全仓每一个 builder 都满足该前提，也不能把冻结源码的扫描结果标为本地修复版运行结果。

新增测试源码已检查 pass/PrimFunc/external 三来源顺序和两个 target 内嵌 host 冲突。已反馈可用无 GPU mock 补充 canonical compile helper 调用边界、内嵌 host 对显式 host 冲突及一致正例。实施会话报告本地 docs/CLI 为 15 passed / 15 skipped；本轮尚未独立读取其原始结果，不将 skips 写成覆盖成功。额外修复未发现新的源码阻断，但仍须扫描结束后同步并记录必要定向 gate；第五轮 24 项 XML 不追认这些后续修改。

## 第七轮：本地全套失败及最小修复审阅

独立读取 `C:/Users/AG/AppData/Local/Temp/device-context-local-suite.xml`，按实际 testcase 节点统计为 **1473 passed / 251 skipped / 14 failed**，运行时间 329.133 秒。XML 顶层 tests 属性另计入 unittest subtests，为 1947；不能用这个聚合数直接减 failures/skips 推导 passed。本次全套确有失败，后续定向修复通过也不改写它为全套通过。

已逐项读取修复差异及保留的断言，未发现为使测试通过而放宽产品合同：

- 两个 execution dataclass 从 canonical schema 与 vnext_schema 导出，codec registry/公开计数增加两个；测试仍检查 registry 与类型集合相等、各符号为 canonical owner 的同一对象、冷导入不加载 model/backend/TileLang。`SourceProfilePayload.compiled_execution` 对齐实际 producer，未删除报告字段检查。
- pipeline classes 的 cluster 选择用 `getattr(bundle, 'device_execution', None)`，只在 legacy bundle 没有 compiled context 时回到原 semantic launch。已有 compiled context 仍优先使用；驻留入口的编译证据校验未取消。
- 两个 typed routing 测试为异常 sentinel 补充 `bundle.semantic.operations=()`，使它成为明确无 transfer request 的输入；测试仍验证仅指定异常类型进入分支，普通 ValueError 不因相同消息被误路由。产品 R2a guard 仍在路由前执行，没有 mock 或跳过它。
- 两个 values API 测试只 mock 新增 capture 层，继续使用原真实 runtime scalar/shape 解析和冲突检查；保留参数位置 1/2/3 对应值、显式值冲突、`SOURCE_INPUT_INVALID` 及不得进入成本的断言。这类测试是输入层单测，不当作真实 lowering 验收。
- file roots 测试随公共 prepare/profile 分层调整 mock，分别断言源码 root、成本 backend root、input_values 和原 builder 传递；source_case 测试改为读取配置 wrapper 的 prim_func，仍核对原 builder 只调用一次。未移除配置保真检查。
- 新 device context 测试模块在本地未安装 TileLang 时明确 skip，不将缺依赖报错冒充产品失败，也不把这些 skip 计为 lowering 成功；真实 CPU lowering 验证仍须远端完成。

随后独立读取 `C:/Users/AG/AppData/Local/Temp/device-context-local-repaired-subset.xml`：九个测试文件的 **92 passed / 46 skipped / 0 failed/errors**，11.537 秒，时间戳 `2026-09-21T17:14:22.592837+08:00`。实际 testcase 为 138，XML 顶层 tests=209 同样包含 subtests；其中 device context 26 项因无 TileLang 全部 skip。这个结果关闭本地已修复失败的定向回归，不证明第六轮 host/flags 的真实编译器测试通过。

本轮未发现新源码阻断或测试掩盖真实回归。全仓冻结远端扫描及随后同步修复版的必要真实 CPU 定向 gate 仍待独立核查；真实 runtime/joint 未验收边界不变。

## 第八轮：上游 factory 越过 source-only 边界的防护建议（尚未实施）

实施会话报告全仓 272 项扫描结束，并披露此前 source 解析边界不足：四个上游 factory 内部调用 JIT，其中两个到达 NVCC 后因 sm50 失败，两个更早在 LayoutInference 失败；另外两个 import 尝试查询 GPU 并失败。本轮未运行这些 builder，也未读取生成代码。第五轮“四固定代表 gpu_execution=false”的证据不能推广为全仓未尝试编译；全仓报告必须如实保留该事故，不能以后置防护追认历史运行符合 no-NVCC 约束。

只读确认公共 resolver 的 module import/factory/get_tir 和 tools build_source 都会执行上游 Python，目前的“只请求 PrimFunc”调用方式本身不足以阻止上游内部编译。实施会话正在请求用户决定补充防护范围，本审阅没有实施或授权重跑。

对拟议的当前线程 `sys.setprofile` guard，发现必须明确的限制：**profile callback 抛异常后 Python 会自动清除 profiler**。审阅者使用不涉及 TileLang/GPU 的纯 Python 哨兵验证：第一次受保护调用抛 RuntimeError，被内部 catch 后 `sys.getprofile()` 为 None，第二次调用实际执行。因而普通 Exception 信号加外层 finally 只能恢复结束后的 profiler，不能防止 factory 在内部捕获异常后重试；不能宣称它建立不可越过的 source-only 安全边界。

若用户批准仅防受审可信同步 builder 的误调用，可审查的最小实现应满足：

- 一个共享 resolver guard 覆盖 import、factory、get_tir，tools 复用；按固定安装编译器的已确认入口识别 `tilelang.jit.compile`、`JITKernel.__init__`、设备 codegen 的 `engine.lower.lower`，在函数体执行前抛独立 BaseException 控制信号，绕过通常的 `except Exception` 包装；最外层转换成稳定 unsupported/failed 诊断。
- 保存并在 finally 恢复原 profiler；支持或明确拒绝嵌套 guard；记录 sticky blocked 状态，即使调用方吞掉信号返回也不得成功生成 prepared。用无编译 spy 覆盖三阶段阻断、旧 profiler 恢复、普通异常、嵌套及 runtime 编译阶段不在 guard 内等反例。
- 明确这仍不是 sandbox：bare except/BaseException 捕获后重试、新线程、进程、直接原生入口或恶意关闭 profiler 无法由此可靠约束。sticky 状态只能阻止误报成功，不能撤销被吞信号之后的副作用。只拦三个编译入口也不拦 import 阶段 GPU 查询；不得将两者混为已解决。

若本轮所需保证是这些已确认 factory **绝不再次进入编译**，最小且更易审查的方案是先按固定快照源文件 hash 与 symbol 静态拒绝四个已知 factory，保留原失败分类，不执行它们、不伪造 JIT、不把它们计 complete；通用执行边界单列待办。任何通用 guard 方案都必须先获用户对其限定保证的确认，不能在事故后无防护重跑来验证。

## 第九轮：最终合同与全仓结果核查

按主会话最新范围决定，本轮**不实施通用 guard，不添加 case 名产品特例**；四个提前编译 factory 与两个 import GPU 查询入口记录为不支持，停止无防护重跑。第八轮仅是备选建议，未变成产品改动或默认授权。已读最新验证报告及累计产品/测试差异，公开 CLI 文档明确用户 import/factory/get_tir 必须只构造 IR，分析流水线不是任意 Python 隔离沙箱。

### 最新 101 项合同测试

独立读取本地归档 `../gemm-lowering-inspection-20260921/device-context/final-contract-regressions.xml`，与远端 `device-context-final-contract-regressions.xml` SHA256 精确相同（`a612026768899bf9eefa8ba6207902e6d0ea0303280ed3a4c147124ab88ecf9e`）：**101 passed、0 failures/errors/skipped，9.925 秒**，时间戳 `2026-09-21T17:19:50.294081+08:00`。六组为 execution 26、R2a 25、managed copy 15、residency 12、runtime identity 16、driver 7。

最新测试已增加内嵌 host 对显式 host 冲突及一致正例，以及三来源 flags 经过 `compile_captured_source` 只应用一次的 mock 调用边界断言。审阅者复读这些断言并比较当前本地/远端 capture.py 和测试文件 SHA256 一致。第六轮配置修复的定向证据至此补齐；helper 测试是无代码生成 mock，不升级为真实 GPU 编译证据。

### 冻结版 272 项全仓扫描

独立读取保存的 results、manifest、comparison，核对本地 full-scan-results.json 与远端 `formal-full-scan/results.json` SHA256 精确相同（`4646f01eea82c6dcad50073b193e96d13bf14e1c133733f5691cbfe201b63bd0`）。manifest 记录 4 workers、360 秒超时及各源码文件摘要；capture.py 摘要为冻结时旧值，与后续 host/flags 修复版不同。**272 项运行结束不是 272 项模型通过**：

| 结果 | 数量 |
| --- | ---: |
| complete | 194 |
| unsupported | 34 |
| failed | 41 |
| timeout | 3 |

78 项非 complete 的分类与保存结果吻合：R2a 未证请求 23、其他 native unsupported 11、多 device kernel 归属不明 14、中间 census 缺节点 14、builder 提前编译 4、import GPU 查询 2、Work 报告失败 3、Work count 不可解 2、语义验证失败 1、真实 lowering 约束失败 1、timeout 3。没有把这些错误通过旧树回退或 R2a 豁免改成成功。

对历史 `../gemm-lowering-inspection-20260921/middle-scan-results-progress.json` 直接按 case_id 对比，旧 272 项含 191 complete，新旧共同 complete 为 190，190 项 kernel_body_seconds 精确相同；新增 complete 四项、lost complete 一项 engram-fwd，与 comparison 一致。旧记录早于 R2a，不是同版本回归 oracle；净增 3 不能证明本轮所有路径正确。四固定代表的严格同配置对照仍见第五轮。

核对六个 get_tir 失败的结构化 stage/traceback：四项存在 TileLang JIT frame，其中两个存在 nvcc.py frame；另两个错误为 No CUDA GPUs are available。审阅过程中读取 summary.json 的原始 gap_reasons 时，工具输出意外包含异常内嵌的生成源片段；未主动读取生成代码文件，也未用该片段推导任何模型结论。后续仅按字段与 trace frame 过滤。验证报告已明确 NVCC 事故，不再声称整轮没有编译尝试。

保存 JSON 的 scan-compare 不执行 builder、lowering 或模型。对“任意 get_tir 非 JIT 错误一律归 GPU 查询”的过宽分类已反馈，实施者收窄为明确 GPU 错误/调用 frame，其余保留原 stage/status；本次统计不变。工具不改变原始结果。

### 限定结论

在 v0.3 合同及上述明确支持边界内，累计审阅未发现尚未修复的源码阻断，给出**限定 CODE PASS**。它覆盖 paired capture、字段回退、输入/语义/配置完整性、进程内证据校验、公共消费者接线和已列合同测试；不代表所有 kernel complete、source-only 沙箱、完整 occupancy/寄存器推断、逐 operation WGMMA 分类、R2b、旧观测迁移或真实 runtime/joint 已完成。

冻结全仓扫描与后续小补丁定向 gate 分别记录，不要求为此重跑已知越界 builder。没有成功的真实 GPU 执行、新 driver receipt/NCU 或端到端 joint 验收，不给无条件 END-TO-END PASS。

### 最后本地全套与最终文件一致性补录

独立读取 `C:/Users/AG/AppData/Local/Temp/device-context-local-suite-final.xml`，按 testcase 计数为 **1484 passed / 255 skipped / 0 failures/errors**，共 1739 项；testsuite tests=2019 包含另外 280 个 subtests。XML time 为 314.145 秒，时间戳 `2026-09-21T17:21:24.984232+08:00`，与实施会话控制台报告 314.40 秒区分。原始 XML 与归档 `../gemm-lowering-inspection-20260921/device-context/local-suite-final.xml` 的 SHA256 相同：`a9825ded3ac2d404bd608645d685eb360c4881321b747363bf8b7bb9e0106dcc`。原全套 14 项失败及修复后定向记录均继续保留，不覆盖历史。

“本地全套通过”仅指本地能够运行的测试。255 skips，特别是缺 TileLang 的 execution 测试，不计作真实 lowering/GPU 覆盖；远端真实 CPU 101 项及正式代表/冻结扫描另行列证。synthetic joint 仍不是真实 runtime/joint。

读取 `final-local-remote-sha256.json` 后，审阅者重新计算本地 47 个列明文件 SHA256，并通过只读 SSH 重新计算远端同 47 个路径，全部与清单逐字节一致、无缺失或差异。范围为本次修改/新增 Python 与 capability ledger，不包括文档；该最终同步检查不追改冻结全仓 manifest，也不把测试之后的 diagnostic 工具/说明文字变更称作当时测试过的源码。

因此最终结论保持**限定 CODE PASS：已审代码、本地可运行全套、远端 101 项合同测试通过**；现有未支持入口、冻结扫描非 complete 项及真实 runtime/joint 未验收范围全部保留，没有无条件端到端通过声明。
