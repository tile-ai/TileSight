# 可选 device 执行环境：最小系统方案

日期：2026-09-21；v0.2，已获[限定 DESIGN PASS](optional-device-context-design-review-20260921-cn.md)，选择A。其后主会话批准实施；目前已获[限定 CODE PASS](optional-device-context-code-review-20260921-cn.md)，[子项验收记录](../validation/optional-device-context-validation-20260921-cn.md)与最终合并验收分开。基线 HEAD `fe5630959b1709dcad626c25d211b08c81f2b731`；当前工作区已有 manifest、R1/R3/R4 等未提交修改，全部保留。本方案最初为只读设计，实施没有运行 GPU、NVCC、全仓扫描或 commit/push。

## 1. 新合同与不变边界

device IR 是增强来源，不是中间 IR 模型的前置能力证明。同一次 lowering 成功，选中的中间 PrimFunc 能独立证明一个可分析的逻辑 launch 时，device kernel 归属不明或增强读取暂不支持，只将该层记为 `not_applied`，继续同一次中间 IR 的结构、Work 与原成本策略。不能回到原始 get_tir 建树，也不能选第一个 device kernel、拼接多个 kernel 的资源或靠名字猜归属。

中间层多 launch 仍 `unsupported`，缺必要结构/Work 仍拒绝。真正 lowering 失败、捕获产物损坏、已确认归属内部的真实证据矛盾不降级。没有 device 正证不等于否证；原中间层机制推断保留其估计标签。保留 H200 原成本/驻留策略、1 KiB 独立模型余量、DAG/model_native；不将 local 数组/set_max_nreg 当寄存器/spill。

只处理 kernel 执行环境。copy 的每操作机制/完成方式另由主会话方案拥有；本方案不消费 copy 标记、不生成同步、不把 WGMMA presence 映射到所有操作。

## 2. 实读结果：当前强耦合位置

| 层 | 当前行为 | 必要调整 |
| --- | --- | --- |
| capture.py | 一次 lowering 已保存完整五 IR JSON，但 live 对象只保留单 host/device PrimFunc；函数数量不等于 1 便报 DEVICE_KERNEL_AMBIGUOUS | 保留完整模块，产物捕获与可选选择分离 |
| CapturedKernelIR.verify | 验证选中函数快照，再结构相等搜索 host_launch | 验证完整模块、精确位置与选择关系；不靠 structural_equal(map_free_vars=True) 定位重复调用 |
| api.prepare_source_primfunc | 从 device.attrs 取 target_arch，绑定 device 后写 bundle | target 来自同次已解析有效配置；中间层单 launch 独立检查；增强可不采用 |
| semantics.extract | 把全部 thread/block 轴放入同一 thread_extents 字典，最后无条件生成 SemanticLaunchFact | semantic.launch 非空不是单 launch 证明；不能让降级暴露原有“多 launch 合为一个”的问题 |
| PreparedAnalysis | request proof/validate/payload 都假定 device_execution 存在 | 同进程捕获证明不再依赖“device 被采用”；不接受删字段绕过 |
| backend | bundle.device_execution 本就 Optional，native、periodic、驻留已有中间层分支 | 复用现有估计，只加验证和清晰来源；不是第二套模型 |
| manifest V4 | 要求唯一 device_kernel、完整 compile/五 IR 身份与 actual driver 配置 | 保持可关联 runtime 的严格合同，不伪造空符号使编码通过 |
| report/scan | report 保留 compiled_execution 原始数据；scan 直接 asdict(device_execution) | 显示 device 未采用及 reason；处理 None，不把模型成功等同 device/runtime 成功 |

固定 TileLang 源码亦已核对：`cuda/pipeline.py` 的 LowerTileOp 在 AnnotateDeviceRegions/SplitHostDevice 之前；`annotate_device_regions.cc` 遇最外层 target/thread_extent/pipeline_exec_scope/device_scope 标记区域并停止继续标记其内部；`split_host_device.cc` 根据 target 区域拆分。因此“一个 PrimFunc”不意味着一个 device launch，也不能把 threadIdx 的每个嵌套轴算成多个 launch。

## 3. 两种表示的比较与建议

### A：真实 device_execution 可为 None，另保存唯一选择/诊断及捕获证明（建议）

沿用 `DeviceExecutionContext/v1` 的事实语义：只有已证明归属并采用至少当前支持范围的 device 环境才有此对象；现有逐字段 middle fallback 仍允许。整个 device 层未采用时该对象为 None。

新增一个窄的中央 `KernelExecutionSelection` 合同，作为 bundle 的可选证据字段；**它不是第二套执行环境值**。只记录来源选择与证明：schema、source kernel/单 launch 位置、capture schema/完整产物身份、编译配置身份、输入/semantic 摘要、可选 device selection 引用、`adopted | not_applied`、结构化 reason code/details。grid/block/shared/mechanism 的值继续只有现有 SemanticLaunch/DeviceExecutionContext 与成本 owner，不在此再存副本。Prepared 持有同次 capture，并验证这份选择记录；report/scan/低层成本校验读取同一记录，不各自产生“fallback=true”。

优点：不会制造“没有 device 却有 device 对象”；已有 `compiled is None` 的 native/驻留分支可直接保留，DeviceExecutionContext/v1 与 V4 runtime 身份不改变语义。代价是增加一个中央轻量选择记录及 Optional 分支的 prepared 校验，需补 bundle codec/报告空值处理。

### B：DeviceExecutionContext/v2 带 not_applied、空 device_symbol 和全 middle 字段

可复用当前 prepared.digest 壳，但对象含义从“已关联 device 环境”变成“任意选择后的环境”。除 schema/codec/manifest 外，以下消费者都须防止把对象存在当 compiler 正证：

- source_pipeline_grid.py 的 grid/block、compiler_shared、selected_shared、device_wgmma、scope/environment_source/declared bytes、runtime conflict 分支；
- source_pipeline_classes.py 两处 cluster 选择；native.py 三处 launch 选择；
- source_pipeline_costs.py、periodic.py、native.py 的直接验证入口；
- graph/synchronization.py 的执行上下文摘要；api/preparation 的 capture 对照与序列化；
- runtime associate 的 dynamic shared 对照、V4 manifest 字段/状态、report 与 scan。

此方向可以设计正确，但仅为复用验证壳而把中间值塞进 device 对象容易产生伪 device 来源，修改面也更大。**建议审阅选择 A，不实施 B**。两者不能同时落地，也不增加长期双格式产品主路径。

## 4. Capture：一次 lowering，完整模块与可选 selection

成功且中间准入的CapturedKernelIR保留source module、原始middle module、normalized middle PrimFunc/module、完整final host module、完整final device module，全部有同次序列化快照。五类artifact key保持source/middle/normalized/host/device，host/device始终是完整模块，不因selection成败而截断。内部阶段明确为“唯一lowering取得raw模块→middle范围检查→normalization→可选device选择”；middle多launch拒绝发生在normalization前，诊断仍可保存已取得的source/middle/host/device，normalized标为未执行，不能为凑五份编造产物。lowering本身失败时也只保存实际到达的checkpoint。

`device_selection` 为可选的经验证引用，包含 host global key、host launch **语句出现位置及该语句内 Call 使用位置**、device global key、symbol、已核对 ABI；未选中则为 None，并保存候选摘要/不采用 reason。live 函数和 Call 从这些模块/位置导出，不能再另存一份可被替换而未校验的函数作为事实 owner。相同 Call 对象在两个执行位置出现须计两次，复用 R1 occurrence 合同，不再使用按对象去重的 post_order 当调用次数。

verify 的顺序：

1. 逐项验证完整模块与保存快照、artifact 摘要；source/middle/normalized 的对应关系也验证，不能只检查某个选中函数。
2. 重新计算中间层 launch 范围及**结构性** device association decision；与保存的选择/未选择记录相等。这里仅确认模块/global key/调用位置/符号/可识别ABI，不决定依赖具体输入值的grid对应、cluster或字段采用；后者唯一属于 Prepared 阶段的 bind_device_execution。
3. 有 selection 时按 global key + 位置取回同一 live IR，检查 symbol、calling convention、ABI/参数数与实际调用；不得按名字或内容相似搜索“任一个匹配”。
4. 无 selection 时证明的是“这些完整产物产生了这一无法采用的结果”，并非跳过 host/device verify。修改模块、删除 selection、换 reason 或把候选函数包装成 selection 都必须拒绝。

初版不要求实现新多函数归属推理器：可保守将多个候选/不支持的 host 形式记为 not_applied。能识别辅助函数且证明唯一调用时可采用，但不以数量 heuristics 掩盖未知调用。source 输入本身多 global root/调用闭包不支持的既有边界不在本轮扩展。

捕获 live/选择验证语义改变，显式使用 `kernel-ir-capture/v2`（含 compile_identity.capture_schema），新选择记录自带 v1；DeviceExecutionContext/v1 继续只表示采用的环境。保留历史报告解码，不将旧 v1 产物重打 v2 摘要授权复用；由于有效配置身份含 capture_schema，旧 runtime 记录可能不匹配，明确报告，不隐藏自动迁移。

## 5. 中间层单 launch：独立准入证明

在 normalization 合并线程声明、建 SemanticLaunchFact **之前**，用 R1 语句出现位置遍历原始 pre-LowerTileOp middle body，识别最外层 device 执行区域。依据固定编译器的 typed AttrStmt（target/thread_extent/pipeline_exec_scope/device_scope）；同一 region 内 blockIdx/threadIdx 多层嵌套只归一个 launch。normalized For 的轴仅用于已有逻辑提取，不作为另一个 launch 计数器。

该检查只定义中间层建模范围，不声称复刻后续 SplitHostDevice 结果。要求：一个范围、其外部仅允许已理解的非执行包装/参数与存储声明；不把范围外的实质运算/循环/副作用合并进这个 kernel。未知外部语义不能默认为无害。

- 两个顺序或分支位置的最外层范围，即使共享 IR 对象、同尺寸、同符号，仍为中间多 launch：unsupported。
- 外层循环可重复进入 launch、host 条件控制 launch、零 launch 或无法证明一个范围：分别给明确未支持原因，不默认为一次。初版不做 host 分支消除/串行多 kernel 组合。
- 所有必要 grid/block/Work 仍由现有值解析处理；符号能被显式输入解析不应仅因“文本不是整数”拒绝。
- 一个中间范围被后续编译器拆成多个 device launch，只影响 device enhancement/joint 资格；**不以 device 多 launch 倒推 middle 多 launch**。其完整模型结论标为 middle 估计，不声称多个实际 kernel 的端到端总时间。

必须先用现有四例和“中间一个区域/后续多 device”反例校准规则，再定向 14 项。不得使用 case 名或源 Python Kernel 数量替代 typed middle 证据。

## 6. 可降级与必须失败

| 情况 | 模型处理 | runtime/joint |
| --- | --- | --- |
| lowering 成功、中间单 launch，device 多定义/多调用/重复位置，或选择不足 | device not_applied；middle 模型继续 | 不可安全关联单次观测，not_eligible |
| host 调用表示、launch tag、缺 symbol/calling-convention 等证据提取不支持，未构成已知矛盾 | not_applied；保存原始产物与精确 reason | not_eligible |
| 已选 kernel 中某字段缺证据/表达式暂不能求值 | 沿用已有逐字段 fallback；能采用的字段保留来源 | 仅在单 launch 归属及其他 runtime 合同仍被证明时 eligible |
| 单中间 launch 对应 grid 变换、cluster/cooperative 等当前不支持的执行映射 | 不采用 device 层，保留中间模型能力与范围限定；不输出编译 occupancy | not_eligible；不能仅凭同symbol采用观测 |
| lowering 抛错、必要 checkpoint 缺失/重复、编译配置冲突、source/module root 冲突 | 原错误，不能使用提前抓到的 middle 假装 lowering 成功 | 拒绝 |
| 同次产物快照/对象/摘要损坏，choice 与完整模块不一致，输入/语义被替换 | 完整性错误，不能 fallback | 拒绝 |
| 已确认同一 host/device 的 ABI、已知 thread extent、shared pool/属性相互矛盾 | 真实证据冲突，原错误 | 拒绝 |
| 中间多 launch、范围无法证明、必要结构/Work unresolved | 明确 unsupported/原结构错误 | 不产生模型关联资格 |

错误分类用中央枚举 reason/明确分支；不 `except CaptureError/Exception: fallback`。同一旧错误码可能混合“字段未支持”与“已知矛盾”，先拆触发条件再降级。例如 len(host/device.functions)≠1 不是模块损坏；已确认 target/ABI 值互相矛盾也不是“暂不支持”。任意 Python异常、除零/越界等不自动降级。

特别区分“证明相等”“证明不等”“当前无法证明”：现实现若干 `not analyzer.can_prove_equal(a,b)` 直接抛CONFLICT，逻辑上不总能证明a≠b。本轮只在结构/具体值相等或符号求解能证明相等时采用；具体整数不等或同上下文能证明差值非零才硬冲突；证明能力不足按相关字段未采用，若连归属/ABI边界都不能证明则整层not_applied。不得以旧错误码一刀切，也不得把结构不同当已知数学矛盾。该调整限执行环境字段，不改变copy协议选择或补同步。

## 7. Prepared、成本入口与防伪

API 的 target_arch 改从同次有效 compile_identity 取，不能再解引用 optional device。capture 完成与 middle 单 launch 验证后仍只有 build_source_dag→prepare_source_values→同一 builder/参数/配置的正式路径。

bind_device_execution 成为明确的“选择记录 + optional context”结果；只有 selection 已证明、可支持映射才运行现有 device 字段提取。not_applied 分支不构造 DeviceSharedAllocation、不合计候选池、不使用候选 WGMMA presence；现有中间机制假设不被设备缺证据否定。

Prepared.validate 始终验证完整 capture、单 launch 范围、输入/semantic、选择记录及 request proof；adopted 时重算并对照 DeviceExecutionContext，not_applied 时重算 reason 且要求 context=None。proof 绑定选择记录/完整capture identity，而不是仅调用 context.digest；删 context、删/换选择记录、换 request、删 live 标记或重哈希都不能把原已采用对象变成任意 middle fallback。

直接 native/periodic/source_pipeline_costs 的既有统一验证入口亦核对 selection 与进程内登记证明；不能因 context=None 直接返回“已验证”。采用现有 `SourceDAG.snapshot` 的**同进程producer对象关联**登记合法的选择/context/input/semantic元组，不新增opaque token字段：dataclasses.replace保留snapshot，删除一个/两个证据字段都不匹配其登记记录，必须拒绝。登记使用确切snapshot对象的 `is` 身份；若用id分桶，保留对象且再次is核对，避免id复用。不能用IRSnapshot dataclass equality/hash（其prim_func是compare=False），也不把指针或trusted标志序列化。snapshot替换须在Prepared重核中与capture/语义对应；报告解码不注册证明。

低层历史纯 semantic fixture 的无capture模式保留，未登记snapshot只能使用其既有纯语义路径，绝不能声明compiler/context可信或借此生产runtime manifest。正式API仍必须验证Prepared，不提供此fallback入口。此证明防止已准备对象在正常replace/复用路径被篡改，不声称抵抗任意Python代码手工重造全新低层source、调用私有producer或修改进程注册表；不借本轮扩建安全沙箱或权限系统。

成本保持 source_launch_residency 现有 None 分支：middle grid/block、逻辑 shared 求和、独立模型余量、原中间 WGMMA 策略。只把 not_applied reason 与来源附入报告，不新增估值策略。直接成本、observed_source 的 replace、上下文 digest 都使用同一选择证据，不能在各模块各写状态机。

## 8. Manifest/runtime/report：不将 runtime 门槛传回模型

最小方案**不创建 V5、不扩建 manifest 平台**。现有 V4 是可关联单 kernel runtime 的严格快照，继续要求唯一 device_kernel、完整 IR/输入/配置及实际 driver 收据。增加一个唯一runtime eligibility判断，来源为已验证Prepared的选择/映射证明；fresh Prepared→此gate→V4 producer/driver/run_joint。它属于model/preparation边界，不让根contracts反向import model。

- model/profile/source CLI/examples model/scan 即使 device not_applied 仍完成中间层分析，输出完整逻辑结果和选择诊断。
- runtime prepare_manifest、通用与 TileOps driver、run_joint 的受信生产/应用边界：归属未证明时明确 `RUNTIME_ASSOCIATION_UNPROVED`，不生成可用 V4、不调用 runtime 编译/采集、不伪造 symbol、零 shared 或 all-fields complete。
- select_inputs/validate_runtime_record保持现有纯JSON关联职责，只校验V4/receipt/实际配置/指标合同，不假装它们收到或重证了live Prepared。直接成本应用入口再以当前source选择记录把关：not_applied的paired source禁止附加observed_inputs，即使有人复制旧V4、调用select_inputs并重算model_context_digest也拒绝；adopted才继续原观测绑定校验。此判断消费同一selection，不另建eligibility owner。
- 独立 NCU capture/report 仍可单独工作，不因此自动获得 source joint 关联；既有 V1–V4 离线报告能读。没有要求重新全仓采 NCU。
- 已采用且仍能证明 runtime 资格的 V4 消费规则不放宽：fresh prepared、实际 compiler、五 IR、有效输入、单次 symbol/grid/block/设备协议一致；重新散列不补足证据。设备未采用的模型报告不能通过同 grid/block 或用户给名字升级为 joint。
- examples `all` 等多阶段工具分别记录 model complete 与 runtime/joint not_eligible；不因后者把已完成模型覆盖成 failed，也不把未运行阶段叫 complete。
- report 展示“中间层估计；device 未采用（reason）”，独立列模型状态、device 选择状态、runtime资格；保留 compiled_execution 兼容字段但解释为同次捕获/选择记录，不暗示device成功。更新 source report view、JSON、HTML/terminal与scan摘要的空值/来源展示。

这意味着未采用 device 时 `prepare_manifest` 仍不提供 runtime 清单，但模型完整 JSON 本来由 profile/prepared payload 承载，并非被迫改走旧入口。若用户后续需要独立的“不可联合分析快照”文件，应另审，不借本轮放宽 V4。

## 9. 原 F02 的 14 项分类 gate

冻结分母取 `docs/validation/middle-device-failure-inventory-20260921.json` 的 category=F02，严格 14 行；不混入 R1 的另 14 行。已有证据仅确认 attention-decode-bs1-f16-k8192 一个 middle 函数、两个实际 device launch；**尚未证明其中 middle 范围数**，不能现在把它写成“中间多 launch”或“将通过”。其余 13 项也不按名称预判。

每行记录：固定 case/输入配置身份、lowering状态、middle 函数及最外层范围数/位置、范围外执行内容、host所有实际调用位置与分支/循环、device定义及calling convention、association选择结果、增强未采用原因、middle graph/Work/成本各阶段结果、runtime资格与原始产物路径。

现有 `tools/scan_middle_ir.py` 仅在prepared成功后保存capture，且第82行直接asdict(device_execution)。正式扫描器只作必要的None处理，并输出同一selection与原始capture信息；不新增另一条扫描主路径。准入/捕获失败时，独立临时CPU probe可复用capture内部唯一raw收集阶段提前保存模块，再调用同一检查owner；不是另写lowering或另开source建树入口。若实现不拆helper，等价地由capture结构化失败携带实际已取得产物供probe落盘即可，二者只选更小的一种。不能复制配置合并或推导另一份选择规则；14项分类表必须包含这些失败证据，不能只看成功prepared的输出。

分类分母相加必须=14：

1. middle 确证单 launch、device 不采用，模型继续；单列 complete 与后续非device阻断。
2. middle 确证多 launch/host控制或范围未能证明：unsupported；保留完整证据，不截取一段算成功。
3. association 实际唯一且读取得到增强：走现有采用路径。
4. 真编译/完整性/矛盾失败：保留原类别与理由。

实施后的 gate 只定向这 14 项，无 GPU/NCU/全仓；先低成本捕获/分类，再只对准入项跑正式模型。归属诊断从failed变not_applied不是端到端成功指标。不重跑已知4个早编译builder，也不借该gate处理其他失败类别。

## 10. 测试与实施顺序（待批准）

1. 先独立审本方案并确定 A/B；先合同/捕获/单launch，后接消费者，不边改边绕过。
2. typed 最小测试：嵌套多维线程轴=1区域、顺序2区域、共享对象出现2次、互斥2区域、外层循环/条件、范围外运算、零/未知区域；真实四例均识别1范围。单middle后续多device必须能not_applied继续。
3. capture：0/1/多device模块、辅助函数、同symbol重复host调用、未知call形式；完整模块改动、selection/occurrence/ABI修改均拒绝。真实矛盾反例保持硬拒绝。
4. prepared/成本：adopted与not_applied均验证capture；换输入、request、source semantic、删context/selection、伪造reason重hash拒绝；JSON冷进程读入不赋予live信任。沿用既有partial字段fallback反例。
5. runtime：模型成功+runtime not_eligible；driver在编译前拒绝；用户补symbol/复制旧V4/改digest不能升级；not_applied source通过replace附加observed_inputs（即使摘要匹配）在直接cost拒绝；原合格V4路径和独立报告继续工作。mock/synthetic不称真实joint。
6. 报告：model状态与device/runtime状态分别显示、None序列化、保留所有逻辑结果；无device时compiler shared为未知而非0，模型余量独立。
7. 本子项只跑必要的183 CPU定向与F02分类14项。与copy子项合并后由主会话统一跑一次同配置四例数值/Work/五IR回归、最后本地全套和wheel，避免两边重复；capture版本/选择摘要变化单列。随后独立代码终审，不重复昂贵全仓或GPUgate。

本轮仍只交设计。上述任何代码/捕获重跑须待主会话按用户授权组织实施；已完成 manifest/R1/R3/R4 修改不回滚、不提交、不推送。
