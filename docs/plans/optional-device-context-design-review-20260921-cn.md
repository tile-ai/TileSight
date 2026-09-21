# 可选 device 执行环境：独立设计审阅

日期：2026-09-21。审阅 [方案](optional-device-context-plan-20260921-cn.md) v0.1 → v0.2；仓库基线 `fe5630959b1709dcad626c25d211b08c81f2b731`，现有 manifest、R1/R3/R4 未提交修改保留。本轮仅实读代码、固定编译器和现存证据，写本审阅；不改产品，不运行 lowering、模型 gate、GPU、NVCC 或全仓扫描，不 commit/push。

## 当前限定结论

**限定 DESIGN PASS，选择 A，不实施 B。** 已完整复读 v0.2，以下三项初审意见均已写入方案并关闭；保留历史意见及关闭说明，便于代码终审逐项核对。`device_execution=None` 配合一个中央选择/捕获证据合同，比将中间层估计装入 DeviceExecutionContext/v2 更符合当前事实边界。方案正确地区分中间层模型准入、device 采用、runtime 关联资格；不应为保留模型能力而伪造 device symbol、零 shared 或编译器事实。

不是要求扩大能力：本轮无需多 kernel 建模、通用 host 解释器、runtime 平台重写或安全沙箱。需要明确的是已有入口间的证明流，以及“缺证”与“矛盾”的可执行分类。

## 实读依据

- `model/frontend/capture.py` 已捕获同一次 lowering 的五 IR，但选中 live host/device 函数及 host Call 强依赖数量为 1；verify 使用 `structural_equal(..., map_free_vars=True)` 查找 host 调用，不能区分重复执行位置。完整模块与位置引用取代独立函数副本是必要修正。
- `model/semantics/extract.py` 在遍历后聚合 thread_extents 并始终构造 SemanticLaunchFact。这个对象存在不证明只有一次 kernel 执行；中间层原始范围检查必须发生在 flatten/normalize 前。
- R1 `model/frontend/occurrence.py` 已有按语句出现位置的 typed visitor，并保留表达式 DAG 直接引用。应复用它，为 host Call 增加语句内使用位置；不能把共享表达式对象数量当作执行次数，也不应无界展开 DAG。
- 固定 TileLang 源码路径 `../tilelang-v0.1.12-source`，HEAD `2d63708c8ad57196051c4636a1167c5453c73a48`，只读检查工作区干净。`cuda/pipeline.py` 的 LowerTileOp 先于 AnnotateDeviceRegions/SplitHostDevice；`annotate_device_regions.cc` 对最外层 target/thread_extent/pipeline_exec_scope/device_scope 标记并停止深入；`split_host_device.cc` 按 target AttrStmt 分割。这支持方案的 typed 中间范围检查，但不支持由最终 device 数量反推 middle 范围数。
- `model/preparation.py`、API target_arch 和 snapshot 都直接依赖非空 context；必须一起改。native、periodic、finite costs 与 residency 已有统一验证入口，residency 的 None 分支确实保留 middle grid/block、逻辑 shared、1024 字节独立余量及旧 WGMMA 驻留策略。选择 A 能复用这些现成成本路径。
- `runtime/joint.py` 从同一个 Prepared 生产 manifest，再调用纯 JSON `associate.select_inputs`；后者当前没有 Prepared 参数。V4 中唯一符号与完整 IR 身份应继续保持，不能向其中硬塞不可关联模型报告。
- 实读冻结失败 inventory 的 F02 恰为 14 行，全部历史理由为 DEVICE_KERNEL_AMBIGUOUS。该理由不是 middle 多 launch 的证明；不能预报 14 项将全通过，亦不能把 F03 的另一组 14 行混入分母。

## 首轮有限意见（v0.2 已关闭）

### OD-1：未知表达式关系不是已证冲突

当前 device reader 多处以 `not analyzer.can_prove_equal(a, b)` 抛 THREAD/ABI_CONFLICT。这个布尔结果同时包含实际不等和推理能力不足。方案第 6 节虽然要求拆触发条件，仍应明确：同一已确认映射内，具体值或可证明不等才是硬冲突；仅无法证明等式时走缺证/未支持分类，并说明影响一个字段还是整层映射。它不能直接升级为 runtime eligible。

最低反例应成对出现：符号式无法证明相等但没有已知不等证据，middle 准入后继续；具体不等仍硬拒绝。不是宽泛捕获 CaptureError 后统一 fallback。

### OD-2：捕获归属与输入绑定后的采用判断分层

capture.verify 可重证完整模块、原始 middle 范围、host/device 结构归属、symbol/调用位置/ABI 形式；参数绑定后的 grid 变换、表达式求值及环境采用 reason 则由 Prepared 验证重算。当前计划的“重新计算 association decision”不能含糊成 capture 无输入也重算最终采用结果。

允许 capture 有唯一结构 selection，但最终 KernelExecutionSelection 为 not_applied（例如已识别但尚不支持的映射）；这不是两份环境事实。整个未采用分支不取候选池/WGMMA/threads 作为模型事实，context 必须 None。

### OD-3：纯 JSON 关联与 live eligibility 不混成一个 owner

fresh Prepared 的中央 eligibility gate 应约束 V4 producer、driver 与 run_joint；现有 select_inputs 是纯合同/metrics 选择，不应为了重证活体捕获而反向导入 model 或依赖隐藏 prepared 全局对象。方案须写明这一接口边界。

尤其要封住直接成本路径：对 not_applied source，即使调用者复制旧 V4、手工重算 model_context_digest，并用 `dataclasses.replace(source, observed_inputs=...)` 附加观测，也不能应用 runtime 输入。可在既有统一成本验证中由同一 selection 资格拒绝，而无需设计新 manifest 版本或平台。独立报告读取不应注册 live 资格。

## 防删字段：复用 snapshot 的最小方案

赞成父/实施会话提出的现有 SourceDAG.snapshot 进程内 producer 关联，登记 expected selection/context/input/semantic 元组。`replace` 的正常派生路径保留 snapshot，因而删除 context、selection 或二者均可被直接成本入口识别；observed_source 的合法 replace 也无需再建 opaque token 字段。

有一个具体约束：`IRSnapshot.prim_func` 声明 `compare=False`，不能用 snapshot 的 dataclass equality/hash 当活体对象身份。登记必须按确切对象身份并检查 `is`；如用 id 桶，需保留对象及再次验证身份，不能容许 id 复用误命中。无需序列化 token、trusted flag 或持久化缓存。

这只保护正式 producer 及其正常派生对象的一致性，不声称抵抗任意 Python 代码重新构造一整套历史低层 SourceDAG。历史无 capture fixture 的入口必须明确保留为低层语义模式，不能让正式 API 借删除证据落入它。不得使用 context=None 即可信的早返回。

## 实施验收的限定

方案的 typed 最小例、完整模块篡改、重复出现位置、lowering 晚失败、字段 fallback、删证据、报告空值和 runtime 编译前拒绝方向足够集中。以下边界必须保留：

- 四代表先证明原始 middle 单范围；device 采用路径的 Work/数值不变。capture v2 和选择摘要导致的身份变化单列，不承诺五 IR 之外的完整产物字节相同。
- capture_schema 进入有效配置身份，旧 runtime 观测即使名称/grid 相同也可能不匹配；如无匹配新观测，本轮仍无真实 joint gate 成功结论。
- F02 gate 按固定 14 行记录全部位置、准入/归属/后续 Work 与成本结果，分类合计为 14；多 launch/host 控制/范围未知保持 unsupported，not_applied 不是自动模型 complete。
- 不重跑已知 factory 提前编译/GPU 查询入口；本轮不扩 copy 标记、同步、寄存器/spill 或 R2b 接线。R2a 及既有成本策略不放宽。

## v0.2 复核关闭

- **OD-1 关闭。** 第 6 节新增相等/不等/未知三分支，限定已知不等硬错；无法证明时按字段或整体映射缺证处理。实现测试仍须覆盖“未知不是冲突”与“实际矛盾仍拒绝”成对反例，不能只放宽异常捕获。
- **OD-2 关闭。** 第 4 节将 capture.verify 限为完整模块、middle 范围与结构关联；第 7 节的 Prepared 唯一重算输入依赖的执行环境采用。可选 selection 不等同最终 adopted context。
- **OD-3 关闭。** 第 8 节明确 eligibility 在 model/preparation，纯 JSON select_inputs/validate_runtime_record 不伪装 live 证明；not_applied paired source 的 observed_inputs 在直接成本应用处拒绝。第 10 节新增匹配摘要也不能绕过的 replace 反例。
- snapshot 登记按 `is` 的对象关联、id 保留检查及历史低层模式边界已纳入第 7 节，无需新增 opaque 字段。第 9 节明确 scan 只作 None/selection/capture 必要调整，失败诊断 probe 复用同一 owner，不复制一套 lowering/选择实现。
- 随后复读第 4/9 节的失败产物澄清：唯一 raw lowering 后先做 middle 准入，再 normalization/selection。未准入只保存实际 source/middle/host/device，normalized 标未执行；lowering 失败也只保存到达的 checkpoint。共享 raw helper 或结构化失败附带产物二择其小，不要求为失败补造五份 artifact，也不允许 probe 另跑一套 lowering。

v0.2 将四代表、本地全套与 wheel 交主会话在子项合并后统一一次运行，合理避免重复；本子项保留必要真实 CPU 定向及 F02 的 14 项分类。该设计通过不预告 F02 成功数量、不声称运行验收、不替代实施后的独立代码审阅。旧 runtime 身份迁移、真实 joint 未验收与未采用 device 时仅 middle 估计的限定均保留。
