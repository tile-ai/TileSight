# 中间 IR 语义与最终 device IR 执行环境统一入口方案

日期：2026-09-21；版本：v0.3，按用户最新授权加入逐字段中间层回退，已通过补充独立设计审阅。v0.2及v0.3均已通过[独立设计审阅](device-execution-context-design-review-20260921-cn.md)，限定 **DESIGN PASS**。基线：`experiment/middle-ir-semantics` / `7172e15`。最初设计会话只写文档；后续用户已授权实施、验证及独立代码审阅，未授权commit/push。开始时工作区干净，仓库及已检查的上级目录未发现 AGENTS.md。设计通过不代表正式入口、全仓或runtime/joint已经实施或验收。

## 0. v0.3 用户确认的证据选择合同

本节是后续用户明确确认的修订，优先于下文v0.2中“字段缺失即拒绝”的表述；其余范围、同次来源与验收要求保持。

成功同次lowering、源kernel/launch与device kernel归属唯一明确时，device中可靠的字段证据优先；某字段无证据或当前提取器暂不支持时，允许仅该字段沿用**本次pre-LowerTileOp中间树**的既有推断/模型假设。每项保存device提取状态、选择值、`compiler_device_ir`或`middle_ir_estimate`来源、回退原因和证据摘要。`DeviceExecutionContext`可以部分完成；字段缺失不是整个逻辑profile失败的充分条件，报告须分别给出环境事实完整度和模型状态。

执行环境按三组可独立选择：grid/block/cluster；shared分配；机制。shared组须保持计量口径一致：若dynamic池可信，可保留它；无法提取的独立static声明可取可证明的中间层对应估计，但不得把中间层逻辑dynamic buffers再加到该pool。无法证明两层声明不重叠时，整个shared容量输入回退至原中间层逻辑shared估计，同时单独报告已知device pool，避免混合求和重复计数。未知shape或必要中间逻辑结构/Work也不能解析时仍明确报错。保留1024为模型margin，不伪装device事实。

device没有WGMMA正证（包括未知helper内部）不自动成为“确定没有WGMMA”的否证；可继续使用原中间层per-operation选择触发既有kernel级1CTA假设，并标明来源。只有实际可靠证据之间有矛盾时才按冲突处理，不制造逐operation device关联，也不退役旧每operation选择器。

以下仍是硬错误，不能作为无证据回退：lowering异常/检查点不完整；source/device多launch归属不明；host/device launch或dynamic属性与真实pool矛盾；输入/target/pass配置冲突；prepared输入改变；必须的中间Work/结构不可解析。永不回退到原始get_tir旧建树路径。R2a的active/unknown请求仍拒绝，已有inactive豁免保持；无新增同步事实接线。

manifest和缓存身份须包含每字段选择来源与reason；观测匹配时所选值与编译事实/中间估计分别保存，不能把回退值标为编译验证。新增测试覆盖“同一kernel有的字段用device、有的回退”、shared组避免混合重复计数、WGMMA无正证沿用中间假设，以及所有硬错误仍拒绝。

## 1. 目标、现状与边界

正式分析统一使用同一次 TileLang lowering 的两个边界：`LowerTileOp` 前的中间 IR 提供逻辑 Work、访问范围、循环/actor/依赖结构；`lower_to_host_device_ir` 正常返回的最终 device IR 提供 kernel 级执行环境。examples、公开 API/CLI、全仓扫描及 runtime/joint 都走这一主路径。取得执行环境不代表已证明所有逻辑操作的实际传输协议。

当前代码存在三个断点：

- `model/api.py:181,332` 的 `profile_source_primfunc/profile_source_file` 直接以原始 PrimFunc 建树；`frontend/entry.py` 的 resolver 取得 `get_tir()` 后没有保留完整 builder 编译配置。
- `tools/scan_middle_ir.py:36,109` 私有实现线程归一化和捕获，并在 pre-LowerTileOp 抛异常中止，再自行调用建树、值分析、native。这不是正式入口验收。
- `runtime/.../joint.py` 的 `load_profile` 调正式 API，但 `prepare_manifest` 又从 resolver 独立建树；`context` 再次 prepare。仅修改 load_profile 的上游无法统一 manifest、绑定与身份。

已有驻留所有者 `model/backends/tilesight/source_pipeline_grid.py:61` 使用逻辑 shared/barrier 声明求和，加 1024 字节预留；按源操作的 exact WGMMA 选择应用 H200 1 CTA 假设；匹配的 runtime 理论资源上限可覆盖。此次保留 TileSight 成本、资源容量、1 CTA 建模策略、resource_bound 和观测覆盖策略，修正它们消费的环境事实及来源表达，不重新定标。

不做逐操作跨层关联、寄存器精细建模、旧 physical_overlay 恢复；不读取生成 CUDA/PTX/cubin，不调用代码生成或 NVCC。`set_max_nreg` 只可标记编译指令约束；local 数组只可标记 IR 存储，两者均不是实际寄存器数或 spill 证据。固定 TileLang 实现源码可只读核对分配语义。

依据：[R2a 验证](../validation/middle-ir-transport-remediation-20260921-cn.md)、[R2a 审阅](../validation/middle-ir-transport-remediation-code-review-20260921-cn.md)、[修正方案 v0.4](middle-ir-audit-remediation-plan-20260921-cn.md)。R2b Stage A 来源关联尚未通过，本方案不接线。active/无法证明 inactive 的 `emit_arrive` 和 managed copy 请求继续拒绝完整同步/latency；已证明 inactive 可沿用现有豁免。最终 IR 中有 TMA/cp.async/WGMMA 不能授权特定逻辑操作通过 R2a。

## 2. 公共捕获与一次准备边界

建议新增正式模块 `model/frontend/capture.py`，提供 `capture_kernel_ir(resolved_entry, compile_request) -> CapturedKernelIR`；新增或抽取 `prepare_source_analysis(...) -> PreparedSourceAnalysis`，供 profile 和 runtime manifest 共用。名称可在实施中按现有类型调整，职责不可分叉。

```text
file/factory/JIT 或显式 PrimFunc + 编译配置
  → 公共 entry 解析、配置合并、输入检查
  → 一次 lower_to_host_device_ir（无 codegen）
      ├─ pre-LowerTileOp 原样快照 → 公共线程规范化 → 逻辑 SourceDAG
      └─ 返回 host/device IR → kernel 关联 → DeviceExecutionContext
  → 一次绑定与 prepare → PreparedSourceAnalysis
      ├─ 正式 periodic/native/profile/report
      └─ runtime manifest → 匹配观测 → 同一 prepared 分析的 joint
```

resolver 必须保留 builder/JIT 实例、被选结果、原始 PrimFunc 及配置证据，不为拿配置再次调用 factory/get_tir。处理现有 factory、JIT、裸 PrimFunc/IRModule；TileOps record_arguments/shim/result_path 等由现有适配器解析一次，再转成交付公共入口的同一 resolved 对象，不复制模型流水线。

IRModule输入必须保留原module、global definitions及module attrs，并标记选中root；以包含其调用依赖的完整模块lowering，不能沿用当前`select_primfunc`只取PrimFunc后丢失helper。若第一版尚不能支持完整模块依赖，应明确拒绝依赖其他定义/属性的选中函数；不得静默降成单PrimFunc捕获。原module中无关root及由它产生的device函数不能自动归入选中kernel，按第3节唯一关联合同处理。

规范编译请求保存 target（含精确 sm_90/sm_90a）、target_host、PassContext opt_level、有效 pass_configs、compile_flags、TileLang/TVM 版本及源码/构建身份、环境中影响编译的选项、builder 参数和 specialization。外部显式值、JIT 声明及 PrimFunc target 有冲突须报告两侧来源并拒绝；缺省仅按固定编译器的既有默认解析，记录默认来源。裸 PrimFunc 的必要 target/config 不可从 GPU 自动探测或猜测。纯后端 flags 也记录用于 runtime 身份，不因本次未调用后端而遗失。

PassInstrument 在实际 pipeline 的 `LowerTileOp` 前保存不可变 IR 快照后继续正常 lowering；保留原模块（包括 layout_map），不插入语义变换、不捕获成功后吞掉后续异常。只有正常返回、预期检查点和设备产物完整才标记 capture complete。无检查点、重复/不支持的多检查点、后续 pass 失败分别报告；可保存已取得的逻辑诊断，不能称为完整正式 profile 或静默退回原始 TIR。

把现有 `normalize_threads` 移入公共 frontend，限定为 `AttrStmt(thread_extent)` 到等价 thread-binding For 的表示转换，保存原始及规范化摘要、转换版本；异常轴/冲突 extent 拒绝。它不把最终 block 数强写进中间树。所有逻辑 Work/访问/actor 仍由这一中间树导出。实际 block/grid 只流向执行环境消费者；若编译后的物理 grid 与逻辑工作格不同，须由已有且验证过的 persistent/映射合同支持，否则报告执行映射不支持，不能更改逻辑 Work 数量来凑一致。

## 3. kernel 关联与参数绑定

`CapturedKernelIR` 包含源 entry、原始/中间/host/device 模块的完整性摘要、捕获边界、pass 记录、有效配置和一次捕获标识。`DeviceExecutionContext` 只绑定一个已明确关联的中间 kernel/launch 与最终 device kernel，不持有 operation_id 映射。

使用同次 lowering 的最终 host 调用、device global_symbol 和实参/形参关系建立 kernel 级关联。固定 `split_host_device.cc:396` 在拆分阶段以新 GlobalVar 建立实际调用，但最终 `lower_device_kernel_launch.cc:355–390` 已将跨 target 调用改为 `tvm_call_packed(StringImm(global_symbol), device_args..., launch_args...)`。提取器按精确符号关联同模块device函数，以该函数params数量拆分device实参，再按 `tirx.kernel_launch_params` 顺序解释launch实参（含cluster标签及最后的dynamic shared标签），核对数量、类型、目标和表达式替换。不能在最终host里只寻找GlobalVar调用，也不能把任意call_extern或同名字符串当launch。必要的中间GlobalVar证据只能来自同一次捕获，不能补跑lowering。

必须检查最终 host 调用关系，不能按名字相似度、函数排列顺序或唯一 WGMMA 推断。仅一个源 launch 和一个被调用 device kernel 时可在完整同次模块证据下确认。多源/多 device/multiple launch 先枚举关系；当前单 kernel profile 若不能唯一选择完整逻辑范围，明确 unsupported/ambiguous，不能任选第一项、合计 unrelated shared 或把整个逻辑 DAG套在一个子 kernel 上。显式 device 名只负责选择，不能补造缺失的逻辑归属证明。

最终 device 参数可能重排或替换为 descriptor，不能拿源参数下标直接套 device 参数。仅通过 host 调用实参替换和已验证的 scalar/shape 参数关联解释 grid/shared 的符号表达式；未知 descriptor 相关转换或自由变量给出具体 unresolved 原因。保留表达式、外部参数身份、解析值及输入摘要。

统一准备对象保存原始中间 SourceDAG、prepared SourceDAG、binding_context、有效 parameters/input_values/buffer shapes 和执行环境。factory 的构造参数不全部当成 TIR 内部变量绑定；model_parameters、runtime scalar/shape、input_values 同名同义可合并，不同值明确拒绝。外部参数不得冒充线程、CTA、循环轴（原名及现有小写别名），即使没有 R2a 请求也检查。合法源参数与内部轴存在名称碰撞时使用可证明的参数身份或显式拒绝，不按名称覆盖内部轴。后续输入改变必须从原始中间树重新 prepare；依赖 specialize/lowering 的输入改变必须重新 capture。不得继续消费旧 truth/extent、旧观测或旧 execution plan。

## 4. 执行环境字段与共享内存证据

建议 `DeviceExecutionContext` 的字段按以下关系组织并参与正式序列化/摘要，不建立可任意手填“已验证”的可信开关：

| 内容 | 来源与消费规则 |
|---|---|
| device kernel ID、source launch ID、关联证据 | 同次 host/device IR 的调用关系；消费者核验 capture/config/input 摘要 |
| grid/block/threads、cluster/launch 约束 | final `thread_extent`、launch attrs/调用实参；typed AST 提取，与 body thread bindings 交叉核验，threads 为 block 三维乘积 |
| dynamic allocation pools | 按真实 allocation 身份、scope、dtype、extent、字节数记录；别名/偏移只用于归属校验 |
| independent static allocations / barrier allocations | 真实独立分配只计一次，保存 scope/dtype/extent/声明字节及分配条件；已包含在池中的不重复加 |
| mechanism presence | 明确 IR intrinsic/typed extern 实例与 device kernel 归属；可列 WGMMA，表示该 kernel 出现此机制，不代表所有 contraction 的机制 |
| status/provenance | captured/resolved/unresolved/conflicting，配置/输入/完整性摘要、边界、原始表达式，不能只给一个总数 |

固定源码事实（`../tilelang-v0.1.12-source`，本次只读核验HEAD为`2d63708c8ad57196051c4636a1167c5453c73a48`且工作区干净；实施清单还须确认实际安装构建与该源码对应）：

- `tilelang/engine/lower.py:259` 的 `lower_to_host_device_ir` 运行正式 pipeline 后直接返回 host/device IR；`lower()` 即使 enable_device_compile=False 也进入代码生成，因此公共捕获不可调用后者。
- `tilelang/cuda/pipeline.py:213,224` 先 SplitHostDevice 后 MergeSharedMemoryAllocations，最后还有 LowerDeviceKernelLaunch/PersistThreadblock；“最终”以函数返回结果为准，不能把 MergeShared 后的中间点误称最终。
- `src/transform/merge_shared_memory_allocations.cc:61,68,1609` 将 `.dyn` 池和空 tag 的 static shared 分开收集；`shared.barrier`/`shared.cluster_barrier` 不进入这两个集合。static merge 由 `tirx.merge_static_smem` 决定，需按最终实际 allocation 计数。
- `src/cuda/transform/lower_shared_barrier.cc:62,100` 处理 barrier 初始化，归档最终 IR 仍保留独立 barrier allocation。固定 codegen 实现 `src/cuda/codegen/codegen_cuda.cc:1475,4842` 将 plain shared/barrier 生成为独立 shared 声明，dynamic 为 extern shared；头文件规定前者 16 字节对齐，后者声明为 1024 对齐。这是读取编译器实现，不是读取生成 CUDA。对齐要求不等于每 CTA 固定消耗 1024 字节，最终硬件分配还可能有后端 padding/rounding。
- `src/transform/lower_device_kernel_launch.cc:175` 的 DeviceInfoCollector 仅接受一个真实 `.dyn` allocation，按 extent 和 dtype bytes/lanes 求 size，`:291` 保存 dynamic size 属性。本固定后端出现多个真实 dynamic pool 应拒绝，不尝试自行合并；数据结构可保留池列表，但不能暗示本轮支持多池CUDA launch。实现须交叉核验 `dyn_shared_memory_buf`、真实池及 launch 参数；属性与池不一致不能取较大/较小者蒙混通过。dynamic=0 仅在完整函数及launch证据证明无动态分配时成立；属性缺失不自动等于 0。第一版仅接受已核验的标量整字节dtype（如合并pool的uint8、barrier的uint64及普通float16/32）；vector、int1/int4、float4等明确unresolved/unsupported，除非分别按固定实现完成验证。`codegen_cuda.cc:4804–4838` 存在压缩/展开存储规则，不能直接套标量逻辑buffer计数公式。

归档 `../gemm-lowering-inspection-20260921/*/08-final-device.tir.py` 的可复核事实：

| 归档配置 | threads | dynamic pool bytes | 独立 barrier 声明 bytes |
|---|---:|---:|---:|
| manual-02 GEMM sm_90 | 256 | 98304 | 6×8=48 |
| automatic-01 GEMM sm_90 | 384 | 98304 | 6×8=48 |
| gqa-01 D64/sm_90 | 384 | 98304 | 9×8=72 |
| sum-01 | 128 | 32768 | 0 |
| gelu-01 | 128 | 0 | 0 |

Sum 的 shared input 和 workspace 都指向同一 pool 的 offset 0，故 dynamic 为 32768，不能再加逻辑 shared、workspace 或各个 decl_buffer。自动 GEMM 的输出与输入 a 也复用同一 pool 区间。上表 barrier 是分配声明字节，不是已知实际 static allocated bytes；不能用 98304+72 声称 GQA 的真实硬件总分配。D64/sm_90 归档不能替代正式四代表 D128/sm_90a 的同次证据。

独立 static/barrier 求和仍可能不反映后端对齐、互斥分配/生存期和额外隐藏存储。可解析的明确独立分配进入 IR 声明总量；条件/别名/范围无法证明时保留 unknown，正式容量估计不能假称精确。不通过 init/wait 次数计算 barrier 字节，不把 barrier ID 个数当硬件 CTA barrier 限额。

## 5. 来源优先级与 TileSight 消费

同一字段的优先级是：已通过身份和配置验证的 runtime 观测；最终 device IR 的编译事实；明确标记的源码估计/建模假设。它不是逐字段任意拼装不同 kernel 的值，也不能以“优先级高”忽略冲突。

正式 captured 路径以 device grid/block、去重 dynamic pool 和独立 static/barrier 声明作为 `source_launch_residency` 的资源输入。旧 source launch/shared 声明保留用于逻辑分析和对比，不再参与这条路径的物理分配求和。纯 source 低层诊断仍可保留明确标记的 estimate，但正式入口 capture 失败不能自动切回该路径取得 complete。

执行环境消费者必须统一，而逻辑域消费者保留其语义：`native.py` 的 static/serialized/persistent launch adapter（如`:756,886,1800`）、`source_pipeline_classes.py` 的 cluster消费、runtime manifest等使用同一已解析环境；`source_occurrences.py:119`、CTA census等读取logical grid的用途逐项检查，不能全局替换所有`semantic.launch`。没有已验证物理/逻辑映射的分支明确不支持；不能只修改驻留helper却让另一native路径仍提交旧线程数或默认cluster。每个实际启用分支都需对应的主路径测试。

分开输出 `compiler_ir_shared_bytes`（dynamic 与独立声明之和）、`model_shared_margin_bytes`、`modeled_shared_capacity_bytes`、`observed_static/dynamic/allocated_bytes`。为保持既有驻留估计策略，本轮保留现有 1024 字节模型 margin，明确标记为 legacy 保守假设及策略版本；它附加到 IR 声明量，只进入容量估计，不是编译事实、不是 barrier 替代量，也不声称正好补齐后端 padding。已有真实 barrier 必须独立计入；真实观测 allocated/capacity 覆盖时不再额外叠加 margin。改变/移除 margin 是后续有证据的策略修改，不能在此次悄悄调整。

有明确 device WGMMA 时，可直接作为既有 kernel 级 H200 1 CTA 假设的触发证据；记录 mechanism 与该策略为不同层次。原 per-operation `MmaLoweringPolicyEvidence` 仍是原有成本选择的证据，device 存在性不能回填到每个 contraction，不给未证明 operation 新增 exact 标签，也不更换它们的 Timing。完整提取下 absent 与提取不支持的 unknown 分开；捕获后的 device 机制与源 exact 选择矛盾且会影响消费时明确诊断/拒绝相关完整模型，不用源码选择掩盖冲突。混合 WGMMA/其他计算的 kernel 仍只触发既有整个 kernel 驻留假设。

runtime 理论 CTA 上限继续由现有 ObservedExecution 消费，不当 achieved occupancy；实际 registers/static/allocated 可保留观测来源。缺少可消费观测则保留编译事实驱动的基线并解释未应用原因。观测 grid/block、target、kernel 或输入身份发生冲突必须拒绝 joint，不静默返回 baseline 伪装融合成功。频率、utilization、实测 duration 不用于重定价；访存观测保持现有路径、范围和唯一计费检查，local/spill 不塞给逻辑 Phase。

## 6. API、tools 与 runtime 接线

| 调用面 | 实施要求 |
|---|---|
| `model/frontend/entry.py` 与 capture/preparation | builder/JIT 配置保留；公共一次捕获、规范化、kernel 关联、绑定和准备 |
| `model/api.py` 两入口 | 原始 PrimFunc 入口也经过公共 capture；接收明确 compile request 或已验证捕获产物，避免再次 lowering；profile 保存 prepared 上下文及 provenance |
| `source_profile.py`、公开 `api.py`、`source_cli.py` | 透传统一 target/config/input 及失败边界；默认正式主路径，不新增隐式 source-only 分支 |
| `examples/python_api.py`、例子运行/报告工具 | 用公开入口运行实际 case，报告 device 环境与逻辑来源；builder JIT 配置不丢失 |
| `tools/scan_middle_ir.py`、`tools/tileops_cases/core.py:profile_case` 及扫描调用者 | 移除私有 capture/normalize/model 调用链；case adapter 交付同一 resolved builder/prim/config 给正式入口；保留 inventory、并发、超时、逐阶段日志和原case输入 |
| `runtime/.../joint.py` prepare_manifest/load_profile/context/run_joint | 共同调用公共 preparation，manifest 无需计费但使用相同中间 IR、device环境及bindings；joint baseline和观测重算复用同一 prepared 对象，不再重新 get_tir/prepare；execution plan 与实际 native 消费关系保持 |
| runtime identity/receipt/associate 与驱动配置 | manifest 格式升级，加入 compile/capture/kernel/输入证据；实际 driver 编译配置/输入与新manifest同配置核验；旧版本不直接授权新 compiled 路径 |
| model codec/SourceDAG/profile/report/观测 digest | 执行上下文贯穿序列化、bundle/上下文验证和缓存失效；报告列明事实/假设/观测及选择原因 |

实施时须用调用图搜索覆盖上表 wrapper 的实际调用者，避免只改名义入口；测试直接证明各入口调用公共 capture/preparation，不将“共用 native 后端”当成相同主路径。

## 7. 身份、缓存与观测复用

分别记录可重复配置身份、完整产物校验和进程内对象证据。不能仅以 source_file_hash、kernel_id、TVM 原始结构 hash、函数名或打印 TIR 当跨进程真实性证明。当前 `runtime/source_identity.py` V2 的固定 identity keys 不含完整 compile/device 绑定，应显式版本升级并同时更新 validator/receipt/request/driver；不把新字段悄塞入 V2 绕开旧合同。

配置身份至少包含 source/dependency 内容摘要、builder符号及选中结果、factory/specialization、输入scalar/shape/dtype、target/host、完整有效pass配置及flags、编译器构建身份、归一化/提取/策略版本。模型 input_values、观察输入、TileSight revision/arch 与已prepared条件进入分析缓存身份。原始、中间、host/device产物各有完整性校验并有同次关系；缓存只整体复用匹配的捕获组合，不混配两次 lowering。

跨进程稳定归一化必须保留结构、变量绑定、布局和target语义，不能为了摘要稳定删除 layout_map、同步或来源字段。已有跨 fresh capture 摘要变化是已知问题：稳定性没有被针对性证明前，不打开跨进程 capture 缓存，也不根据近似文本接受观测；进程内复用仍可实施。持久缓存写入使用完整成功记录和原子提交，失败/partial记录只作诊断，不作为 complete命中；schema/config/inputs/版本变化失效。

旧 runtime 观测默认只读报告。若其保存的 source、builder/input、实际 target/flags/pass配置、compiler身份、driver receipt 与kernel选择已足以重建新身份，则通过明确迁移器生成可审计关联记录，再由新validator验证后复用；缺证时写清具体缺项，不重解释为同配置。新鲜 CPU lowering 可用于补充当前模型证据，但不能证明旧 runtime 使用了缺失的编译配置。禁止复用仅形状/名称相同的 D64/sm_90 观测给 D128/sm_90a。计划阶段不重新采GPU。

## 8. 实施顺序与验收

1. 冻结输入和入口清单，补齐公共 capture/preparation、compile request 和 kernel关系合同。以小CPU lowering fixture证明一次builder/一次lowering、正常完成和配置保真，再独立审查。
2. 增加执行环境提取、分配去重、输入绑定及序列化验证；随后接既有驻留owner。先保存旧估计与新IR输入逐项对比，再解释容量/latency变化，不修改系数追旧数值。
3. 同一批更新正式API/CLI/examples/tools及runtime manifest/joint/identity/driver配置传递。未完成此步不能宣称新主路径上线。检查所有成本消费者及观测校验共享上下文，不漏直接finite/periodic/传入projection的R2a检查。
4. 合并跑一次针对性测试和精确四代表正式入口回归，独立代码审阅后再跑一次全仓正式扫描。全仓扫描是本方案的最终实施验收步骤，此文档会话不执行。异常允许分类记录，不能以绕开公共入口提升成功数。
5. 正式入口与runtime/joint验收通过后形成验证报告；未取得可复用runtime观测的代表例须标记joint未验收，不能用fixture或旧145 tests代替实证。如确需新GPU采集，另列必要范围与授权，不在本次计划中执行。

针对性测试应覆盖真实风险，至少包括：

- 单/多device kernel、IRModule调用helper/模块属性保留、最终packed launch ABI（device实参数量及launch tag顺序）、参数重排、符号grid绑定、重复检查点、lowering后段失败、无target/配置冲突；多kernel选择不能借全源DAG冒充子kernel。
- Sum动态pool别名只计32768、GEMM 98304及独立48B、GQA D64示例72B、static merge开关、无shared、allocation/attr矛盾、未解析extent、local数组不计入shared/寄存器。
- 一个kernel含WGMMA及普通运算时只产生kernel机制记录和旧1CTA策略；不得生成逐操作确切选择或TMA arrive证明。
- 原始/小写内部轴冲突、runtime scalar与factory冲突、shape冲突、prepared输入变化和缓存错配明确拒绝；R2a active/unknown拒绝、inactive正例及原显式arrive/普通copy正例保留。
- API/CLI/examples/scan/profile_case/prepare_manifest/joint确实使用相同公共边界；同一请求的执行环境、Work、绑定和identity一致；joint内部没有重复lowering/prepare，不复用失效plan。
- 新旧manifest、receipt配置变更、sm_90与sm_90a、shape/pass/flags/version/input任一变化都触发失效或明确拒绝；完整相同观测正例可用于observed override且不重复加1024。

四代表必须使用原固定配置：手写 WS GEMM FP16 8192³、GQA FP16 S8192 H16 KV4 D128/sm_90a、GELU register-copy BF16 67,108,864、Sum FP16 8192²。本次归档D64仅作提取测试，不代替D128。自动WS GEMM增加执行环境提取正例，但其emit_arrive完整latency保持R2a拒绝；环境complete与semantic/sync/native complete分栏。

全仓验收保存case/snapshot清单、准确分母、各case target/pass/input、实际正式入口、capture/association/semantic/value/sync/cost/native分层状态、异常分类、完整结果摘要和配置身份。新增环境不支持、原有语义不支持、R2a预期拒绝、timeout/import/build失败分开列明；不要求所有历史不支持case突然成功，不删除失败case或改builder让计数好看。对已支持case的退化须解释并审阅。

逐例记录entry/get_tir、lowering、归一化/环境提取、建树、值/Work、TileSight模型和总耗时，CPU分析时间不等于kernel时间；记录GPU执行是否发生。旧145项和4代表证明实验模型回归，不能视为本方案正式API/全仓/runtime联合验收。

## 9. 完成条件与留下的限制

设计完成需独立review会话核对源码和计划、解决阻断意见并单独记录。实施完成需上述公共路径、数据与身份合同、正式例子/全仓及runtime验收材料齐备；仅执行环境可提取不算完成。交付时分别给出捕获、逻辑分析、驻留估计、runtime应用和端到端状态。

仍明确不解决R2b来源关联、真实寄存器/spill、后端精确static padding、未验证persistent/cluster执行映射、逐操作机制归属、全仓所有语义缺口。上述限制不得借“编译事实”标签掩盖，也不妨碍对已有支持配置完成统一正式入口。
