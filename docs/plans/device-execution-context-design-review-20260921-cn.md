# DeviceExecutionContext 统一入口方案：独立设计审阅

日期：2026-09-21。审阅对象：[统一入口方案](device-execution-context-plan-20260921-cn.md)。第 1–4 节记录 v0.1 初稿修正至 v0.2 的审阅；第 5 节补充用户授权的 v0.3 字段回退合同审阅。历史意见按当时范围保留，字段缺证据的最终处理以 v0.3 第 0 节和本文第 5 节为准。

结论：**DESIGN PASS，限定在文档所述统一捕获、执行环境和正式入口改造范围；当前没有剩余设计阻断项。** 这是实施方案通过审阅，不是代码、全仓、runtime/joint 或性能验收通过。R2b 不接线、Stage A 未通过的状态不变。

## 1. 独立核查范围

本审阅由独立 review session 完成。审阅者实读本仓源码、固定 `../tilelang-v0.1.12-source` 实现及已保存 TIR，不以设计者摘要代替源码判断。只新增本文，没有修改产品、测试或方案，没有运行 lowering、全仓测试、GPU、NVCC、生成 CUDA/PTX/cubin，没有 commit/push。

本仓主要核查文件：

- `src/tilesight_for_tilelang/model/api.py`、`frontend/entry.py`、公开 `api.py`、`source_profile.py`、`source_cli.py`、`examples/python_api.py`。
- `tools/scan_middle_ir.py`、`tools/tileops_cases/core.py`、`tools/capture/source_driver_contract.py`。
- `runtime/src/tilesight_tilelang_runtime/{joint,source_identity,associate}.py`。
- `model/backends/tilesight/{source_pipeline_grid,source_pipeline_classes,native,observed_inputs}.py`、`model/graph/transfer_requests.py`，以及 periodic/native/direct finite 的请求检查调用位置。
- 现有 R2a 独立代码审阅报告；其历史测试结果仅作既有边界背景，本轮没有重跑或重新认证该组测试。

固定编译器主要核查文件为 `tilelang/engine/lower.py`、`tilelang/cuda/pipeline.py`、`src/transform/{split_host_device,lower_device_kernel_launch,merge_shared_memory_allocations}.cc`、`src/cuda/codegen/codegen_cuda.{cc,h}`。只读编译器 codegen 实现用于理解存储声明，不读取生成 CUDA。

## 2. 提出意见及闭合情况

| 意见 | 实际证据和风险 | 最终文档处理 |
|---|---|---|
| DR-1：最终 host ABI 不能按 GlobalVar 调用解析 | `split_host_device.cc:396` 在拆分时建立 GlobalVar 调用，但 `lower_device_kernel_launch.cc:355` 起替换为 `tvm_call_packed`，前部是 device 实参，尾部是按 launch tags 排列的实参。只找 GlobalVar 会错过真实最终调用，也无法绑定符号 grid。 | 第 3 节明确精确 symbol、device params 数量、`tirx.kernel_launch_params` 顺序及 cluster/dynamic 标签；检查数量、类型、目标和替换关系，第 8 节补 ABI 验收。已关闭。 |
| DR-2：IRModule 必须保留调用依赖和模块属性 | 当前 `entry.py` 的 `select_primfunc/resolve_kernel_entry` 只返回被选 PrimFunc。若新增 capture 直接沿用，会在 lowering 前丢 helper/global definitions/module attrs。 | 第 2 节明确保留完整原模块和选中 root，以完整依赖 lowering；不能支持时显式拒绝，不静默抽成单函数；无关 root 不自动归属选中 kernel。第 8 节补 helper/属性测试。已关闭。 |
| DR-3：dynamic 池与 dtype 的范围需锁定 | `lower_device_kernel_launch.cc:175` 只接受一个真实 `.dyn` allocation，并按编译器 dtype bytes/lanes 求 launch size；`codegen_cuda.cc:4804` 起有 float4、int4/int1 等不同存储规则。通用逻辑 buffer 字节公式不能覆盖全部类型。 | 第 4 节明确固定后端单动态池、池/属性/launch 三方核验，第一版仅接受已验证的标量整字节 dtype；vector/packed 等未验证类型明确 unresolved/unsupported。已关闭。 |

设计者另补入所有 native/class/manifest 执行环境消费者清单。本审阅核对 `native.py:756,886,1800` 与 `source_pipeline_classes.py:105,158`，确有直接消费旧 semantic launch 的分支；新要求覆盖这些实际提交点，并保留 logical census 的语义用途，避免只改驻留 helper。

## 3. 核心设计判断

### 同一次 lowering 和统一准备边界可行

固定 `lower_to_host_device_ir` 在正式 pipeline 后过滤并返回 host/device 模块，没有进入后端 codegen；`lower()` 即使关闭 device compile 仍会调用 codegen。方案选择前者正确，并要求 pre-LowerTileOp 保存快照后正常继续、后段异常不能因已有快照而吞掉。

当前 scan 在检查点主动抛异常，随后直接建树/prepare/native，确属实验独立路径。公开 API 当前直接处理原始 PrimFunc；runtime `prepare_manifest` 再独立建树，`context` 又 prepare。方案把 capture、归一化、绑定和 prepare 抽为公共入口，同时要求 manifest 与 joint 复用同一 prepared 对象，覆盖了真实断点。examples 和 TileOps adapter 交付 builder 配置的要求也有必要：现 `build_source` 返回 jit/prim，但 `profile_case` 仅传 prim。

最终 host/device 的关联限定在 kernel/launch 层，要求完整同次模块证据、明确参数替换和唯一逻辑范围。多 kernel 无法建立完整归属时拒绝，显式名字只负责选择，不能证明归属。该范围可实施，不依赖尚未通过的逐 operation 来源关联。

### 共享内存事实与 1024 margin 的区分正确

只读归档 `../gemm-lowering-inspection-20260921/` 验证：manual-02 为 256 threads、98304B 动态池、两个 uint64[3] barrier 共 48B 声明；automatic-01 为 384 threads、同样 98304B 和 48B；gqa-01 D64 为 384 threads、98304B 和 72B；Sum 为 128 threads、32768B 动态池，shared input/workspace 同指 offset 0；GELU 为 128 threads，没有 shared allocation。GQA 的符号 grid 还需 host 的 shape 参数绑定，不能只读打印变量名。

`merge_shared_memory_allocations.cc:61,68` 区分 `.dyn` 与空 tag static，barrier 不在两者集合；`codegen_cuda.cc:1481` 对 plain shared/barrier 使用头文件 `:172` 的 16B 对齐，动态声明用 1024B 对齐。声明对齐不能证明实际后端分配总量。

本仓 `source_pipeline_grid.py` 已将 shared 声明求和后加 `reserved = 1024`。方案保留该既有模型策略，同时独立列 compiler 声明、model margin、modeled capacity、observed allocation，不把 margin 叫作编译事实或 barrier 字节。这符合保留 TileSight 策略的边界；真实 barrier 仍单独计入，观测覆盖不重复加 margin。通过设计审阅不表示已证明 1024 是精确 padding、足够覆盖任意隐式存储，或已证明静态硬件总分配。

### WGMMA 与 R2a 的职责没有混淆

当前 `_h200_wgmma_residency_evidence` 从 exact per-operation selection 触发整个 kernel 的 H200 单 CTA 假设。方案允许已关联 device kernel 的明确 WGMMA 出现作为该策略的事实输入，保留原 Timing/资源服务与策略本身；不把该事实写回所有 contraction 的 exact 标签。

`transfer_requests.py` 的 active/unknown 请求拒绝、已证明 inactive 豁免，以及 periodic/native/direct finite 的统一检查仍为正式成本的前置条件。新执行环境不能证明某个 TMA 的 arrive 或 managed copy 的真实协议。方案明确自动 WS GEMM 可 environment complete 而 sync/native incomplete，并要求新旧入口均保留 R2a 检查，未放宽既有合同。

### 身份和 runtime 迁移要求充分

当前 manifest V2 的 `IDENTITY_KEYS` 只有四个固定摘要，receipt 校验依赖该身份视图；driver compile options 只显式支持 pass_configs/compile_flags。方案要求同时升级 manifest/validator/receipt/request/driver，纳入实际 target、flags、pass、编译器、输入和 kernel 关联，不能仅在旧 V2 中塞新字段。

复用对象、稳定配置身份和产物完整性分开记录是必要的。文档拒绝跨 fresh capture 不稳定摘要的近似匹配，稳定性未证明前不启用持久 capture 缓存；允许进程内复用。旧 runtime 默认只读，只有实际保存证据足够并经迁移器及新 validator 才复用；新 CPU lowering 不能倒推旧 driver 的缺失配置。该要求没有假定已有观察全部可以迁移。

## 4. 验收充分性与结论边界

第 8 节覆盖一次 builder/lowering/prepare、后段失败、packed ABI、参数重排、模块依赖、多 kernel、共享池别名/static/barrier/dtype、输入变化、内部轴碰撞、混合机制、R2a 正反例、各入口实际公共路径，以及身份/receipt/cache 失效。四代表固定配置和 D64 归档的用途分开；全仓准确分母、分层状态、失败分类、耗时与 GPU 是否执行均有交付要求。

已支持 case 的退化需要解释和审阅；runtime/joint 缺乏可复用观测时必须保留“未验收”。旧 145 tests、旧四代表结果和本轮静态源码核查均不能替代新正式 API、全仓扫描和 joint 实证。

在 DR-1 至 DR-3 文档修正后，设计可以进入约定的实施与逐阶段独立审阅。剩余工作是落实与验证这些合同；真实寄存器/spill、精确后端 static padding、未验证 persistent/cluster 映射、R2b 和逐操作机制归属不在本次通过范围。

## 5. v0.3 补充审阅：同次中间 IR 的逐字段回退

补充结论：**v0.3 字段选择合同限定 DESIGN PASS，无新增设计阻断项。** 本次仅审阅新增第 0 节及其与原方案的覆盖关系，没有检查正在实施的产品代码是否满足合同，没有运行模型、测试、lowering 或 GPU。本结论不构成产品代码终审、全仓或 runtime/joint 验收。

本修订依据用户最新授权，允许 device 缺证据或当前提取器暂不支持某字段时，使用本次 pre-LowerTileOp 中间树的既有估计。它替代 v0.2 对此类字段缺失的直接拒绝要求，不改变成功同次 lowering、检查点完整及 source/device kernel/launch 唯一明确关联的前提，也不允许返回原始 get_tir 的旧建树路径。

逐字段采用 device 事实或 middle 估计，并记录 device 提取状态、选择值、来源、reason 和证据摘要，可同时保留有证据的字段和暂缺证据字段的可用模型值。环境事实部分完成与逻辑/成本模型状态分开报告，避免把可用模型值标成完整编译事实。grid/block/cluster 的选择仍受原方案物理/逻辑映射合同约束；已有可靠设备证据不能被缺证据回退覆盖，threads 等派生值应与实际选择的 block 保持一致。

shared 回退规则足以防止跨层重复计数：可信 dynamic pool 可保留；独立 static/barrier 只有在中间估计的对应关系及不重叠可证明时才能补入。同一池的逻辑 buffers、别名和 workspace 不能再计一次。无法证明不重叠时，整个 shared 容量输入回退至本次 middle 的既有逻辑估计，已知 device pool 另作事实展示。这是显式选择另一估计口径，不是把 device pool 与全量 middle shared 拼接。1024 margin 仍只计为模型假设；只有 device 信息缺失且 middle 估计本身可解析时才可应用本回退。

device 无 WGMMA 正证，包括 helper 内部未检查，不能作为确定不存在 WGMMA 的反证。沿用原中间层 per-operation 选择触发既有 kernel 级单 CTA 假设符合此次授权，不增加每 operation 的 device exact 标签，不更换原 Timing，不生成 TMA arrive 或 managed copy 协议证据。实际可靠证据之间存在矛盾时仍进入冲突处理，不能把冲突重新命名为未提取。

以下硬边界仍成立：lowering 异常或检查点不完整；多 launch 归属不明；host/device launch、dynamic 属性与真实 pool 的矛盾；输入/target/pass 配置冲突；改变 prepared 输入却继续消费旧准备结果；必要中间 Work/结构不可解析。合法输入变更仍须依原方案重新 prepare，影响 lowering 的变更还须重新 capture。R2a active/unknown 请求继续拒绝完整同步/latency，已证明 inactive 的豁免保持；R2b 未接线状态不变。

manifest/cache 保存字段选择来源和 reason，同时保留观测、编译事实和中间估计的区别，足以避免 fallback 值被误当编译验证身份。该修订不放宽旧观测迁移、receipt 核验或观测冲突拒绝合同。新增验收覆盖同 kernel 混合字段来源、shared 整组回退与不重复计数、WGMMA 无正证时沿用中间假设，以及全部硬错误与 R2a 拒绝边界。上述均为后续实现必须验证的要求，本次未认证其实现结果。
