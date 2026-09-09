# IR/Python 到 TileSight H200 的轻量接入计划

> 状态：Stage 0–5 已完成；Stage 6 已完成 Python API、独立命令、JSON
> 结果和 wheel 隔离安装，HTML 展示留待后续产品报告整合
>
> 范围：首轮只验证单 kernel 的 GEMM 与 Attention
>
> 硬边界：不读取 generated CUDA、PTX、cubin、SASS 或 nvcc/ptxas/cuobjdump 元数据；不建立本项目自己的性能 cost model；所有数值成本来自 TileSight 正式仓库自带的 H200 模型与定标结果。

## 0. 当前实现结果

当前正式数据流为：

```text
Python 文件与参数
  → get_tir()
  → SemanticProgramTree
  → SourceDAG
  → TileSight 官方 H200 operation/cache 能力
  → TileSight Timing
  → TileSight PeriodicDAG
```

通用 DAG 负责计算循环的 II。完整网格的 GEMM 和 Attention 时间分别由 TileSight
自带的 general GEMM 和 FA3 组合模型负责。两种结果在同一份 JSON 中分别保存来源，
不会混写成一条推导链。

公开入口为：

```python
profile_source_file(...)
profile_source_primfunc(...)
```

安装后的命令为：

```bash
tilesight-tilelang-source FILE:FUNCTION \
  --factory-args @factory.json \
  --specialization @specialization.json \
  --output report.json
```

结果文件是唯一数据通道。入口不解析 TileLang、TVM 或 TileSight 的日志；第三方异常
在 `source_profile` 边界记录为稳定错误对象。

在 183 的 H200 环境中，固定 TileSight commit
`48e4158459bee5df830ae4ab7dda541edaa3dc4d`，首轮结果如下：

| 测例 | 通用 DAG 最短 II | 通用 DAG 最长 II | TileSight 完整 kernel body |
|---|---:|---:|---:|
| GEMM 8192×8192×8192 | 0.580 µs | 0.615 µs | 1594.230 µs |
| Attention，B=1、H=16、S=8192、D=64 | 0.571 µs | 0.680 µs | 431.226 µs |
| GQA，B=1、H=16、KVH=4、S=8192、D=64 | 0.571 µs | 0.680 µs | 431.226 µs |

GQA 与普通 Attention 在该 TileSight 版本中返回相同结果。这是官方 FA3 组合模型在
当前参数下的行为，adapter 不改写该数值；报告保留 `kv_heads` 输入，供后续上游模型
审计。Attention 源图中的 softcap 会进入通用 DAG，但官方 FA3 完整 kernel 模型不消费
softcap，报告会明确列出这项语义差异。

当前合同测试共 11 个测试和 11 个子测例，通过以下事实：大尺寸 GEMM、Attention、
GQA 均能得到结果；TileLang 编译、物理信息提取、CUDA 设备查询和本项目旧 cost loader
被测试替身禁止调用后，8192³ GEMM 仍能完成；JSON 可稳定复算。wheel 已在隔离环境、
仓库目录之外安装并完成同一 GEMM 请求。

## 1. 这次调整解决什么问题

此前正式入口把“生成完整物理执行报告”和“调用 TileSight 得到结果”绑在了一起。即使 TIR 中已经有完整的计算、访存和依赖关系，程序仍会继续编译 CUDA，读取寄存器、shared memory、occupancy 等物理信息，再进入本项目自己的 calibration 与 Phase cost 路径。

新的交付目标更窄：

1. 用户指定 TileLang Python 文件、函数名和参数；
2. adapter 只读取 Python 层显式参数和 `get_tir()` 返回的 TIR；
3. 从 TIR 建立通用的计算与依赖 DAG；
4. 将每个 semantic work 投影到 TileSight 正式仓库已有的 operation 和 H200 capability 接口；
5. 将 TileSight 返回的 resource service time 绑定到 DAG phase；
6. 只使用 TileSight 仓库自带的 H200 数据与计算函数；
7. 先让大尺寸 GEMM 和 Attention 稳定得到有限、可解释的 II 与 latency。

首轮不要求抽出的源 DAG 与 TileSight 官方示例逐节点同形。需要保证的是：每一个送给 TileSight 的节点都能追溯到源 DAG 的事实，且 TileSight 输入满足其正式接口合同。结构一致性可在后续作为精度和可维护性问题继续研究。

## 2. 一条 DAG 主路径，两类首批样例

GEMM 和 Attention 不是两套解析器。两者共用以下路径：

```text
Python kernel + 显式参数
        |
        v
kernel.get_tir(...)
        |
        v
SemanticProgramTree
  - 操作及工作量
  - buffer 与读写
  - 循环、条件和线程绑定
  - 同步、数据依赖和状态依赖
        |
        v
SourceDAG
  - phase
  - dependency
  - periodic region
  - carry / pipeline buffer
        |
        v
TileSightWorkProjection
  - 保留来源映射
  - 生成 SemanticOpSpec / Work
  - 不补造 CUDA 物理事实
        |
        v
TileSight 官方 H200 capability binding
  - workload / throughput
  - bytes / bandwidth（以正式仓库已有实现为准）
        |
        v
TileSight Phase Timing + DAG scheduler
        |
        v
periodic II / phase schedule / assumptions

Python/TIR 中的 whole-kernel shape/grid 参数
        |
        v
TileSight 官方 general GEMM / FA3 composite outer model
        |
        v
finite/grid kernel-body latency / breakdown / assumptions
```

两条结果共享同一份 Python/TIR 来源和 provenance，但有不同 owner：通用 DAG 拥有 periodic II，官方 composite outer model 拥有完整 kernel-body latency。

首批选 GEMM，是为了验证规则的 load–MMA 软件流水；选 Attention，是为了验证两个 GEMM、softmax、循环携带状态和跨迭代依赖。两者共同验证 DAG，而不是只验证专用函数调用。

### 2.1 两个图为什么可以不完全同形

`SourceDAG` 是源程序事实，必须尽量忠实。`TileSightInputDAG` 是模型输入，需要满足 TileSight 的 Phase 与 PeriodicDAG 合同。二者之间允许：

- 合并连续且没有可见调度边界的标量操作；
- 将一个复合 tile-op 展开成 TileSight 所需的 load、compute 等 work 节点；
- 将同时含多类资源的源码区域按有向依赖拆成单资源 phase；
- 规范 phase、actor 和 buffer 的稳定标识；
- 只选取与被调用模型相关的周期区域。

但不允许：

- 改变依赖方向；
- 丢失影响 II 的循环携带依赖；
- 编造源程序中不存在的复用、并行或重叠；
- 使用 CUDA 产物反推参数；
- 为得到数值而回退到本项目的旧 cost provider。

每次投影都要产生一份映射记录：`TileSight phase -> source phase/operation IDs -> 使用的参数 -> 假设`。

### 2.2 TileSight 已有数值能力抽象到了哪一层

TileSight 当前的抽象 cost 接口是：

```python
class CostOracle(Protocol):
    def resolve(self, phase: Phase) -> Timing: ...
```

因此，DAG 调度器本身只消费 phase、依赖和 `Timing`，不要求知道整个 kernel 是 GEMM 还是 Attention。

截至本台账审计的 TileSight 正式仓库 `48e4158459bee5df830ae4ab7dda541edaa3dc4d`，已有能力分为以下几层：

| 层级 | TileSight 已有对象或函数 | 能做什么 | 当前边界 |
|---|---|---|---|
| semantic operation | `ElementwiseOpSpec`、`ReduceOpSpec`、`GemmOpSpec`、`SemanticOpRegistry` | 表达 shape、dtype、operation mix 与工作量 | 不负责 cache、occupancy、wave 或 launch |
| H200 capability | `H200_SXM().set_to_microbench()` | 提供 Tensor/CUDA/SFU 吞吐与 DDR/L2/SMEM 带宽、容量等 | 是正式仓库内的 H200 数据，不是本项目 calibration |
| compute throughput binding | `bind_work_throughputs(op, arch)` | 将 semantic work 绑定到 engine，计算基于整机吞吐的资源下界 | 没有 CTA/SM/wave 上下文，不能直接作为 Phase `Timing` |
| per-SM operation cost | `hw_usage_from_resources()`、`make_op_group()` | 将资源量和整机 capability 转成 per-SM service，并由 `OpGroup` 给出官方组内 overlap latency | 位于旧 pipeline 模块，不是 new API 的稳定公开入口；当前公式固定使用 FP16 Tensor/FP32 CUDA 字段 |
| phase timing | `Timing`、`ResourceTiming`、`CostOracle.resolve(phase)` | 表示 phase 完成时间和资源服务时间 | 当前通用默认 `StaticTimingOracle` 只能读已有 Timing |
| periodic DAG | Phase、dependency、resource sequence、pipeline buffer、carry | 搜索 II 与调度顺序 | 前提是 phase timing 已有来源 |
| composite model | general GEMM、FA3、FA4 adapter | 组合 cache、occupancy、边界、wave 等完整模型 | 输入合同较专用，不是通用 Work model bank |

`bind_work_throughputs()` 的输出不能直接作为 Phase 时间。它使用整机吞吐，而 DAG 中的 phase 通常属于一个 CTA/SM 的调度工作单元。TileSight 的 `Timing` 还明确区分：

```text
ResourceTiming.service_time  # 资源被占用多久
Timing.latency               # operation 何时完成
```

二者并不总相等。官方 FA3 示例中的 TMA 就是 `8 ns service / 80 ns completion latency`。

首轮正确连接是：

```text
SemanticOpSpec / semantic resource demand
    -> bind_work_throughputs() 做 dtype/engine/整机能力审计
    -> TileSight 官方 hw_usage_from_resources()/make_op_group()
    -> per-SM HardwareUsage + OpGroup latency
    -> Timing(latency=official_op_group_latency,
              resources=official_per_resource_services)
    -> Phase
```

这里的空间尺度转换和多资源 `max` 规则都来自 TileSight 官方代码，不由 adapter 重写。因为相关函数目前位于旧 pipeline 模块，Stage 1 必须固定 TileSight commit 与符号路径，或推动上游提供等价公开 wrapper。

首轮 `max_util` 不由 adapter 发明：调用固定 commit 的 `hw_usage_from_resources()/make_op_group()` 时使用其官方默认值，并在 provenance 中记录“取自官方 callable default”及解析出的实际值。若上游默认值改变，compatibility gate 必须先失败并要求重新审阅。

实施 Stage 1 时的可执行探针已校正一项旧判断：当前固定 commit 中，`HardwareUsage.total_full_overlap` **已经把 `l1_5_time` 纳入**组内 completion 的最大值。因此首轮可以直接使用官方 OpGroup 对 L1.5 service 的 overlap 语义。这项行为必须由 capability ledger 的运行时探针固定；上游代码若改变，compatibility gate 应失败，而不是继续依赖这段文字。

多资源 operation 的拆分必须尊重源语义：

- TIR 已证明内部存在先后依赖时，按真实依赖拆分；
- TIR 只证明它是同一个不可再分 operation 时，保留一个多资源 phase，并使用 TileSight 官方 `OpGroup` completion/overlap；
- 官方 capability 只返回独立 service、没有 completion 语义时，该 phase 为 unsupported，adapter 不自行选择 `sum` 或 `max`。

当前 compute binding 的具体覆盖不是“任意指令”：

| semantic input | TileSight 生成的 work | H200 直接可用的主要能力 | 仍需显式处理的边界 |
|---|---|---|---|
| `make_gemm()` / `GemmOpSpec` | tensor work，语义 FLOPs 通常为 `2*M*N*K` | 首轮 Phase provider 只接受 FP16 Tensor | BF16 暂不支持；后续只能通过显式、可审计的 TileSight `BF16 -> FP16` alias 开启 |
| `make_elementwise()` / `ElementwiseOpSpec` | 每类标量操作一个 `ScalarWorkSpec` | `bind_work_throughputs()` 可查询多种 CUDA dtype；首轮 per-SM Phase provider 只接受 FP32 arithmetic | `hw_usage_from_resources(cuda_flops=...)` 固定使用 FP32 CUDA capacity，FP16 CUDA work 不得送入该 provider |
| `make_reduce()` / `ReduceOpSpec` | map work、reduce work 和 collective work | 可绑定到支持 dtype 的 CUDA throughput | shuffle/barrier 等不因属于 reduce 就自动获得成本 |
| engine=`sfu` 的 scalar work | SFU work | 首轮显式启用 TileSight `allow_dtype_agnostic_sfu=True`，使用 `arch.sfu_flops` | 报告 `legacy_dtype_agnostic`、低置信度和官方 capacity 来源 |

`bind_work_throughputs()` 的输出是每个 `ScalarWorkSpec` 对应的 `WorkThroughputBinding`，其中包含原 work、吞吐解析结果、使用的 architecture 字段、fallback 和基于整机 capacity 的 `service_time_s`。它适合做类型化能力查询与交叉核对，不单独拥有 Phase Timing。

### 2.3 官方 capability 目录，而不是 kernel family 路由

本项目需要一个只描述和调用 TileSight 正式能力的目录。它不是新的 cost model，也不保存任何本地定标数值：

```python
TileSightCostCapability(
    capability_id="tilesight.per_sm_op_group.v1",
    subject_scope="semantic_operation",
    accepted_operation_kinds=("elementwise", "reduce", "gemm"),
    required_facts=("shape", "dtype", "operation_mix", "engine", "resource_demand"),
    official_callable=(
        "tilesight.tilesight_new_api.bind_work_throughputs",
        "tilesight.fused_op_pipeline_wave.overlap_analysis.make_op_group",
    ),
    output_kind="phase_timing",
    spatial_scope="per_sm",
    completion_semantics="official_op_group_overlap",
    required_context=("arch", "max_util"),
    overlap_policy="tilesight_op_group_max",
    packaging_scope="source_checkout_internal_api",
)
```

目录需要记录：

- 接受哪一种 TileSight semantic object；
- 必需字段、支持的 dtype/engine 与明确 fallback；
- 返回的是 resource service、phase timing、periodic II 还是 whole-kernel latency；
- 数值的空间尺度是 whole-device、per-SM、per-CTA 还是 whole-grid；
- 返回的是 service-only 还是 operation completion latency；
- 所需的 occupancy、active-SM、utilization、wave 等上下文；
- 多资源 overlap policy 与代码 owner；
- 该能力是否随普通 wheel 发布，还是只存在于源码 checkout；
- 实际调用的 TileSight module、symbol 与 commit；
- 哪些 DAG node 被覆盖，哪些没有覆盖。

首轮正式主路由是：

```text
SourceDAG operation
    -> 匹配 TileSight semantic operation contract
    -> 调用官方 H200 capability 与 per-SM operation cost
    -> 形成 Phase Timing
    -> 通用 Periodic DAG
```

general GEMM、FA3/FA4 等 composite provider 也需要登记。它们不替代通用 DAG，但首轮拥有另一种结果：

- 通用 DAG 正式给出 periodic II；
- 官方 general GEMM/FA3 composite provider 正式给出 finite/grid kernel-body latency；
- 两个结果分别记录 owner 和输入映射，不能混写成同一条推导链。

原因是 TileSight `model_native()` 当前不推断 `physical_grid < work_grid` 的 persistent scheduler；`native_periodic` GEMM 也不提供完整 grid latency。首轮既要求 Attention latency，就必须使用 TileSight 官方 composite outer model，或降低交付目标为只报告 II。本计划选择前者。

这次接入不实现新的通用 cost bank，不复制 TileSight 公式，也不保存另一套 H200 数值。若 semantic work 无法绑定到 TileSight 的已有 capability，则必须显式呈现 unsupported。

## 3. 当前正式入口的实际链路

当前 `profile_primfunc()` 的主要步骤如下：

| 顺序 | 当前步骤 | 当前主要输入 | 是否依赖 CUDA 或更低层产物 | 新路径处理 |
|---|---|---|---|---|
| 0 | 加载用户文件/factory | Python module | 用户代码可能自行调用 `torch.cuda`、分配 tensor 或运行 benchmark | 首轮只接受 import/factory 无 GPU 副作用的分析构建文件 |
| 1 | 请求解析 | Python 参数、PrimFunc | 否 | 保留 |
| 2 | semantic 分析 | TIR | 否 | 保留 |
| 3 | `TileLangCompiler.compile()` | PrimFunc | **是**：触发 TileLang/CUDA 编译 | 跳过 |
| 4 | 编译产物采集 | generated CUDA、PTX、cubin | **是** | 删除出新路径 |
| 5 | 物理信息提取 | CUDA pattern、ptxas、cuobjdump | **是** | 删除出新路径 |
| 6 | schedule resolution | semantic tree + physical overlay | **部分依赖**；没有 overlay 会标为 partial | 改成 semantic DAG 可以独立闭合 |
| 7 | device query | CUDA device | **是** | 不作为建模前提；架构固定为 TileSight H200 |
| 8 | 本地 calibration 选择 | 本项目 calibration pack | 否，但违反新范围 | 删除出新路径 |
| 9 | readiness | graph + 本地 cost requirements | 间接依赖前述物理信息与本地 cost | 拆成 DAG 完整性和 TileSight 输入完整性 |
| 10 | Phase cost | 本项目 component registry、calibration | 否，但违反新范围 | 由 TileSight 官方 semantic-work capability binding 替代 |
| 11 | TileSight 调度 | TileSight IR + Timing/oracle | 否 | 保留，成为唯一数值模型 |
| 12 | 报告 | 全部中间结果 | 当前会期待物理与本地 cost 证据 | 为新路径定义精简且可追溯的结果 |

### 3.1 当前明确依赖 CUDA/编译产物的代码边界

以下边界必须在新入口中不可达，而不仅是“结果不用”：

| 代码边界 | 当前行为 | 依赖内容 |
|---|---|---|
| `vnext_api.py -> TileLangCompiler.compile()` | 编译 PrimFunc | TileLang CUDA toolchain |
| `compiler.py` | 导出 PTX、运行 ptxas、生成 cubin | PTX、cubin、ptxas 日志 |
| `compiler.py` | 运行 cuobjdump | cubin resource usage |
| `physical_overlay.py` | 建 physical overlay | generated CUDA 与 binary metadata |
| `physical_extractor.py` | 识别 launch bounds、warpgroup 寄存器策略、WGMMA mode | generated CUDA |
| `physical_extractors/tilelang_cuda.py` | 识别 actor、指令、内存与编译约束 | generated CUDA 与 host/CUDA 代码 |
| `device.py` | 查询实际 GPU | CUDA runtime/device |
| `gpu_registry.py -> PhysicalArchLimits` | 用本项目物理限制构造 H200 profile | 本项目物理层配置 | 新路径直接构造 TileSight `H200_SXM().set_to_microbench()`，不经过本项目 GPU registry |
| `profile_file()` 的模块执行 | 执行用户 Python module/factory | 取决于用户代码，可能触发 CUDA | 首轮输入合同禁止 import/factory 的 GPU 副作用，并在无 CUDA 环境验证 |

首轮测试要对这些入口做调用拦截：只要其中任何一个被调用，测试立即失败。这样才能证明“没有使用”，而不是从报告中猜测。

## 4. 信息替代总台账

| TileSight 所需信息 | 当前来源 | IR/Python 替代来源 | 首轮策略 | 信息损失与报告方式 |
|---|---|---|---|---|
| GPU 架构与 H200 峰值/定标 | 本地 GPU profile + device query + 本地 calibration | TileSight `H200_SXM` 及其自带结果 | 固定使用 TileSight 官方 H200 配置 | 报告 TileSight revision 与架构对象；不声称验证了当前机器 |
| grid | semantic TIR，部分由 host/CUDA 复核 | TIR block binding 与 Python specialization | 直接使用 concrete semantic grid | 动态值未绑定时报输入不完整，不编译求值 |
| block threads | CUDA `__launch_bounds__` 优先 | TIR thread binding；必要时读取 Python 显式 `threads` | 用 TIR 具体值；Python 只用于参数绑定/交叉检查 | 不表示 lowering 后额外插入的物理线程 |
| residency / CTA per SM | 编译后寄存器和 shared-memory occupancy | 无等价静态事实 | 交给 TileSight `residency="auto"` | 明示为 TileSight 模型假设，不报告为 TileLang 编译事实 |
| producer/consumer 物理 warp 编号 | generated CUDA 分支 | 不替代 | 只保留 semantic actor 角色 | 不报告物理 warp specialization |
| 寄存器数与 spill | runtime attributes、ptxas/cuobjdump | 无 | 不提供 | 首轮不用于模型输入或完整性 gate |
| static/dynamic shared bytes | cubin/host/CUDA | TIR shared buffer shape、dtype、lifetime | 只在 TileSight 接口需要时计算 semantic footprint | 不声称等于最终分配量 |
| WGMMA SS/RS 最终指令形式 | generated CUDA/SASS | TIR gemm operand scope 与 TileLang tile-op 参数 | 只表达 semantic operand placement | 通用 throughput binding 不要求最终指令形式；只有可选 composite provider 强制要求时才拒绝 |
| phase 顺序 | compiled order witness | TIR statement order、同步和数据依赖 | 建 SourceDAG；由 TileSight 搜索允许的 resource order | 不宣称预测 nvcc 最终 issue order |
| periodic region | semantic tree + compiled constraints | TIR loop、pipeline annotation、跨迭代访问 | 完全由 semantic facts 建立 | 模糊循环边界时报缺失，不使用 CUDA 修补 |
| phase workload | semantic operations + 本地 projector | TIR op、buffer region、shape/dtype | 保留 semantic 计数；转换成 TileSight `Work`/op spec | 不产生本地 latency |
| compute phase cost | 本项目 Phase-cost component + calibration | **不在 adapter 计算** | `bind_work_throughputs()` 审计 dtype/engine；TileSight `make_op_group()/hw_usage_from_resources()` 提供 per-SM service 与 completion | 固定官方 commit/internal symbol；unsupported 不本地估计 |
| memory phase cost | 本项目 transfer/cache/direct-access cost | **不在 adapter 计算** | TileSight `model_cache()` 给 hit/traffic，再由 `hw_usage_from_resources()` 给 bandwidth service | 首轮明确为 `bandwidth_only`，不声称含 TMA issue/completion 固定成本 |
| periodic II | 本项目 cost + TileSight schedule | TileSight Phase Timing + 通用 PeriodicDAG | 返回通用 DAG 的 II | 不依赖 kernel family 或 CUDA 产物 |
| kernel-body latency | 本项目 cost + device/wave 信息 | TileSight general GEMM / FA3 composite outer model | 返回官方 finite/grid latency，并与 periodic II 分列 owner | generic native executor 当前不能完成 persistent Attention grid latency |

## 5. GEMM 台账

### 5.1 从 Python/TIR 可得到的事实

| 事实 | 预期来源 | 用途 |
|---|---|---|
| M、N、K | `tl.tileop.gemm`/`wgmma_gemm` 参数、buffer region 与循环 extent | `GemmOpSpec` 和工作量 |
| 输入、输出 dtype | Buffer dtype 与 tile-op 参数 | TileSight dtype/throughput 选择 |
| CTA tile | shared/fragment buffer shape、gemm region | TileSight `tile` |
| warp tile | tile-op 参数、fragment shape、Python 显式配置 | TileSight schedule spec；必须带来源 |
| K 循环次数 | K loop extent / CTA K tile | periodic loop iterations |
| pipeline stages | TIR pipeline annotation或 Python `num_stages` | periodic stages 与 pipeline buffer |
| A/B load | copy/TMA tile-op、buffer scope 与 region | 两个 copy work、bytes、依赖 |
| MMA | gemm tile-op | tensor FLOPs 与 accumulator 依赖 |
| epilogue/store | TIR access 与 statement region | finite boundary；若官方 GEMM 路径不消费则保留在源图报告 |
| grid/block | TIR block/thread binding | launch work grid、physical grid 的语义近似、threads |

### 5.2 不再使用的 GEMM 信息

- generated CUDA 中的 `__launch_bounds__`；
- producer/consumer 的物理 thread split；
- `warpgroup_reg_alloc/dealloc`；
- ptxas 寄存器与 spill；
- cubin shared memory；
- lowering 后 WGMMA 指令指纹；
- 编译后 occupancy。

### 5.3 GEMM 到 TileSight 的主接法

源图表达 `load_A`、`load_B`、`mma`、循环、pipeline buffer 和 accumulator carry。主路径不要求先把整个 kernel 分类成 GEMM：

1. `mma` 投影为 TileSight `GemmOpSpec` 中的 tensor work；
2. `bind_work_throughputs()` 检查 engine/dtype 与 H200 capability，并给出整机吞吐下界作为审计值；
3. 将 per-tile tensor/memory resource demand 交给 TileSight `make_op_group()/hw_usage_from_resources()`，得到 per-SM service 与 operation completion；
4. A/B load 和 store 的 cache hit/traffic 先由 TileSight `model_cache()` 计算；
5. 将 TileSight 官方 operation cost 转成 `Timing/ResourceTiming`；
6. 保持 load→mma、accumulator carry 和 pipeline buffer，把 Timing 交给通用 DAG 调度器求 periodic II；
7. 调用官方 `model_general_gemm(..., GeneralGemmOptions(profile="legacy_calibrated"))` 给出 finite/grid kernel-body latency，并与 periodic II 分开记录 owner；不得依赖 options 默认值。

adapter 只负责：

1. 提供语义工作量与 schedule 参数；
2. 证明参数来自哪个 TIR/Python 事实；
3. 调用 TileSight 官方 capability，并把其返回的 per-SM service 与 completion 装入 Phase；
4. 将 SourceDAG 投影为 TileSight 通用 periodic DAG；
5. 保存投影映射和 TileSight 返回结果。

官方 `bind_general_gemm()` / `model_general_gemm()` 不拥有通用 DAG 的 II，但首轮拥有完整 GEMM finite/grid latency。不得用本项目的 `TileLangWorkloadCostOracle`、calibration pack 或自填静态 Timing 兜底。

### 5.4 GEMM 首轮验收

至少覆盖：

- `M=N=K=8192`；
- 一个矩形大 GEMM，例如 `M=16384, N=4096, K=8192`；
- TileLang 官方/TileOps 中一个能够只靠 `get_tir()` 取得 PrimFunc 的 GEMM。

每个 case 必须满足：

- 没有调用 CUDA 编译、device query 或本地 calibration；
- SourceDAG 含 load、MMA、periodic region 与 accumulator carry；
- tensor 与 memory work 都由已登记的 TileSight 官方 capability 成功绑定；
- 通用 DAG 得到有限正数 II；
- 官方 general GEMM composite model 得到有限正数 kernel-body latency；
- 每个 TileSight phase 都有源事实映射；
- 报告记录 TileSight commit、H200 arch、每个 capability 调用和全部假设；
- II 与 kernel-body latency 分别标明推导 owner，不伪装成单一模型链。

## 6. Attention 台账

### 6.1 从 Python/TIR 可得到的事实

| 事实 | 预期来源 | 用途 |
|---|---|---|
| batch、head、sequence length、head dimension | PrimFunc buffer shape、specialization、Python 显式参数 | Attention shape spec |
| query heads 与 KV heads | Q/K/V buffer shape或显式参数 | MHA/GQA 几何关系 |
| QK contraction | gemm tile-op、operand/result flow | tensor work 与 score 依赖 |
| scale/mask/softcap 等 score 处理 | 标量表达式树、select/compare/call | CUDA/SFU work 与 QK→softmax 路径 |
| online softmax | reduce max/sum、状态 buffer、更新关系 | reduction phase 与循环 carry |
| PV contraction | 第二个 gemm tile-op、softmax 输出流向 | tensor work与输出 accumulator |
| K/V load | copy/TMA tile-op 与 buffer scope | memory work、pipeline buffer |
| KV periodic loop | loop extent、pipeline annotation、跨迭代 buffer | periodic region 与 iteration count |
| running max/sum/O | loop-carried def-use | carry/state |
| actor/resource 顺序 | statement order、sync、数据依赖 | 可行调度约束，不是物理 warp 编号 |
| persistent 意图 | TIR launch/work assignment；必要时 Python 显式配置 | TileSight launch scheduler |

### 6.2 不做“按 kernel 名称猜 Attention”

SourceDAG 始终按 primitive 事实建立。首轮 Attention model projection 只在下列结构被证明时启用：

- 存在两个有数据流连接的 contraction；
- 第一个 contraction 的结果进入 reduction/归一化链；
- 归一化结果进入第二个 contraction；
- KV 循环和 online 状态 carry 可定位；
- shape/dtype/tile 等官方模型必需字段均可绑定。

这是对子图合同的匹配，不是根据函数名、文件名或 `family="attention"` 猜测。softcap 等额外节点保留在 SourceDAG；首轮若 TileSight FA3 官方接口无法表达，应明确报告差异，不可静默丢弃。

### 6.3 Attention 到 TileSight 的主接法

Attention 不先作为一个整体交给 FA3 黑盒。它按 primitive work 投影：

| SourceDAG work | TileSight 语义与主要资源 |
|---|---|
| QK contraction | `GemmOpSpec` / tensor |
| scale、rescale、normalize | `ElementwiseOpSpec` / CUDA |
| max、sum | `ReduceOpSpec` / CUDA |
| exp、tanh 等特殊函数 | `ElementwiseOpSpec` / SFU，按 TileSight 明确支持或 fallback 合同 |
| PV contraction | `GemmOpSpec` / tensor |
| K/V load 与结果 store | memory work / TMA、DDR/L2/SMEM |

每类计算 work 先由 TileSight `bind_work_throughputs()` 审计 dtype/engine，再交给官方 `make_op_group()/hw_usage_from_resources()` 形成 per-SM operation cost。访存 work 使用 `model_cache()` 的 hit/traffic 和官方 bandwidth cost。桥接层随后生成各 phase 的 `Timing`，保持 QK→softmax→PV、KV loop、pipeline buffer 和 online state carry，由通用 DAG 求 II。

TileSight 正式仓库的 `flash_attention.py` 会严格检查 FA3/FA4 前端模板，并调用完整 Attention 模型。由于 generic native executor 当前不推断 persistent grid，这条 composite path 在首轮正式拥有 finite/grid kernel-body latency。只有 SourceDAG 能映射到它支持的标准 FA3 合同时才调用，不能为了匹配模板删除 softcap 等源节点。

首轮结果明确分为：通用 semantic-work DAG 给 periodic II，TileSight 官方 FA3 composite model 给 kernel-body latency。二者不要求源图与官方示例逐节点同形，但每个输入字段必须映射到 Python/TIR 事实。不得读取 CUDA 产物，也不得改用本地 cost。

需要在实施前通过 TileSight commit 绑定审计确定：

- H200 CUDA/Tensor/SFU binding 的支持 dtype 和 fallback；
- `model_cache()`、`hw_usage_from_resources()` 与 `make_op_group()` 的固定符号合同；
- bandwidth-only memory timing 的空间尺度和资源字段；
- `model_fa3()` 的输入、返回合同与源码 checkout 依赖；
- 大于 8K sequence length 时 finite/grid latency 明确由 FA3 composite provider 完成。

### 6.4 Attention 首轮验收

至少覆盖：

- sequence length 8192 的一个 FP16 Attention；
- sequence length 16384 的一个 FP16 Attention；
- 一个 8K FP16 GQA；其 heads/kv_heads 必须来自 TIR/Python，不能伪装成 MHA。

首轮冻结 FP16，是因为 TileSight H200 capability 对 FP16 Tensor 与 FP32 CUDA 有直接字段。BF16 必须使用显式、可审计的 `BF16 -> FP16` capability alias；待首轮闭环后作为下一项支持，不静默继承。

每个支持 case 必须满足：

- 没有调用 CUDA 编译、device query 或本地 calibration；
- SourceDAG 包含 QK、归一化、PV、KV periodic region 和 online state carry；
- 每个 compute/memory phase 均由 TileSight 官方 capability 绑定；
- memory timing 明确标记 `bandwidth_only`，不声称包含 TMA issue service 或固定 completion latency；
- TileSight 通用 DAG 得到有限正数 periodic II；
- TileSight 官方 FA3 composite model 得到有限正数 kernel-body latency；
- 映射记录能够解释每个规范 phase 来自哪些源节点；
- 额外 score transform 没有被静默丢弃；
- periodic II 与 kernel-body latency 分别标明推导 owner。

## 7. 新入口与结果合同

不复用当前 `ir_only=True` 的语义。当前该参数明确表示“不运行数值模型”，继续扩展它会造成含义冲突。

建议首轮公开接口为：

```python
report = profile_file(
    "kernel.py",
    function="gemm",
    arguments={"M": 8192, "N": 8192, "K": 8192},
    backend="tilesight-h200",
)
```

`backend="tilesight-h200"` 的含义是：

- 只读取 Python 与 TIR；
- 目标架构固定为 TileSight 官方 H200；
- 只使用 TileSight 官方 cost/oracle；
- 不要求本机有 GPU、nvcc、ptxas 或 cuobjdump；
- 不加载本项目 calibration pack；
- 不允许旧 cost 路径作为 fallback。

### 7.1 固定 TileSight 源码 checkout 的加载合同

当前 TileSight wheel 只打包 `tilesight*`，FA3 composite model 依赖的 `case_study.flash_atten` 不在 wheel 中。因此首轮安装必须同时配置一个固定的 TileSight source root，而不能依赖启动时的当前工作目录。

安装或部署时配置：

```text
TILESIGHT_SOURCE_ROOT=/absolute/path/to/TileSight
expected_commit=48e4158459bee5df830ae4ab7dda541edaa3dc4d
```

worker 启动合同：

1. 将 source root 解析成绝对路径并验证它确实是 TileSight 仓库根目录；
2. 校验 Git HEAD 与 expected commit 完全一致；
3. 由 worker 受控地把该根目录放入模块搜索路径最前端；
4. 同时探测 `tilesight`、`case_study.flash_atten.fa3_model` 和计划使用的内部 capability symbol；
5. 校验实际导入文件都位于该 source root 内；
6. 任一条件不满足则返回稳定的依赖错误，不尝试 wheel 中的其他版本或当前目录碰巧存在的模块。

该配置属于安装环境，不要求普通用户在每次 profile 调用中填写。隔离 gate 必须从 TileSight 仓库之外的工作目录启动，证明加载不依赖 `cwd`。

CLI 只是这一 Python API 的入口，例如：

```text
tilesight-tilelang profile kernel.py \
  --function gemm \
  --arguments '{"M":8192,"N":8192,"K":8192}' \
  --backend tilesight-h200
```

首轮报告至少包含：

```text
input
semantic_summary
source_dag
tilesight_projection
  operation_bindings
    semantic_operation
    selected_official_capability
    workload
    throughput_or_bandwidth_source
    spatial_scope
    service_time
    completion_latency
    completion_semantics
    overlap_policy
    max_util_source
    confidence
  source_to_tilesight_mapping
  assumptions
  unsupported_source_nodes
tilesight_result
  periodic_ii
    owner: generic_periodic_dag
  kernel_body_latency
    owner: tilesight_official_composite
  breakdown
provenance
  tilelang_version
  tilesight_commit
  architecture
diagnostics
```

结果状态分为：

- `complete`：通用 DAG 返回 periodic II，且相应官方 composite provider 返回 kernel-body latency；
- `semantic_incomplete`：Python/TIR 信息不足以建立源 DAG；
- `projection_unsupported`：源 DAG 完整，但至少一个必要 work 无法绑定到 TileSight 官方 capability；
- `tilesight_failed`：正式 TileSight 调用失败；
- `forbidden_dependency_used`：新路径意外调用了 CUDA/编译产物或本地 cost。

不允许用“0”“空图”或旧模型数值伪装成功。

## 8. 实施阶段与 gate

### Stage 0：冻结现有实现

目标：保存当前完整 Phase-cost 研究成果，同时不给新路径带入历史复杂度。

计划：

1. 原 dirty worktree 不执行 `switch`、`reset`、清理或批量搬运；
2. 从稳定基线 `2577809` 建立独立 Git worktree；
3. 用明确 allowlist 搬运已经审阅的 Phase-cost 源码、测试、正式文档、运行所需 calibration pack 和必要 manifest；
4. 不纳入临时 `dist-*`、`build`、`.tmp-*` 或含 CUDA/cubin 的验证目录，除非单独登记为历史证据；
5. 不覆盖用户已有的 `docs/README.md`、`docs/project-overview-technical-route-cn.md`；根目录 `README.md` 也先确认归属；
6. 在独立 worktree 保存并验证 `archive/unified-phase-cost-v1`；
7. 另建 `feature/ir-python-tilesight-h200`，只挑选与 semantic tree/DAG 正确性有关、且不依赖本地 cost 的已有改动。

Gate：archive branch 在 fresh worktree 中可独立检出、测试并构建 wheel；新分支没有未说明的 Phase-cost runtime 依赖；原 dirty worktree 未被切换或清理；本计划文档存在。

### Stage 1：把台账变成可执行的依赖检查

目标：证明现有链路中哪些依赖真的被调用，而不是只靠静态阅读。

计划：

- 为 GEMM/Attention 各选一个小参数，只用于快速走流程；
- 对 compiler、physical extractor、device query、本地 calibration、旧 cost oracle 加禁止调用的测试替身；
- 保存当前失败点和调用栈；
- 固定 TileSight 正式 commit、公开/内部接口和安装形态清单；
- 用可执行探针确认 `bind_work_throughputs()` 的 whole-device scope；
- 用可执行探针确认 `hw_usage_from_resources()/make_op_group()` 的 per-SM scope 与 completion 规则；
- 确认 `model_cache()` 的输入、traffic 输出及 H200 memory level；
- 确认 `model_native()` 对 persistent grid 的拒绝边界；
- 确认 FA3 composite model 的 `case_study.flash_atten` 源码 checkout 依赖；
- 冻结首轮用户文件合同：导入与 kernel factory 无 GPU 副作用，直接返回 kernel/PrimFunc builder；`get_tir()` 不调用 CUDA 编译。

Gate：形成机器可读台账；每个禁止依赖都有直接测试；上述空间尺度、completion、memory、persistent 与安装形态均有运行探针；在无 CUDA 环境中加载首轮 Python kernel 并取得 TIR；不改业务实现。

### Stage 2：建立纯 semantic 的 DAG 闭合路径

目标：没有 physical overlay 时，schedule resolver 仍能输出可供建模的 SourceDAG。

计划：

- 将“semantic DAG 是否完整”和“是否有编译后物理证据”拆开；
- 不再因为 `physical_overlay_absent` 阻止 DAG 进入模型投影；
- grid/block、periodic、dependency、carry、pipeline buffer 全部使用 Python/TIR；
- 物理线程组、寄存器和 occupancy 保持缺失，不造默认事实。

Gate：GEMM/Attention 的 SourceDAG 合同测试通过；所有 phase/dependency/carry 可 JSON 稳定往返；CUDA 禁止调用测试仍通过。

### Stage 3：TileSight 官方 operation cost binding

目标：把 TIR 中的 Tensor、CUDA、SFU work 只通过 TileSight 官方 semantic/capability 与 per-SM OpGroup 接口转成 Phase Timing。

计划：

- 实现 semantic operation 到 `ElementwiseOpSpec`、`ReduceOpSpec`、`GemmOpSpec` 的投影；
- 建立只记录官方 callable 和输入合同的 capability 目录；
- 用 `bind_work_throughputs()` 做 engine/dtype 与 whole-device throughput 审计；
- 用 `hw_usage_from_resources()/make_op_group()` 形成 per-SM service 与 completion latency；
- 对同一个不可分 operation 保留 TileSight 官方多资源 OpGroup；只有 TIR 证明内部依赖时才拆分；
- 将官方 `HardwareUsage/OpGroup` 结果转换为 Phase `Timing`；
- 首轮只接受 FP16 Tensor 与 FP32 CUDA arithmetic；SFU 显式启用 TileSight `allow_dtype_agnostic_sfu=True` 并标记低置信度；
- 显式记录 unsupported 与 TileSight 声明的 fallback；
- 禁止本地 cost owner 参与。

Gate：GEMM 的 MMA 与 Attention 的 QK/PV/FP32-CUDA/SFU work 都能产生可追溯 per-SM service 和 completion；SFU 报告官方 dtype-agnostic fallback 与低置信度；FP16 CUDA/BF16 Tensor 被明确拒绝；Timing 与 TileSight 官方 OpGroup 原样一致；未复制 H200 数值、空间缩放或 overlap 公式。

### Stage 4：TileSight 官方 memory binding

目标：用 TileSight 正式仓库已有能力为 DDR、L2、L1.5、SMEM work 生成 bandwidth-only Timing。

计划：

- 用 `CacheProblem/model_cache()` 计算 hit rate 与分层 traffic；
- 用 `hw_usage_from_resources()` 计算官方分层 bandwidth service；
- 优先使用公开 API；对仍为内部 API 的函数冻结 TileSight commit 和符号路径并记录升级风险；
- 明确 IR 中显式数据搬运到 TileSight memory level 的映射；
- 不复制公式，不引入本地定标；
- TMA 只保留 semantic order/dependency；不从 bytes 自行推断 TMA issue service 或固定 completion latency；
- 报告固定标记 `memory_timing_scope="bandwidth_only"`。

Gate：A/B/K/V load、GEMM/Attention store 均由 TileSight 官方代码返回分层 traffic、per-SM bandwidth service 和 OpGroup completion；cache hit/miss 来源可追溯；没有 TMA completion 声称；禁用 TileSight memory capability 时必须明确失败。

### Stage 5：GEMM 与 Attention 通用 DAG 数值闭环

目标：计算和访存 Timing 一起进入同一条通用 PeriodicDAG 路径。

计划：

- 完成第 5.4 节的大 GEMM；
- 完成第 6.4 节的大 Attention/GQA；
- 由通用 DAG dependency/resource order 求 periodic II；
- 由 TileSight official general GEMM / FA3 composite model 求 finite/grid kernel-body latency；
- 两类结果分别记录 owner、输入与适用域，不能相互冒充。

Gate：GEMM 与 Attention 全部目标 case 都得到有限正数 periodic II 和 kernel-body latency；所有 phase cost 来自 TileSight capability；完整 latency 来自官方 composite model；没有按函数名分类、静默节点丢失或旧 cost fallback。

### Stage 6：正式入口、报告和回归

目标：用户只给文件、函数名和参数即可使用。

计划：

- 接入 Python API 和 CLI；
- 生成 JSON 与 HTML 报告；
- 保留旧分支，不要求在新分支继续维护旧 runtime 路径；
- 更新 README、安装与使用说明；
- 按第 7.1 节实现 source-root 绝对路径、commit、module/symbol 与实际导入路径验证；若上游将 `case_study` 纳入 wheel，再另行增加 wheel-only 合同。

Gate：本项目 wheel 安装到隔离环境，并通过 `TILESIGHT_SOURCE_ROOT` 连接固定 commit 的 TileSight checkout；从该 repo 之外的工作目录启动，证明 `tilesight`、`case_study.flash_atten.fa3_model` 及内部 capability 均来自指定根目录；在没有 CUDA toolchain、本地 GPU和本项目 calibration pack 的环境中完成 GEMM/Attention 端到端；输出可稳定复算；旧接口的去留有明确迁移说明。

## 9. 本轮独立审阅问题

独立审阅必须逐项回答：

1. 台账是否遗漏任何 generated CUDA、PTX、cubin、SASS、nvcc、ptxas、cuobjdump 或 CUDA device 依赖？
2. `physical_overlay_absent` 之外，还有哪些 readiness/cost 条件会阻止纯 semantic DAG？
3. GEMM 所需的 M/N/K、CTA tile、warp tile、stage、grid/block 是否都能由 Python/TIR稳定提供？
4. Attention 的 periodic region、QK/softmax/PV、carry 和 persistent 参数是否足以运行通用 DAG？
5. TileSight 官方当前版本哪些计算 work 已支持 throughput binding；memory work 是否有可复用的正式接口；哪些只是 example 静态 timing？
6. “只使用 TileSight 官方 cost”能否被测试证明，而不是靠约定？
7. capability 匹配能否逐 semantic operation 工作，且不退化为函数名/kernel family 猜测？
8. SourceDAG 与 TileSightInputDAG 分层是否能直接支持通用 PeriodicDAG，并把 composite adapter 限定为对照/补充？
9. 首轮 8K+ 测例是否会因为 Python/TIR 构造本身占用大量主机内存，是否应只以符号 shape 建图？
10. 当前 dirty worktree 如何安全归档，哪些 semantic/DAG 改动值得带到新分支？
11. 有没有任何失败会静默落入本项目旧 calibration 或 cost provider？

## 10. 暂不解决的问题

- 与 CUPTI/NCU 时间误差；
- launch/admission 开销；
- 最终寄存器分配、occupancy、spill 和物理 warp specialization；
- SASS issue order；
- TileOps 全仓覆盖；
- GEMM/Attention 之外的模型；
- SourceDAG 与 TileSight 官方示例逐节点结构一致性；
- 为 TileSight 缺失 workload 新增本地 cost model。

这些问题不能成为首轮 GEMM/Attention 得到官方 TileSight 结果的前置条件。
