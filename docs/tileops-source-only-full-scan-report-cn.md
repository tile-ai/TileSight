# TileOps 全仓 SourceDAG 与 TileSight latency 扫描报告

> 扫描日期：2026-09-09  
> 状态：问题盘点完成；扫描期间未修改 adapter、TileOps 或 TileSight 的生产实现  
> TileOps：`95ba6cae78856ec2f610535fde3d44df198d39e8`  
> TileSight：`48e4158459bee5df830ae4ab7dda541edaa3dc4d`  
> adapter 基线：`25778090eaba7049479ed1da3a2f5be7e580a2e1` 加当前已审阅的 source-only 工作树  
> 目标：只使用 Python/TIR 和 TileSight 自带 H200 数据，不读取 CUDA、PTX、cubin 或 SASS

> 本文是实施前的问题基线，不代表当前覆盖率。方案实施后的正式结果为
> `172 latency_complete + 19 entry_unavailable`，见
> [SourceDAG 完整延迟路径实施报告](source-dag-full-latency-implementation-report-cn.md)和
> [当前支持范围](support-status-cn.md)。本文后续数字只用于说明当时发现了哪些共同问题。

## 1. 扫描对象与方法

扫描对象来自已经冻结的 TileOps kernel dispatch 对账表。对 191 个有官方具体测试参数的
kernel class，各选择一个代表性测试入口。分析单位是单个 kernel，不是上层 Op。

每个可取得 PrimFunc 的 kernel 依次执行：

```text
TileOps kernel + 官方测试参数
  → TileOpsEntryProvider 取得 PrimFunc
  → build_source_dag()
  → semantic tree / phase / dependency / loop 检查
  → source Work 投影
  → TileSight 官方 H200 operation/cache cost
  → TileSight native region executor
  → kernel-body latency
```

扫描使用临时、仓库外的 pytest 观察插件。它只替换已有扫描器的观察回调，不改变 adapter 的生产
路由。四个分片共运行 191 个测试，结果为 `191 passed`。

为了看见被旧前置条件遮住的下游问题，还运行了一次只读的“分层检查”：当且仅当唯一阻塞原因是
`no_periodic_region` 时，在内存中临时移除这一项状态，单独执行 Work 和 cost 投影，但不把结果当成
正式 latency，也不写回任何生产对象。这一检查回答的是“如果区域投影修好，下一层还会卡在哪里”。

四个原始分片的 SHA-256 为：

| 文件 | SHA-256 |
|---|---|
| `source-only-tileops-cost-shard0-20260909.json` | `d1601cf9bb5e8156120a8429056fa2a394e7d0677eeeb958369ceccdb7a95b23` |
| `source-only-tileops-cost-shard1-20260909.json` | `cd81327c57c0c5cdc3db3cba57a413dc6e19b2a5be3391f7c47143df68919642` |
| `source-only-tileops-cost-shard2-20260909.json` | `be20169dbea96546c59f364746eba869885685ac9cea7244525d441353e5f6e9` |
| `source-only-tileops-cost-shard3-20260909.json` | `3218b9a9f519a5e5738aef773268b3459695021937d58e4694eb5550dd81c87f` |

## 2. 当前正式路径的结果

| 结果 | kernel 数 | 含义 |
|---|---:|---|
| `latency_complete` | 14 | 当前正式路径返回了有限正数 latency |
| `latency_unsupported` | 16 | 树完整，但 Work/cost 或区域执行不能完成 |
| `probe_exception` | 1 | TileSight 周期调度没有可行顺序，异常越过了公共边界 |
| `source_dag_incomplete` | 141 | 旧完整性判断在进入 cost 前拒绝了该树 |
| `entry_unavailable` | 19 | TileOps 入口没有向 provider 暴露唯一 PrimFunc |
| 合计 | 191 | 每个代表 kernel 都有明确观察结果 |

这里不能把 `141 source_dag_incomplete` 解读成 141 个语义提取失败。其内部组成是：

| 阻塞原因组合 | kernel 数 |
|---|---:|
| 只有 `no_periodic_region` | 137 |
| `no_periodic_region` 与语义不完整 | 3 |
| 只有语义不完整 | 1 |

## 3. 分层检查后的真实分布

19 个入口不可用的 kernel 不具备 PrimFunc，不能继续检查。其余 172 个 kernel 的分层结果为：

| 层 | 完整 | 不完整/不支持 | 说明 |
|---|---:|---:|---|
| PrimFunc 入口 | 172 | 19 | 19 项属于 TileOps 集成入口问题 |
| 语义树 | 168 | 4 | 4 项集中在两个尚未支持的表达式语义 |
| 根上下文 Work/cost | 127 | 41 | 其中部分 persistent Work 需在循环实例上下文中再求值 |
| 当前正式 latency | 14 | 158 | 主要损失发生在区域投影前置条件，不是 TileSight 没有执行器 |

127 个根上下文 cost 完整的 kernel 中：

- 13 个当前已返回 latency；
- 106 个只有 `no_periodic_region` 这一项阻塞；
- 7 个进入 native executor 后遇到区域结构限制；
- 1 个进入周期调度后抛出 `NoFeasibleScheduleError`。

全体正式 `latency_complete` 仍为 14；额外的 persistent GQA 只在具体 assignment/loop-range 上下文中
闭合，因此不属于上述 127 个“根上下文 cost 完整”case。

因此，最大的公共缺口是：**当前 adapter 把“存在一个周期循环”错误地当成建树和读取 latency 的
必要条件。** TileSight 官方 `LoopRegion(periodic_axis=None)` 本来就支持普通有限循环，并能够以内联或
`serial_repeat_macro` 精确组合循环时间。

## 4. 已经返回 latency 的 14 个 kernel

| kernel | 执行结构 | phase 数 | best latency (s) | worst latency (s) |
|---|---|---:|---:|---:|
| `GQAFwdWsPersistentCausalKernel` | persistent grid | 213 | `7.557318e-05` | `7.736763e-05` |
| `BmmKernel` | static grid | 10 | `1.078716e-06` | `1.078716e-06` |
| `Conv2d1x1Kernel` | static grid | 8 | `2.552040e-06` | `2.552040e-06` |
| `Conv2dKernel` | static grid | 15 | `1.143113e-06` | `1.243235e-06` |
| `Conv2dSymmetricKernel` | static grid | 28 | `2.006731e-04` | `2.006731e-04` |
| `Conv3dKernel` | static grid | 22 | `1.160396e-05` | `1.161313e-05` |
| `GroupConv2dKernel` | static grid | 35 | `1.925469e-06` | `2.013669e-06` |
| `GroupConv3dKernel` | static grid | 40 | `2.399072e-06` | `2.487272e-06` |
| `DeltaNetDecodeFP32Kernel` | static grid | 14 | `2.378918e-06` | `2.378918e-06` |
| `GatedDeltaNetDecodeFP32Kernel` | static grid | 17 | `2.379129e-06` | `2.379129e-06` |
| `GatedDeltaNetDecodeKernel` | static grid | 17 | `1.262462e-06` | `1.262462e-06` |
| `GLADecodeFP32Kernel` | static grid | 14 | `1.769838e-06` | `1.769838e-06` |
| `GroupedGemmKernel` | static grid | 22 | `3.955687e-03` | `3.955687e-03` |
| `SSDChunkStateFwdKernel` | static grid | 27 | `8.377511e-07` | `1.000764e-06` |

`GQAFwdWsPersistentCausalKernel` 在根上下文检查中有 32 个 symbolic pointwise Work，但正式 persistent
路径按实际 `loop_range` 实例化后能够闭合并返回 latency。这说明 cost readiness 必须带执行上下文，
不能把根上下文的 symbolic 状态直接报告成永久不支持。

## 5. 问题并集

### 5.1 TileOps 入口不可用：19 个

这些对象没有通过当前 `TileOpsEntryProviderV1` 暴露唯一 PrimFunc。它们是 TileOps 测试/构造入口的
集成问题，不是 semantic extractor 或 TileSight cost 的失败：

- `NSACmpFwdVarlenKernel`
- `NSAFwdVarlenKernel`
- `NSATopkVarlenKernel`
- `GQADecodeBs1Kernel`
- `GQADecodePagedBs1Kernel`
- `GQAPrefillPagedWithFP8KVCacheFwdKernel`
- `GQAPrefillPagedWithKVCacheFwdKernel`
- `GQAFwdFP8Fa3ContractPtxAccBN224WsTmaVKernel`
- `GQAPrefillVarlenFwdKernel`
- `DeltaNetFwdKernel`
- `GatedDeltaNetFwdKernel`
- `GatedDeltaNetPrefillFwdKernel`
- `GLAFwdKernel`
- `MoeGroupedGemmNopadKernel`
- `MoeGroupedGemmPersistent3WGFusedActKernel`
- `MoeGroupedGemmSeparateActKernel`
- `MoePermuteNopadKernel`
- `SharedExpertMLPKernel`
- `RMSNormKernel`

本轮不能通过 `getattr(kernel, "kernel")` 一类猜测修补。若要求覆盖这些入口，应单独定义 TileOps
向分析器暴露 builder/PrimFunc 的合同；在该合同出现前，全仓核心 adapter 的有效分母是 172。

### 5.2 语义表达式不完整：4 个

| kernel | 未识别语义 | 应采用的公共抽象 |
|---|---|---|
| `ArgreduceKernel` | 一元逻辑 `not` | 通用一元表达式 opcode |
| `IsinfFwdKernel` | 一元逻辑 `not` | 通用一元表达式 opcode |
| `NanToNumFwdKernel` | 一元逻辑 `not` | 通用一元表达式 opcode |
| `TopkSelectorKernel` | `tl.atomic_add_ret_elem_op` 出现在表达式位置 | 有返回值的 effectful call：同时保存返回值依赖和 atomic read-modify-write effect |

前三项不是新 kernel family，只缺一个表达式 opcode。TopK 需要扩展“调用可以产生表达式值”的公共
语义形式，不能只把名字加入白名单后丢失返回值依赖。

### 5.3 普通有限循环被错误拒绝：137 个

当前 `assess_source_dag()` 在没有 `periodic_annotations` 时一律加入 `no_periodic_region`，随后
`project_source_work()` 拒绝继续；`_build_static_official_ir()` 又要求恰好一个周期循环。

这两个条件都比 TileSight 官方接口更严格。没有周期循环只说明不能做周期 II 搜索，不说明程序树、
Work 或完整有限时间不成立。普通 elementwise、reduction、FFT 以及许多有限 tile loop 都属于这一类。

### 5.4 Work 投影或官方 throughput 绑定不完整：41 个根上下文 case

这些 case 可按公共原因归并；同一个 kernel 可能同时属于多项：

| 原因 | kernel 数 | 观察 |
|---|---:|---|
| symbolic/incomplete compute Work | 12 | 主要是循环变量或形状参数没有在对应执行实例中绑定 |
| pointwise 逻辑元素数为 0 | 1 | `FFTC2CKernel` 的 144 个 phase 受同一符号 extent 投影问题影响 |
| TileSight throughput key 无匹配 | 28 | 集中在 BF16、bool/uint8、int64 和部分 opcode 的官方 dtype/engine 查询 |
| dtype 名称不一致 | 6 | `float8_e4m3fn` 未规范化到 TileSight 的 `fp8_e4m3`；H200 表实际已有 `fp8_tensor_flops` |
| memory footprint unresolved | 2 | `SparseMlaKernel`、`MeanPoolingFwdKernel` |

12 个 incomplete Work kernel 为：

- `SparseMlaKernel`
- `GQAFwdWsPersistentCausalKernel`
- `GQAPrefillFwdWsPersistentCausalKernel`
- `MHADecodePagedWsKernel`
- `BmmFp8Kernel`
- `DropoutKernel`
- `EngramGateConvBwdKernel`
- `FP8LightningIndexerKernel`
- `GemvKernel`
- `DaCumsumFwdKernel`
- `MHCPreKernel`
- `MeanPoolingFwdKernel`

这里至少有三种不同情况，不能共用“给一个默认值”的修补：

1. 参数/循环实例可以从 Python 参数和区域树求出，应在正确上下文重新投影；
2. 操作本身已有语义，但 Work interpreter 尚未实现，例如 atomic component；
3. 真正依赖运行时数据，应该保留为明确不支持。

28 个 throughput 查询缺口不表示需要本项目新建 cost model。TileSight 官方 H200 表已经提供 FP16、
FP8、INT8 tensor，以及 FP16/FP32/FP64/INT32 CUDA 和 dtype-agnostic SFU 能力。adapter 需要做的是：

- 使用统一 dtype 名称；
- 正确区分 SFU 与普通 CUDA 运算；
- 只在硬件执行语义可证明等价时使用 TileSight 已公开的 dtype alias/fallback；
- 官方表确实没有能力项时，返回 `upstream_capability_missing`，不能填本地定标数值。

### 5.5 区域与周期执行限制：8 个 cost 完整 case

| kernel | 当前失败 | 公共问题 |
|---|---|---|
| `GQADecodePagedKernel` | finite witness 缺 concrete iterations | 循环次数绑定没有传到有限执行器 |
| `MHADecodeKernel` | 要求恰好一个周期循环 | 单周期假设 |
| `DeltaNetDecodeKernel` | 要求恰好一个周期循环 | 单周期假设 |
| `GLADecodeKernel` | 要求恰好一个周期循环 | 单周期假设 |
| `SSDChunkScanFwdKernel` | 要求恰好一个周期循环 | 单周期假设 |
| `Conv1dKernel` | pipeline buffer 有多个周期 endpoint | 一个 buffer 多 consumer/endpoint 的表示 |
| `Conv1dPointwiseKernel` | pipeline buffer 有多个周期 endpoint | 一个 buffer 多 consumer/endpoint 的表示 |
| `GemmW4A16DecodeKernel` | 无可行 periodic resource order，异常外泄 | 周期调度失败的稳定结果与显式保守模式 |

TileSight 的递归区域执行器支持 sequence、phase、普通 finite loop 和带周期轴的 loop。但官方 v0 会
拒绝“周期父循环内部仍有未展开的子循环”，因为宏摘要会隐藏跨层资源竞争。因此新的区域投影必须：

- 先忠实保留完整程序树；
- 能直接表达零个、一个或多个普通 finite loop；
- 只有在结构满足官方周期执行合同且依赖闭合时才添加周期加速标注；
- 结构不满足时明确使用 source-order serial 模式，不能静默伪造周期循环；
- 周期搜索无解必须成为结构化 `unsupported` 或显式 serial 结果，不能抛裸异常。

## 6. 不能采取的修法

全仓证据明确排除以下做法：

- 按 `GemmKernel`、`FFTC2CKernel` 等类名选择特殊路径；
- 为 137 个 kernel 人工补一个假的 periodic loop；
- 看到 symbolic Work 就填 1、0 或平均次数；
- 将 BF16、bool、uint8、int64 全部无条件映射到 FP32；
- 遇到周期调度无解时返回 0 或忽略该 phase；
- 只修当前正式路径最先报出的错误，不检查后续 Work/cost；
- 重新启用本项目旧 calibration 或 direct-store cost 作为静默 fallback。

## 7. 扫描结论

全仓问题可以由少量公共能力解释，不需要 191 个 kernel hotfix：

1. 将“树是否完整”与“是否可做周期 II”分开；
2. 从 semantic region tree 递归生成完整 TileSight region tree；
3. 在实际循环/分支实例上下文中投影 Work；
4. 补齐少量通用表达式和有返回值调用语义；
5. 统一 dtype/opcode 到 TileSight 官方 H200 capability 的映射；
6. 把无可行周期顺序和上游能力缺失变成稳定、可审计的结果；
7. 扫描器分层报告入口、树、Work、cost、region 和 latency，避免前一层失败遮住后一层。

下一步应先形成统一修改方案并独立审阅；审阅通过前，不修改生产代码。
