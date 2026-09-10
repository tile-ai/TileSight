# 大规模 Kernel 的 TileSight 预测与 CUPTI 对比计划

> 状态：v0.5，设计、地址策略和正式设备切换修订均已审阅通过；测量与归因已完成
>
> 日期：2026-09-09
>
> 目标设备：锁频 NVIDIA H200（优先使用 183 服务器）
>
> 精度分界线：正式主预测相对 CUPTI 中位数的绝对相对误差不超过 10%

## 1. 本轮要回答的问题

当前代码已经能够从 Python kernel 文件取得 TIR，构建 semantic tree 和 SourceDAG，把 phase 工作量送入 TileSight 自带的 H200 cost model，并由 TileSight 完成资源与流水调度分析，最后得到完整 kernel-body latency。

本轮不再证明“接口能够返回一个数”，而是用足够大的实际 kernel 回答以下问题：

1. SourceDAG 中的计算、访存、依赖、循环次数和 grid 规模是否与实际 kernel 一致；
2. TileSight 自带的 H200 cost model 对这些工作量给出的服务时间是否适用；
3. TileSight 搜索出的流水结果与 TileLang kernel 的实际执行效率相差多少；
4. cache/traffic 预测是否与大规模访存行为相容；
5. 从 phase 到完整 grid latency 的组合是否遗漏启动边界、首尾轮、wave 或 persistent assignment；
6. 当前预测与 CUPTI 实测的差异究竟来自语义抽取、工作量、访存、流水、完整 grid 组合、官方模型适用域，还是测量身份不一致。

本轮是一次观察与归因工作，不是调参或修复工作。

## 2. 严格边界

### 2.1 本轮允许做的事

- 冻结测例和实验参数；
- 运行当前正式 source-only 模型入口；
- 在锁频 H200 上编译并运行同一个 TileLang kernel；
- 用 CUPTI Activity 取得单个目标 kernel 的执行时间；
- 保存模型报告、逐次 CUPTI 时间、环境、身份和摘要；
- 对差异进行复算、分组、证据审计和原因分析；
- 新建实验台账、结果文件和分析文档；这些新增内容只能放在冻结请求、原始实验数据、汇总表、分析和审阅文档目录中。

### 2.2 本轮禁止做的事

- 不修改 semantic extractor、SourceDAG、phase 划分、dependency、periodic region 或 grid 组合代码；
- 不修改 TileSight、cost router、cache projector 或任何 cost 数值；
- 不增加按 kernel 名称、算子类别或单个 case 生效的规则；
- 不用 CUPTI 实测值回填模型、定标表或校正系数；
- 不改变测例、误差公式、10% 分界线或可比集合来改善结果；
- 不使用 CUDA event 代替 CUPTI；
- 不把 Python、PyTorch 数据准备、编译或 host dispatch 时间计入 kernel 时间；
- 不执行修复后的复测，因为本轮不实施修复。
- 不修改 `src/`、`tests/`、实验 harness、TileOps checkout 或 TileSight checkout；本轮连测试辅助代码也不新增。

如果现有工具不能构造、建模、编译或捕获某个测例，应记录明确的阻断位置与原始错误，不在本轮补代码。

## 3. 冻结对象

### 3.1 代码与模型版本

开始测量前冻结并记录：

- adapter 分支与提交；当前候选为 `feature/ir-python-tilesight-h200` / `62201aad51c7bc5651879e8d7aad7e1d063a7bee`；
- TileOps、TileLang、TVM 和官方 TileSight 的提交或版本；
- CUDA toolkit、driver、Nsight Systems/CUPTI 版本；
- Python 环境的可复现清单；
- 每个输入配置、PrimFunc、模型报告和实验请求的 SHA-256。

任何生产代码提交变化都会使本轮结果失效，必须重新冻结，而不是把前后版本混在一张表中。

每个 Stage 都保存以下两份快照：

- tracked diff；
- untracked-file 清单。

快照只允许比上一个 Stage 多出冻结请求、原始实验数据、汇总表、分析或审阅文档。若其他文件发生变化，当前 Stage 失败。

### 3.2 设备条件

优先使用 183 服务器上的锁频 H200。开始前确认并记录：

- GPU 型号、UUID 和可见设备编号；
- SM 与显存频率；
- 功耗上限、P-state、温度和空闲状态；
- 实验前后是否有其他计算进程；
- CUDA context、单 stream 和串行执行条件。
- MIG、ECC 和 CUDA Graph/普通 launch 模式。

若 183 无法使用，可以在 101 的 H200 上做入口排查，但两台设备的结果不能合并。正式对比表只接收同一台锁频 H200 的数据。

Stage 4 期间若冻结 GPU 被其他用户长期占用，必须在新设备第一次 CUPTI capture 前另写冻结修订。原设备数据只能作为预检或探索证据；正式三组 session 必须在新冻结的同一物理 GPU 上全部重采，禁止跨 GPU 拼成三组。2026-09-09 的 GPU0 预检数据因此不进入正式统计，正式设备改为同机、同频且空闲的 GPU1，详见 device amendment。

## 4. 首轮测例矩阵

测例必须在看到 CUPTI 结果前冻结。每个条目对应一个实际 GPU kernel，不统计一个 Op 可能包含的多个 kernel 总时间。

| 类别 | 必选规模 | 主要覆盖点 |
|---|---|---|
| GEMM | FP16，`M=N=K=8192` | 大规模 tensor work、TMA 和周期流水 |
| GEMM | FP16，`M=N=K=16384` | 与 8192³ 对照随总工作量增长的误差 |
| GEMM | FP16，`M=16384, N=4096, K=8192` | 与 8192³ 等 FLOP 的非方形 tile、wave 和 tail 对照 |
| MHA prefill | FP16，`B=1, H=16, Sq=Skv=8192/16384, D=64` | 两个序列长度下的 QK、softmax、PV、双 consumer 和 persistent/有限工作组合 |
| GQA prefill | FP16，`B=1, Hq=16, Hkv=4, Sq=Skv=8192/16384, D=64` | 两个序列长度下与 MHA 不同的 KV 复用和 assignment |
| Elementwise unary | `NegFwdKernel`，FP16，`y=-x`，`2^26/2^27` elements | 一路读、一路写，两个均显著超过 L2 的规模；冻结配置为 `register_copy, threads=256, num_per_thread=4` |
| Elementwise binary | `AddFwdKernel`，FP16，`z=x+y`，`2^26/2^27` elements | 两路读、一路写，两个均显著超过 L2 的规模；冻结配置为 `register_copy, threads=256, num_per_thread=4` |

表中参数是 Stage 1 的最低候选矩阵。Stage 1 必须用真实 TileOps factory 验证每个构造参数，并冻结确切的 tile、vector、threads、grid、wave 和 tail；表中的 elementwise 配置只有在真实入口接受时才能成为正式配置。如果现有入口无法直接表达某项，保留该项并记录 typed failure，不能在看到结果后换成更有利的配置。

Elementwise 的工作集必须显著大于 H200 L2，避免再次把微秒级固定成本当成主要误差，也让它真正代表访存密集型大测例。本轮不另做同地址热缓存或显式 L2 flush 实验。

## 5. 保证模型和 CUPTI 比较的是同一个 kernel

每个 case 建立一条不可拆开的身份链：

```text
Python factory + 参数 + specialization
  -> 唯一 PrimFunc 与 structural digest
  -> 当前 source-only 模型报告
  -> 同一个 kernel object 的实际编译与 launch
  -> CUPTI 中唯一目标 symbol、grid、block 和 launch 次数
```

必须同时满足：

1. 模型和运行使用相同的 Python factory 参数、specialization、dtype、shape 和 stride；
2. 捕获前完成编译与预热；
3. CUPTI capture range 中只接受预期目标 kernel；
4. 目标 symbol、grid、block 和实例数与请求一致；
5. 如果 `forward()` 还启动数据准备 kernel，必须在 capture range 外完成准备，或通过已冻结的目标身份排除；
6. 无法唯一确认时标为 `IDENTITY_UNRESOLVED`，不得产生误差数字。

此外还必须满足：

- 模型与编译消费同一次 materialize 得到的 PrimFunc，或证明两者 canonical TIR digest 相等；
- 编译请求显式绑定该 structural/canonical digest；
- CUPTI 用 correlation/launch ordinal、symbol、grid、block、dynamic shared memory 和实例数共同定位目标；
- 记录 exact input values 的生成规则与种子，以及 mask、causal、softcap、stride 和地址轮换策略；
- capture 外至少执行一次可信的 reference correctness 检查。

未通过正确性检查或无法执行检查时标为 `CORRECTNESS_UNVERIFIED`，不能进入正式 10% 精度集合。

设备 source 和 binary digest 如现有运行路径可以提供，应作为运行身份佐证；它们不进入 source-only 模型，也不是本轮模型输入。

## 6. CUPTI 计时协议

- 时间来源：CUPTI Activity；可由 Nsight Systems 采集和导出；
- 编译与至少 5 次预热位于 capture range 外；
- 运行 3 个相互独立的 CUPTI capture session；每个 session 使用独立进程和 CUDA context、重新编译或加载、重新预热，再固定捕获 20 次目标 kernel launch；无法完成 20 次时记为 `RESOURCE_EXHAUSTED`，不得降低次数后进入正式可比集合；
- 单进程、单 stream、无并发 GPU 工作；
- 5 次预热复用 fixture 的原始 tensor 参数；所有 capture launch 使用相同内容生成规则但重新分配的 tensor 参数，capture 参数与预热参数不重叠，不同 capture launch 的 tensor 参数也互不重叠；不显式刷新 L2；
- 每个 session 必须证明目标 kernel 所有显式读写 tensor 参数均已 clone，并记录实际捕获次数为冻结的 20 次；即使 `16384^3` GEMM 的 clone 占用较大，也不得静默减少次数，分配失败应记为 `RESOURCE_EXHAUSTED`；
- 保存每一次 launch duration，而不是只保存工具汇总；
- 每个 session 保存 mean、median、min、max、p10、p90、MAD 和标准差；正式实测值为 3 个 session median 的中位数；
- 同一 session 的 `p90-p10` 超过该 session median 的 5%，或 3 个 session median 的最大相对差超过 5%，标记环境或执行不稳定，重新采集一组；再次不稳定则记为 `DEVICE_UNSTABLE`，不进入正式 10% 集合；
- 每个 case 前后记录设备频率、P-state、功耗、温度和活动进程。

本轮不要求 NCU counter。原因分析优先使用已有模型证据、CUPTI 时间分布、launch 拓扑和跨规模趋势；缺少硬件计数器才能确认的结论必须降级为假设。

不同地址用于排除人为引入的跨 launch 同地址复用；它不破坏单次 kernel 内部的 cache 复用。Stage 1 必须从当前 TileSight 报告中冻结其 cache 初态与复用假设，并核对每个工作集相对 L2 容量的关系。当前模型证据描述的是单次 kernel 内的遍历复用，不承诺跨 launch 热缓存。本协议不显式刷新 L2，因此不能声称 kernel 在物理全冷 L2 上启动；更准确的语义是“没有刻意制造跨 launch 同地址复用，物理入口 cache 内容不保证”。由于没有 NCU counter，本轮不能宣称 CUPTI 验证了 cache hit-rate，只能检查 cache/traffic 假设是否与规模和总时间趋势相容。

模型的 kernel-body latency 与 CUPTI Activity 仍存在测量范围差异：CUPTI 观察 GPU 上 kernel start/end 之间的完整区间，其中可能含模型没有单列的 device admission、调度启动和固定边界。本轮不从 CUPTI 时间中扣除 admission。已有的独立 admission 证据只能作为其占比上界附在报告中，不能回填或修正本轮预测；没有独立证据时，不得把剩余误差全部归因于 cost 或流水。

## 7. 预测值的语义与精度口径

当前正式入口对外给出：

```text
results.kernel_body_latency.seconds
```

但 `seconds` 的来源不能一概描述为周期 best order。Stage 2 必须按报告中的 `execution_kind`、`estimate_scope`、`boundary_policy`、`scenario_results`、`search_complete` 和 official callable 确认其实际语义：

- 有周期顺序搜索时，主值通常是已搜索合法顺序中的 best-order achievable bound；
- 固定 source order 的 static-grid 区域可能没有可选择的周期顺序；
- 存在互斥 whole-kernel scenario 时，必须由已求值的输入条件唯一选择实际 scenario；
- 如果真实输入不能唯一选择 scenario，不得取 scenario 最小值冒充点预测；
- `search_complete != true` 时可以保留数值和区间，但状态必须为 `SEARCH_INCOMPLETE`，不进入正式 10% 精度集合。

只有唯一 scenario、执行语义明确且所需搜索完整的 case，`seconds` 才作为正式主预测值。best-order 表达 TileSight 模型下的可实现性能上界，而不是统计估计的均值。

定义：

```text
measured = CUPTI Activity duration median
predicted = results.kernel_body_latency.seconds
signed_error = (predicted - measured) / measured
absolute_relative_error = abs(signed_error)
bound_gap = (measured - predicted) / measured
```

正式精度分界线为：

```text
absolute_relative_error <= 10%
```

同时报告：

- best-order 对 CUPTI 的误差；
- worst-order 对 CUPTI 的误差；
- 区间宽度 `(worst-best)/measured`；
- CUPTI 是否落在已搜索区间内；
- `search_complete` 与搜索配置。

`bound_gap > 0` 首先表示实际实现距离 TileSight 可实现上界的差距；`bound_gap < 0` 表示实测比模型上界更快，更直接指向工作量、cost、grid 组合或适用域问题。

`ordered_range_s` 不是置信区间，也不证明实际 kernel 一定使用其中一个顺序。即使 CUPTI 落入 best/worst 区间，只要正式主预测误差超过 10%，仍判定为需要分析。一个很宽的区间不能替代准确预测；它只提供一条调度敏感性证据。

分类由三个独立 session 的 median 确定性计算：

```text
session_medians = [m1, m2, m3]
measured = median(session_medians)
measurement_interval = [m_lo, m_hi]
  where m_lo = min(session_medians), m_hi = max(session_medians)

endpoint_errors = [abs(predicted-m_lo)/m_lo,
                   abs(predicted-m_hi)/m_hi]
error_high = max(endpoint_errors)
error_low = 0                         if m_lo <= predicted <= m_hi
            min(endpoint_errors)      otherwise

PASS       if error_high <= 10%
EXCEED     if error_low  > 10%
BORDERLINE otherwise
```

表中的主误差仍使用 `measured` 计算；`PASS / EXCEED / BORDERLINE` 额外表达 capture 间漂移是否会改变 10% 分类。

## 8. 独立理论工作量台账

为避免用模型输出验证模型自身，Stage 1 在运行正式模型和 CUPTI 之前，根据输入 shape 和明确算法手工冻结一份独立台账：

| 类别 | 独立冻结内容 |
|---|---|
| GEMM | `2MNK` FLOP；A/B/C 逻辑字节；CTA tile 数；每 CTA 的 K-loop 次数；由 tile/grid 算出的 waves 与 tail |
| MHA/GQA | QK/PV FLOP；softmax 元素数；Q、K、V、O 逻辑字节；KV tile 次数；query/head/CTA assignment；由显式 schedule 推得的循环次数 |
| Unary elementwise | 每元素 compare/select 或算术数；一次 read、一次 write；总 payload bytes；CTA 数、waves 和 tail |
| Binary elementwise | 每元素一次 add；两次 read、一次 write；总 payload bytes；CTA 数、waves 和 tail |

台账使用独立公式和明确的输入参数，不读取 SourceDAG 的聚合计数。Stage 5 将台账与 semantic operations、Work、memory traffic、multiplicity 和 grid 逐项对照。这样才能直接发现漏乘、多乘或错误 tile 数。

## 9. 全面归因方法

每个超过 10% 的 case 必须建立单独分析卡。误差不只给一个笼统标签，而要沿数据链逐层核对。

| 层次 | 必查事实 | 典型差异 |
|---|---|---|
| 身份与计时 | factory、PrimFunc、symbol、grid、block、launch 次数、时间分布 | 模型与实测不是同一个 kernel；混入辅助 kernel；设备不稳定 |
| Semantic | operation、access、loop、条件分支、依赖 | 漏操作、重复操作、错误分支、错误依赖 |
| Work | tensor FLOP、CUDA/SFU/reduction 数量、读写 bytes、循环 multiplicity | 工作量漏乘或多乘；dtype、向量宽度、QK/PV 数量错误 |
| Memory/cache | TMA 与普通 LD/ST、层级流量、L1.5/L2/DDR 比例、复用假设 | 把流式访问当复用；cache traffic 与工作集规模不相容 |
| Phase 与流水 | phase 边界、先后依赖、carry、credit、资源 service、best/worst order | 不合法 overlap；遗漏 serialization；可实现顺序不明确 |
| 有限执行 | first/middle/tail、周期次数、persistent assignment、waves、tail | II 正确但完整 kernel 组合错误；边界或 tail 低估 |
| 官方 cost model | TileSight callable、H200 表项、输入 work、适用条件 | 官方吞吐或 workload 模型不适用于当前实现形态 |
| 实现效率 | TileSight 可实现上界与实际 TileLang kernel 的差距 | 实际 pipeline、occupancy 或指令效率达不到预测上界 |

每一条结论必须标注证据强度：

- `confirmed`：可由冻结的 TIR、模型 JSON、CUPTI trace 或确定性复算直接证明；
- `strongly_supported`：多个独立事实和跨规模趋势共同支持，但没有直接硬件计数；
- `hypothesis`：合理但缺少关键证据；
- `unknown`：当前证据无法区分多个原因。

不得把 `hypothesis` 写成已确定根因。一个 case 可以同时有多个差异来源，但要区分首要贡献、次要贡献和尚不可量化部分。

本轮各层能够达到的最高证据强度被冻结为：

| 分析对象 | 本轮最高强度 | 原因 |
|---|---|---|
| factory/TIR/kernel/CUPTI 身份 | `confirmed` | 有 digest、correlation/ordinal、launch 签名和原始 trace |
| semantic、work、grid、wave、tail 数量 | `confirmed` | 可与独立理论台账和 TIR 确定性复算 |
| CUPTI kernel duration 与分布 | `confirmed` | 有三组独立 Activity capture |
| official cost 表项与输入 Work 的映射 | `confirmed` | 可由调用参数与 TileSight 返回证据确定性检查 |
| official cost 对实际实现的适用性 | `strongly_supported` | 只能由跨规模趋势与总时间支持，缺少硬件计数器 |
| cache hit-rate、实际层级流量 | `strongly_supported` | 本轮没有 NCU counter，只能使用模型事实、footprint 和跨规模趋势 |
| 实际资源 overlap、occupancy、真实流水顺序 | `strongly_supported` | 只有强跨规模对照时可达到；普通情况下只能是 `hypothesis` |
| “实际实现未达到 achievable bound”的具体物理原因 | `hypothesis` | 仅凭总时间不能区分 occupancy、issue、stall 或指令效率 |

所有可比 case 都生成一份简要的逐层审计，避免误差小于 10% 只是多个错误相互抵消。超过 10% 或 `BORDERLINE` 的 case 再生成完整分析卡。缺少量化依据时不强行分配各候选原因的贡献比例，只列支持与反对证据。

### 9.1 跨测例分析

逐项卡片之外，还要利用测例之间的对照来缩小原因：

- 方形与非方形 GEMM：区分 tensor service 与 wave/tail 组合；
- MHA 与 GQA：区分共同 Attention DAG 成本与 KV 复用/assignment；
- unary 与 binary elementwise：区分固定执行成本、单路/多路流量和带宽估计；
- 同一类的 8192 与 16384：区分固定边界误差和随工作量线性增长的误差；
- best/worst 区间与 CUPTI：判断问题更像资源顺序，还是总工作量/cost 不对。

## 10. 状态集合

每个 case 保存一个 `primary_status` 和零个或多个 `blockers`。状态名称冻结为：

```text
COMPARABLE
MODEL_INCOMPLETE
SEARCH_INCOMPLETE
IDENTITY_UNRESOLVED
CORRECTNESS_UNVERIFIED
DEVICE_UNSTABLE
RESOURCE_EXHAUSTED
CAPTURE_FAILED
```

`blockers` 保存所有命中的阻断原因；`primary_status` 取下列处理链中最早发生的一项：

```text
MODEL_INCOMPLETE
SEARCH_INCOMPLETE
IDENTITY_UNRESOLVED
CORRECTNESS_UNVERIFIED
RESOURCE_EXHAUSTED
CAPTURE_FAILED
DEVICE_UNSTABLE
```

没有 blocker 时 `primary_status=COMPARABLE`，并按第 7 节报告 `PASS`、`EXCEED` 或 `BORDERLINE`。任何其他 primary status 都不得计算或宣称正式 10% 结论。单个 case 的 typed failure 不阻止其他 case 继续；只有 Stage 3 证明通用 CUPTI 采集或身份绑定机制失效，才阻止 Stage 4。

## 11. 执行阶段与 Gate

### Stage 0：冻结环境与无修改边界

交付：版本清单、设备清单、工作区状态、禁止修改声明。

Gate：所有版本和设备身份可追溯；生产代码相对起始提交无变化。

### Stage 1：冻结测例

交付：每个 case 的 factory、参数、specialization、输入、预期 launch、配置 digest、第 8 节独立理论工作量台账，以及 reference correctness 的参考实现、输入生成方式和数值容差。

Gate：GEMM、MHA、GQA 和大 elementwise 均有至少两个可形成规模对照的代表项；具体 operation、tile/vector 配置、理论 work、grid/wave/tail、cache 初态假设和正确性口径均已冻结；清单在运行正式模型和查看 CUPTI 数字之前冻结。

### Stage 2：模型侧预检

交付：每个 case 的完整 source-only JSON 报告和摘要。

Gate：每个冻结 case 都获得明确状态。只有模型 `complete`、latency finite positive、scenario 唯一且需要的搜索 `search_complete=true` 的 case 才进入 CUPTI 正式候选集合；同时保存 phase、work、cache、流水、grid、official callable、fallback、scenario 数量与选择证明和搜索证据。单项失败只记录，不修复，也不阻止其他项继续。

### Stage 3：CUPTI 身份预检

分别预检一项 8192 GEMM、一项大 unary elementwise、一项 8192 MHA 和一项 8192 GQA。MHA 与 GQA 即使最后调用相近的模型，也必须独立证明各自的 factory、persistent launch、输入准备与身份链。

Gate：CUPTI 能唯一定位目标 kernel；逐 launch 时间可导出；预热、实例数、grid/block 和设备状态符合协议。否则停止正式采集并记录工具阻断，不修改代码。

### Stage 4：完整采集

交付：冻结矩阵中所有 case 的原始 CUPTI 证据、逐 launch 表和环境记录。

Gate：每个 case 要么获得可比 CUPTI 中位数，要么获得明确的 typed failure；不得无声遗漏或换用 CUDA event。

这里的“所有 case”指 Stage 2 合格的 CUPTI 候选项；已经在更早阶段得到 `MODEL_INCOMPLETE` 等状态的项目保留该状态，不为没有正式预测的项目额外采集 CUPTI。

### Stage 5：误差复算与逐项归因

交付：总表、每个超 10% case 的分析卡、跨测例分析和 open questions。

Gate：

- 所有可比 case 的误差均可从原始 JSON/CSV 确定性复算；
- 每个 `>10%` case 都逐层检查第 9 节的八类差异；
- 每个可比 case 都与独立理论工作量台账核对并生成简要逐层审计；
- 每个结论有证据强度；
- 没有使用实测值修改模型；
- 生产代码仍与 Stage 0 冻结提交一致。

10% 是问题分界线，不是本轮必须通过的发布门。若只有少数或没有 case 达到 10%，报告必须如实呈现；本轮成果是准确暴露和解释现状。

### Stage 6：独立结果审计

独立 session 检查 case 冻结时间、kernel 身份、CUPTI 协议、误差复算、原因证据、漏项和无代码修改边界。

Gate：审阅者能够从原始证据复现总表，并确认结论没有把假设冒充事实。审阅意见未一致前不进入后续修复设计。

每个 Stage 的无修改 Gate 还必须核对 tracked diff 与 untracked-file 清单，只允许本计划第 2.1 节列出的证据和文档发生变化。

CUDA、TileLang 和 CUPTI 自动产生的 cache、build artifact 与临时文件必须写入仓库外的冻结实验目录。

正式结果还必须固定展示如下计数，且总数之间能够闭合：

```text
frozen cases
model complete
CUPTI captured
comparable
PASS
BORDERLINE
EXCEED
每一类 typed failure
```

精度比例的分母只能是 `COMPARABLE`，同时必须并列报告 `COMPARABLE / frozen cases` 覆盖率，不能用失败项退出可比集合来提高表面准确率。

## 12. 交付物

本轮最终保存：

1. 实验环境与版本清单；
2. 冻结测例矩阵和 measurement request；
3. 每个 case 的完整模型报告；
4. CUPTI 原始 trace、逐 launch CSV 和摘要；
5. 模型 best/worst、CUPTI 分布及误差总表；
6. 所有超 10% case 的分析卡；
7. 跨测例的共性问题清单；
8. 尚缺证据的 open questions；
9. 独立审阅结论。

结果报告至少包含：kernel、来源、完整实验参数、dtype、输入 shape/stride、tile 配置、grid/block、模型 best/worst、CUPTI median 与分布、误差、cache/traffic 摘要、主要限制资源、问题分类、证据强度和原始文件 digest。

## 13. 本轮之后

本轮结束时只形成事实台账，不实施修改。后续若要改代码，应先把多个 case 的共同原因合并为少量系统问题，另写设计方案并独立审阅。不得从单个失败 case 直接产生 hotfix。
