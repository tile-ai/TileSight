# TileOps 大参数扫描：首批误差分析

这是扫描过程中的证据记录，不是全仓完成报告。没有修改模型、解析器或 kernel。
测例沿用 [217 项清单](../manifests/tileops-large-only-all-concrete-cases-20260909.json)。
第 1 节的首批证据包是 17 项、41 次实测进程的历史快照；后续各节另附增量证据，不能把首包计数当成当前进度。
完整扫描继续执行；以下数值不代表全仓通过率，最新中途计数见[进度记录](tileops-large-only-reviewed-progress-20260909-cn.md)。

## 1. 测试条件和证据

183 H200，GPU UUID `GPU-3a3112ff-837c-3b87-38d1-cb203d656589`，
SM 1500 MHz、显存 3201 MHz。模型使用官方 TileSight H200 数据，不使用本地定标或 CUDA 编译产物。
实测使用 CUPTI kernel Activity，核对模型 PrimFunc 与实际 JIT PrimFunc 的 SHA-256。
每项比较要求三个独立进程均通过数值断言、活动数量和 GPU 身份检查；
进程内时长分布及进程间中位数漂移均须满足 5% 条件。

每进程 5 次预热、最多 20 次捕获；使用独立输入副本，副本总预算 16 GiB，至少 5 次捕获。
这里没有宣称逐次清空 L2。独立地址副本减少跨次输入地址复用，不等于测量了 L2 命中率，
也不能排除一次 kernel 内的复用。完整条件见各次捕获元数据及频率监控原始记录。

[首批证据归档](../manifests/tileops-large-only-early-evidence-20260909.tar.gz)
包含模型批次清单、CUPTI 进度快照及 GELU/Mish/GQA/ELU 完整模型报告。
SHA-256：`fa5bc05f532be717750b5e9ff875a9a917e5913ab38afab2115ace95a8d2ffd7`。
该快照保存 CUPTI 活动及逐进程判断；完整 nsys/SQLite、测试日志与监控文件仍保留在服务器，最终另行归档。

## 2. 已形成有效比较的结果

误差为 `(模型 / CUPTI - 1) × 100%`。CUPTI 是三个进程中位数的中位数。
下列 elementwise 均为 `67,108,864` 个 FP16 元素，不是小测例。
所有行均有三次有效采集，进程间漂移小于 0.64%。

| Case ID | Kernel | 模型 µs | CUPTI µs | 误差 |
| --- | --- | ---: | ---: | ---: |
| `af789b3a82ecc22f` | GQAPrefillDenseFwdKernel | 563.405 | 407.405 | +38.29% |
| `327507486088d7c4` | EluFwdKernel | 91.015 | 78.992 | +15.22% |
| `d4aef8c27cbbbee8` | GeluFwdKernel（erf） | 83.328 | 117.551 | −29.11% |
| `111ac659db0a5017` | GeluTanhFwdKernel | 92.399 | 102.175 | −9.57% |
| `721ad9e797d4a5dc` | HardsigmoidFwdKernel | 80.304 | 73.360 | +9.47% |
| `092648bcb188efd0` | HardswishFwdKernel | 83.328 | 74.623 | +11.67% |
| `d7da039780529a69` | HardtanhFwdKernel | 78.792 | 65.632 | +20.05% |
| `75718c86e30a250a` | LeakyReluFwdKernel | 76.677 | 65.663 | +16.77% |
| `2f78f02914dd847a` | MishFwdKernel | 126.047 | 183.487 | −31.30% |

GQA 参数：batch=1，sequence=8192，Q heads=8，KV heads=4，head dimension=64，
非 causal，FP16，tune=False。其他参数、原测试 ID 和实际分派身份可按 Case ID 在归档查询。
10% 只是调查阈值；不因 Hardswish 的 11.67% 差异调整常数。

## 3. 已确认：erf 的语义分类和工作量分类不一致

以下三个文件的本地 SHA-256 已与服务器环境记录逐一核对，相同；不是依据另一版本猜测。

1. `semantic_callees.py` 注册 `tirx.erf` 时，语义类别为 `sfu`。
2. `lowering/work.py::_expression_histogram` 重新按 `_SFU_TOKENS` 中的字符串识别 SFU；
   列表包含 exp/log/tanh 等，但不包含 erf。erf 因此进入默认 `arithmetic`。
3. `backends/tilesight_h200/operation_costs.py` 消费这个工作量类别，
   将 arithmetic 送入 CUDA 计算引擎；标量操作的 issue-equivalent 数量当前统一为 1。

GELU 实际提交给 TileSight 的三个 Timing 为：

| Phase | local latency | 资源 service |
| --- | ---: | --- |
| 读取 tile | 143.035 ns | DDR 143.035 ns、L2 53.811 ns、L1.5 47.088 ns |
| GELU 计算 | 48.581 ns | 只有 CUDA 48.581 ns，没有 SFU |
| 写出 tile | 143.035 ns | DDR 143.035 ns、L2 53.811 ns、L1.5 47.088 ns |

模型采用源码顺序串行组合，得到每工作单元 334.651 ns，249 个 wave，最后 32 个工作单元，
完整预测为 83.328 µs。报告同时明确假设每 SM 一个 resident CTA，不含 host dispatch。

**确定的问题是分类重复且不一致。** 不能据此声称把 erf 改成一次 SFU 就能消除 29.11% 误差：
一个数学 intrinsic 是否对应一次引擎操作，还需要核对官方 workload 接口的计数语义。
本轮只记录，不改分类、权重或吞吐。

## 4. Mish：已有 SFU 计费，不能套用 erf 的解释

Mish 的源码表达式为 `x * tanh(log(1 + exp(x)))`。
它的计算 Phase 已提交 CUDA service 30.366 ns、SFU service 220.143 ns；
读取、写出各 143.035 ns。当前组合为每工作单元 506.213 ns、249 waves，预测 126.047 µs。

实测 183.487 µs，低估 31.30%。这项不能归因于“完全漏掉 SFU”：SFU 输入确实存在。
待查方向是 exp/log/tanh 的 workload 数量与官方能力表口径，以及同一表达式内串行依赖的完成时间。
这些是候选原因，不是已经测得的瓶颈；本轮不读 SASS，不通过 kernel 时间反拟合参数。

## 5. GQA：当前走有限程序顺序，不是周期流水结果

这项完整模型报告的 `execution_kind=static_grid`，
`boundary_policy=source_program_order_serial`，明确写着 `no periodic II is claimed`。
27 条 Timing 经有限 region 的循环次数组合后，每工作单元 70.426 µs，8 waves，尾部 100 个工作单元。

因此，+38.29% 不能直接说成“TileSight 的最佳流水预测偏差”。
当前路径没有提交可证明的 periodic 流水，使用的是保守的源码顺序组合。
是否因此错失了实际 overlap，要继续核对该测例的 TIR 循环标注和调度提取证据；尚未证明因果关系。
27 条 Timing 的直接求和没有乘上各自循环次数，不能据此判定整个 attention 的资源瓶颈。

## 6. 其余偏高 elementwise：保留差异，不统一调访存系数

ELU、Hardswish、Hardtanh、LeakyReLU 分别偏高 15.22%、11.67%、20.05%、16.77%。
目前可证实的是当前程序顺序组合和官方 cost 输入，不是实测资源利用率。
后续按每项实际 Timing、运算数量、读写字节和 wave 组合核对。
GELU、Mish 同时存在明显低估，说明不能用一个全局带宽系数解释整批现象。

## 7. 有实测但无模型时间，仍单列

| Case ID | Kernel | CUPTI µs | 本轮模型状态 |
| --- | --- | ---: | --- |
| `6298aece6ce54e87` | SparseMlaKernel | 1855.971 | 依赖顺序未闭合 |
| `f74c3fe4a0a1057a` | GQAFwdWsPersistentCausalKernel | 7880.055 | 依赖顺序未闭合 |
| `09e08311a0a31a30` | GQAFwdWsPersistentCausalKernel | 263.886 | 依赖顺序未闭合 |

这三项均有三次有效 CUPTI 记录，但没有预测值，所以误差为空，绝不记录为 0%。
同一个 Kernel 类的不同参数测例分别保留，不能只选其中一个代表其精度。
多 GPU kernel 或含额外 Torch 活动的测例另见[扫描记录](tileops-large-only-reviewed-progress-20260909-cn.md)。

## 8. Lerp：实际捕获的是 weight=0，TIR 中保留了无消费者的读取

后续完成的 `18943355651f256d` 为 FP16、67,108,864 元素，
模型 106.847 µs，三进程 CUPTI 中位数 65.424 µs，偏高约 63.32%。
三进程均有效，进程间漂移约 0.37%。

官方 `test_binary_arith.py::test_lerp_op` 在测试函数内依次遍历
`weight=[0.0, 0.3, 0.5, 0.7, 1.0]`。桥接器捕获第一项，元数据明确保存 `_weight=0.0`。
模型和运行时 PrimFunc 摘要一致：`b42f558dca414e8c7aebf389d29d3a3fda9ad4cf5f4c591916f010c4692cf0af`。

实际 TIR 的主体为：

```text
copy a → a_reg
copy b → b_reg
y_reg[idx] = a_reg[idx]
copy y_reg → y
```

可以从这棵树直接证明 `b_reg` 没有消费者，但当前模型仍计入了对 B 的读取。
这是源码层保留的死读影响工作量的具体证据；没有读取编译产物，所以不声称已经观测到机器码如何删除它。
65 µs 的实测与此前同规模单输入读写更接近，只作为与该解释一致的现象，不独立证明因果关系。

另加 `weight=0.3` 的独立测例，只用于区分常量特化和普通 Lerp。它不替换 weight=0 的失败记录。
两者属于同一 Kernel 类，必须保留两个 case ID；按类去重不能吞掉显式补充的参数探针。
本轮没有修改死代码消除、访存计数或 bandwidth 参数。

[Lerp 证据归档](../manifests/tileops-large-only-lerp-evidence-20260909.tar.gz)
包含具体输入/配置、模型报告、TIR、第一进程捕获元数据以及包含三次结果的进度快照。
SHA-256：`ff4054ac86805f9c3f72bd5e4942453e5ff7e42dcc45e9b77c79435ba7d5f2c6`。

## 9. 第二批逐项核对：PReLU、Pow、布尔取反、BMM

以下四项都通过三次独立进程的正确性、单 kernel Activity、频率及稳定性检查。
它们来自正在运行的全仓扫描，不是额外重跑。误差定义为 `(模型 / CUPTI - 1) × 100%`。

| Case ID | 实际测例 | 模型 µs | CUPTI µs | 误差 |
| --- | --- | ---: | ---: | ---: |
| `cb5c071950856481` | PReLU，FP16，67,108,864 元素，64 个权重 | 112.293 | 65.615 | +71.14% |
| `5f89663b408f85eb` | Pow，两个 FP16 输入，各 67,108,864 元素 | 112.896 | 267.823 | −57.85% |
| `4af73a4ad5fa14d8` | BitwiseNot，bool，67,108,864 元素 | 35.508 | 196.751 | −81.95% |
| `212f9f2780424461` | BMM，batch=1，M=N=K=8192，FP16 | 10606.709 | 3507.655 | +202.39% |

### 9.1 PReLU：同地址广播被当成重复数据流

真实 TIR 中每个 CTA 处理 2,048 个元素，权重地址为：

```text
idx = bx * 2048 + k             # 0 <= k < 2048
ch = idx // 1048576 % 64
w = weight[ch]
```

1,048,576 是 2,048 的整数倍，因此对固定 bx，整个 CTA 的 ch 恒定。
全部输入只有 64 个 FP16 权重（128 bytes），这不是额外的 128 MiB 逐元素输入。
这一点可由索引和取值范围直接证明，不需要读取 CUDA 或机器指令。

实际提交的三项 memory Timing（X 读、weight 读、Y 写）均为 DDR 143.035 ns；
另有 CUDA 21.871 ns，合计每工作单元 450.976 ns，再组合 249 waves。
weight 对应的是 `source.occurrence.5.phase.3102382954b9eaf33e15`。
当前 `_standalone_global_cache_accesses()` 对独立访问的逻辑字节使用全 miss 假设，
没有把此处可证明的同地址广播转换为去重后的流量。

按当前模型的线性组合，weight 项贡献约 35.616 µs。这是模型账目的分解，
不是“删除这一项就会预测正确”的主张；仍需区分广播、缓存、算术和固定成本。
后续方案应统一处理访问地址的重复性，不能按 PReLU 类名加例外。

### 9.2 Pow：语义表与工作量分类不一致

TIR 明确保留 `pow(float32(a), float32(b))`，结果再转回 FP16。
`semantic_callees.py` 将 `tirx.pow` 登记为 SFU；但是 `lowering/work.py`
的表达式 histogram 使用另一份名称匹配表，缺少 pow，最终实际 Timing 只有 CUDA 24.294 ns，
没有 SFU service。三次全局搬运各 143.035 ns，合计得到 112.896 µs。

这与第 3 节 erf 是同一种维护问题：语义认定与 workload 分类不共用事实。
已证明的是分类/路由不一致，尚未证明将 pow 简单计作一次 SFU 就能解释 −57.85%。
pow 的等效工作量应与官方 TileSight 能力表的单位核对，不从此 kernel 时间反拟合。

### 9.3 布尔取反：当前确实是纯带宽下界，尚不能归因于漏算字节

实际 TIR 为 262,144 个 CTA，每 CTA 256 threads，每线程处理一个 bool：

```text
y[bx * 256 + i] = (x[bx * 256 + i] == False)
```

模型按 bool=1 byte 计量。每 CTA 有 256 bytes 读和 256 bytes 写，
对应 DDR 17.879 ns；CUDA 为 1.214 ns，两者采用最大值作为 phase 完成时间。
1,986 waves 得到 35.508 µs，与整个 128 MiB 流量的理想带宽时间一致。
因此不能把这项直接归因于“bool 按 bit 计”或“漏掉写流量”：当前账目不支持这些解释。

仍需研究的方向是大量短 CTA 的设备分派/完成成本，以及逐线程单字节访问能否达到当前理想带宽。
本轮不读取机器指令，不能声称已确认访存合并或指令效率；CUPTI 仅证明完整 kernel 时间为 196.751 µs。
这也是“输入元素超过 8K”不等于“单 CTA 足够大，固定成本可忽略”的实例。

### 9.4 BMM：已经使用周期 DAG，内存计费比 tensor 更值得优先核对

不能把这项与第 5 节 GQA 一并解释成没有周期分析。BMM 的实际报告包含：

- 64×64×64 tile，128 次 K 迭代，`num_stages=2`。
- 两个容量为 2 的 pipeline buffer、load→MMA 依赖，以及 accumulator 的 distance=1 carry。
- 两个 load 的 DDR service 各 286.070 ns；MMA tensor 82.884 ns、SMEM 88.200 ns。
- TileSight resource lower bound 为 572.140 ns，best/worst II 都为 660.340 ns。
- 每工作单元 84.854 µs，125 waves，有限边界组合后为 10606.709 µs。

当前 II 等于两个 load 完成时间加 MMA 完成时间。只把 II 降到已算出的资源下界，
稳态部分最多减少约 13.36%，远不足以消除 +202.39% 的总差异。
因此只研究流水重叠、保持现有 memory service 不动，不足以解释本例。

每个 load tile 有 8,192 bytes，当前 DDR 时间与全量读取该 tile 的服务时间相符。
按 16,384 个 CTA × 128 次迭代 × 两个 tile 计算，逻辑读取总量为 32 GiB，
而 A/B 两个输入的唯一数据总量是 256 MiB。二者不相等本来是正常的，
关键在于重复访问中有多少被缓存服务，而非全部由 DDR 服务。
TIR 的 A 地址不随 bx 变化、B 地址不随 by 变化，可直接看到跨 CTA 复用机会。

当前顶层 profile 只保存 memory projection 的 digest，未展开本次具体 cache evidence；
不能仅凭 Timing 断定究竟是哪条 cache 投影拒绝条件或哪次 fallback 导致这一结果。
后续应核对同一输入下的 cache projection、miss rate 与实际绑定，明确原因后统一设计。
本轮先保留“全量 DDR 式计费及可证明复用机会”这一事实，不补写未经验证的 cache 根因。

### 9.5 证据与边界

[四项原始证据](../manifests/tileops-large-only-four-case-evidence-20260909.tar.gz)
SHA-256：`d50224c59672f4ba9a25e141f5e342d716e65f46e93dee6733bdb9555819dacf`。
包含四项 TIR、模型报告、实际参数和源码身份、三次捕获/测试/设备监控 JSON、日志，
以及 `progress-report-r4` 的中途汇总（含原始 session 记录）。完整 nsys/sqlite 仍保存在服务器，
不是本压缩包的组成部分，最终扫描归档时另行列出。

以上区分已证明事实与待查解释；没有修改分类、访存、流水模型或测试 kernel。

## 10. 有限循环和 memory Timing 的次数不一致

下面的核对只读取本次保存的 TIR、region 和 Timing，不重新跑模型。
官方 H200 microbench 的 DDR 带宽为 4.2 TB/s，`hw_usage_from_resources()` 默认 `max_util=0.9`，
其 per-SM 服务公式为 `seconds = bytes / 4.2e12 * 132 / 0.9`。
因此可以反算 Timing 所代表的字节数，再沿保存的 region tree 乘上有限循环次数。
这叫核对模型账目，不是从 CUPTI 时间反推真实流量。

### 10.1 DeltaNet FP32：一次行读取被计成整个矩阵，再重复 64 次

`f7ec5aa24a345c6b`：batch=8192，heads=4，dim_k=dim_v=64，FP32。
模型 9847.979 µs，CUPTI 1400.407 µs，误差 +603.22%，三次测量有效。

TIR 的第一段为：

```text
for kk in range(64):
    k_val = k[bx, by, kk]
    q_val = q[bx, by, kk]
    for j in parallel(64):
        h_val = state[bx, by, kk, j]
        sk_frag[j] += k_val * h_val
        sq_frag[j] += q_val * h_val
```

对一次 kk 迭代，k/q 各读一个 FP32，state 读一行 64 个 FP32。
但保存的实际 Timing 和 region 组合如下：

| 读取 | 单次 TIR 逻辑 bytes | Timing 对应 bytes | 外层 region 次数 | 最终计入 bytes |
| --- | ---: | ---: | ---: | ---: |
| k_val | 4 | 256 | 64 | 16,384 |
| q_val | 4 | 256 | 64 | 16,384 |
| h_val 行 | 256 | 16,384 | 64 | 1,048,576 |

完整 64 次循环的 h_val 逻辑读取应为 16,384 bytes，而此处 memory service 已先带上 64 倍，
region 又重复一次 64。这一条的模型贡献约为 `572.140 ns × 64 × 249 waves = 9.118 ms`，
足以成为本例模型偏高的主要组成，不能解释成单纯 FP32 比 FP16 慢。

对应 state phase 为 `source.occurrence.5.phase.3102382954b9eaf33e15`；
父 region `resolved_region:855a32f778f59a751a15` 明确保留 `finite_loop, trip_count=64`。
region 的 axis ownership 同时将 `axis:0007` 标为 `finite_region`。
因此问题不是树中缺少循环，而是 memory service 与有限 region 的次数合同未一致执行。
尚未通过中间 cache evidence 定位具体函数中的重复来源，不在此报告中猜一行代码作为修复点。

### 10.2 GroupConv1d：另一个 31 次重复计费的实例

`0207c7ddfb86f456` 的输入为 FP16 `[1,64,128]`，groups=64，kernel_size=31，
输出同为 `[1,64,128]`。模型 17.200 µs，CUPTI 2.720 µs，误差 +532.35%。

TIR 中 kw 是 31 次有限循环，每次在 128 个输出位置上读取输入和权重。
即使先忽略边界 predicate 和权重广播，一次 kw 的逻辑读取也只是 `128 × 2 inputs × 2 bytes = 512 bytes`。
实际计算 phase 的 DDR 554.260 ns 对应 `15,872 = 512 × 31 bytes`，
外层 `finite_loop` 又有 `trip_count=31`，重复计入了同一循环因子。

phase 为 `source.occurrence.5.phase.3102382954b9eaf33e15`；父 region 为
`resolved_region:589c6b020490e6fb1bd8`。谓词、广播和只有 64 个 CTA 的尾波影响仍需分开核对，
但无需这些细节就能指出次数不一致。后续应与 DeltaNet 一起修订统一合同，而不是按算子修补。

### 10.3 DeltaNet FP16：部分 transfer 的四次循环没有进入最终账目

`0f0b65033be3829d` 的 batch/heads/dim 与 FP32 相同，dtype 为 FP16。
模型 207.850 µs，CUPTI 1297.991 µs，误差 −83.99%。两者不是只改 dtype 的同一份 TIR：
FP16 源码用 shared tile 分块读状态，有两段 `kt=0..3`、`num_stages=2` 的循环。

模型报告说明：周期区域内含有限循环，当前改用完整树的串行组合，不声称周期 II。
最终 region tree 中只剩一次 16 次的内部有限循环，两个 kt 的四次重复应由 Work 承担。
但是两个状态 transfer 的 Timing 各为 DDR 71.517 ns，只对应一次 16×64 FP16 tile，即 2,048 bytes；
它们在最终 region tree 中各只出现一次，也没有外层四次重复。
每段 kt 从 TIR 应读 `4 × 2048 = 8192 bytes`，当前提交的搬运账目只覆盖了四分之一。

两个 occurrence 为 `source.occurrence.3.phase.f9e60f9f9122e390f377` 和
`source.occurrence.13.phase.d535d218fcd2d33e8238`。
同一报告的尾部复合 pointwise phase 却已包含四次的工作量；不能对整棵树统一乘 4。
这说明 transfer 与其他 workload 的次数处理还不统一。

补上这两条搬运也不能宣称会解释全部 −83.99%；剩余的依赖链、scalar 计算服务和完成时间仍待核对。
本轮结论仅为结构化计费账目存在可复现的不一致。

### 10.4 后续统一解决方向，不在本轮实施

同一个 region 的每个循环因子，需要能逐项回答：由 Work 计数，还是由 TileSight region 重复？
不仅检查 semantic/work 的声明，还应检查实际进入 Timing 的 memory/compute 服务是否遵守该声明。
当前证据同时出现多计和少计，不能通过一个全局系数修正。
后续设计应以这三项反例及正常 GEMM/Attention 为同一组合同验证输入。

只读源码检查还定位到一个共同的接口缺口：

- `CacheProjectionRequest` 虽有 `multiplicity` 字段，但默认是 None。
- 当前 `bind_source_memory_costs()` 构造该请求时没有传这份次数记录。
- 通用 cache 投影在 `multiplicity is None` 时只重建选中 periodic 的轴，
  arithmetic/elementwise 等访问仍乘入其余 domain extent；不知道哪些有限循环已由外部 region 重复。
- source Work 则另行接收 `finite_region_axis_ids` 和 `lift_periodic_axes`。
  串行降级时后者可以为 False，而 cache 请求仍根据原图的 periodic 标注另行解释次数。

因此两个组件确实没有消费同一份完整的次数决定。这与上述账目错位一致，
是后续统一设计必须处理的边界问题；不是建议仅在某个调用上补一个参数就宣称全部修好。
本次没有重跑中间 projector，仍将每个 case 的最终具体分支归因留待后续方案验证。

[循环计数证据归档](../manifests/tileops-large-only-loop-count-evidence-20260909.tar.gz)
SHA-256：`9bb3e2e0e1c16a506ee918eca2bed5ace42b81f04a73e023c8454a4809a73faa`。
包含两条 DeltaNet、GroupConv1d 和下节 Conv2d 的完整模型/TIR、参数身份、三次测量元数据/日志，
以及 r4 中途汇总；完整 nsys/sqlite 仍保存在服务器。没有修改任何模型或 kernel。

## 11. 8K 条件与短运行时间必须同时披露

本轮卷积的规模规则是总输入元素不少于 8,192，而不是每个空间维度均大于 8K。
这项规则在测例清单中有明确 `size_evidence`，不能在最终报告里改述为所有测试都很耗时。

例如 `2b4941e2042ae22b` 的 Conv2d 输入为 `[1,3,112,112]`，37,632 个元素；
输出 `[1,64,56,56]`，49 个 CTA，实际只有 3.136 µs，模型约 0.889 µs，误差 −71.66%。
输入规模符合当前规则，但 grid 小于 132 SM、只有一轮尾波，且模型不包含 kernel launch。
因此完整 kernel 的固定成本与按全机能力分摊的每 CTA 时间都不可直接忽略。
这里只列出差异来源候选，不把 2.247 µs 全部声称为 launch overhead 的实测结果。

此类短测例继续保留，不用更换参数掩盖误差；最终报告将规模字段、grid 与实际时长同时展示，
和真正多 wave 的大测例区分。若后续需要更长时长的压力测试，应作为新测例追加，而非替换本记录。

## 12. GEMV：显式线程域内的逐线程工作不能等同于整个 tile 工作

`f508b0e63a04d4ba`：FP16 向量 `[8192]` 与矩阵 `[8192,8192]`，
模型 36.642 µs，CUPTI 55.536 µs，误差 −34.02%，三次测量均有效。
grid 为 1,024 CTA；线程域是 `tk=0..31`、`tn=0..7`，共 256 threads。
每个 CTA 处理 8 行，每轮 K 搬运一个 8×256 FP16 tile，K 共 32 轮。

TIR 明确写出了每个线程的本地循环，而不是 `T.parallel` 表示的整个逻辑 tile：

```text
for tk in threadIdx.x(32):
    for tn in threadIdx.y(8):
        for bk in pipelined(32):
            copy B[8,256] → shared
            for _k in vectorized(8):
                a_local[_k] = A[bk * 256 + tk * 8 + _k]
            for _k in serial(8):
                c_accum[0] += float(a_local[_k]) * float(shared[tn, tk * 8 + _k])
        thread_allreduce(..., tk)
```

逐线程 shared 读取每轮为 8 个 FP16；整个 CTA 的 256 个线程分别读不同位置，
应为 `256 × 8 × 2 = 4096 bytes`。
实际提交的 shared-read service 只有 0.086133 ns；依据官方 shared 带宽 27.2447 TB/s、
0.9 利用系数和 132 SM 反算，它表示 16 bytes，即一个线程的读取量。
相比之下，同一轮的 collective copy 正确计了整个 4,096-byte tile（DDR 143.035 ns）。

对应算术 phase `source.occurrence.3.phase.f9e60f9f9122e390f377` 的 CUDA 服务只有 0.094872 ns。
不应把该值作为 256 个线程一起执行这些标量表达式的整个 CTA 工作量。
当前周期 II 143.121 ns 几乎落在 B 搬运的带宽下界上；32 次迭代、8 waves 得到 36.642 µs。

这与第 10 节的有限循环次数问题不同：这里需要区分 collective tile 操作的逻辑域和
显式线程绑定内标量操作的执行域。不能统一对所有 phase 再乘 256，否则已经是 CTA tile 的 copy 会重复计数。
也不能仅按 kernel 类名认定一条路径属于 GEMV；应由线程域、local/shared 索引和操作语义确定计数。
缺失这部分工作量已可由 TIR/Timing 证明，但尚未证明补齐后就能解释整个 −34.02%，
每线程依赖和访存完成时间仍需另外核对。

## 13. 正常 GEMM 与新增 GLA 对照

本轮也保留通过的实际测例，不能只列大误差。

| Case ID | 参数 | 模型 µs | CUPTI µs | 误差 |
| --- | --- | ---: | ---: | ---: |
| `89fb6fdbc806d77f` | BF16，M=N=K=8192，trans_a=False，trans_b=False | 2417.244 | 2414.783 | +0.102% |
| `137d960a69ab53c9` | FP16，M=N=K=8192，trans_a=False，trans_b=True | 2417.244 | 2416.447 | +0.033% |
| `195c72c2729cc3f3` | GLA FP32，batch=8192，heads=4，dim_k=dim_v=64 | 9415.845 | 1696.708 | +454.95% |

两项 GEMM 的 CTA tile 均为 128×128×64、3 stages。以上使用 `kernel_body_latency.seconds`
（periodic best-order 对应的有限时间）比较，原报告的 worst-order 时间 2617.042 µs 也保留，
没有事后从范围里挑选一个更接近 CUPTI 的值。
三次独立测量和前面的桥接 smoke 不混用，参考/参数/输入身份均随证据保存。

GLA 又出现第 10.1 节相同的状态行重复计费：TIR 在 kk=64 的循环中每次读 64 个 FP32，
`source.occurrence.8.phase.393932f526906b7e05f6` 的 DDR Timing 却为 572.140 ns，
相当于 16,384 bytes，然后外层 `finite_loop, trip_count=64` 再重复。
这一相同接口问题跨 DeltaNet、GLA 和卷积出现，支持在扫描后统一修订次数合同，
而不是分别修复各 kernel。

[GEMM/GEMV/GLA 证据](../manifests/tileops-large-only-gemm-gemv-gla-evidence-20260909.tar.gz)
SHA-256：`e56c1ae1f097054a4171beee36bbc2edb8180285504506e09ea0f98ed506461c`。
包含四项原始 TIR、模型/参数报告、三进程捕获/测试/设备记录及 r5 中途汇总。
完整 nsys/sqlite 留在服务器最终归档。上述工作均为只读分析，没有修改模型。

## 14. 三项归一化：cache 已参与，并非统一漏接访存分析

| Case ID | 捕获到的输入、dtype 与 grid | 模型 µs | CUPTI µs | 误差 |
| --- | --- | ---: | ---: | ---: |
| `0278b776fe95910f` | LayerNorm `[1024,8192]` FP32，1024 CTA | 28.990 | 24.368 | +18.97% |
| `aaf4cecd5d9c4e7a` | InstanceNormNoAffine `[32,8192]` FP32，32 CTA | 2.811 | 3.360 | −16.33% |
| `e2a06f9e394f519c` | GroupNorm `[16,8192]` FP16，16 CTA | 2.611 | 2.592 | +0.72% |

三项均有三次有效测量，进程间中位数范围分别为约 0.33%、1.43%、0%。
表中 shape 是实际 kernel 参数，不是直接套用上层 Op 的逻辑维度。

LayerNorm 每 CTA 的关键 Timing 为：

- X 从 global 搬入、Y 写回：DDR 各 1144.279 ns。
- shared 与 fragment 的两次拷贝：SMEM 各 176.400 ns。
- 两次 8192 宽 sum：CUDA 各 24.284 ns。
- 带 weight/bias 的归一化 phase：L2 860.977 ns，CUDA 97.149 ns，取最大值。

最后一项没有 DDR service，因此可以明确说这一例的权重/偏置服务已使用缓存分析的结果。
不能把 +18.97% 归为“完全没有接入 cache”，也不能直接认定权重广播都按 DDR 收费。
全序组合得到每工作单元 3.624 µs，再组成 8 waves。需进一步研究这种 phase 顺序、
shared 搬运和资源完成时间与实际实现的差异；本次没有发现足以单独解释该偏差的确定计数错误。

InstanceNorm 的归约/均值/方差部分与 LayerNorm 很相似，但是没有 affine weight/bias，
只有 32 个 CTA，完整测量只有 3.360 µs。按全机吞吐分摊的服务、短 CTA 完成成本和尾波都可能影响误差。
仅凭两个 kernel 的总时间不能区分这些因素，不能据此单独调整 reduction 或带宽系数。

GroupNorm 的总时间很接近，也不能反证前两项完全正确：dtype、工作单元数量、访问模式均不同，
不是严格的单变量对照。这里没有使用 TIR→机器码映射，因而不声称测到了两次 reduction 的独立 latency。

[归一化原始证据](../manifests/tileops-large-only-norm-evidence-20260909.tar.gz)
SHA-256：`c49a52de6619ddf2acdc3266af7d5411cc6615892a759e487a750cbd2d0f3146`。
包含实际参数/TIR/模型及三个独立进程的捕获、测试、设备记录；完整 nsys/sqlite 留在服务器。

## 15. SSDDecode：谓词限制访存，但不一定限制同一片段的全部计算

`e3e4ba9284292dbd`：batch=8192、heads=4、d_head=64、d_state=16，
state 为 FP32，x/B/C 为 FP16。模型 545.798 µs，CUPTI 443.325 µs，误差 +23.11%。
三次测量均有效，进程间中位数范围约 0.0325%。

源码每 CTA 用 `(pp=4, nn=32)` 的逻辑 tile，而实际状态维度只有 16：

```text
valid = p_idx < 64 and n_idx < 16
old_s = if_then_else(valid, state[..., n_idx], 0)
dA_val = exp(dt_frag[pp] * A_val)
new_s = ...
if valid:
    state[..., n_idx] = new_s
...
if nn == 0:
    y_out[..., p_idx] = y_smem[pp, 0]
```

在这些具体参数下，state 行的有效读取/写入各为 `4 × 16 × 4 = 256 bytes`。
但对应 state 读取和写回 Timing 各为 DDR 17.879 ns，表示 `4 × 32 × 4 = 512 bytes`。
最终 y_out 只有 pp 的四个 FP32 输出，即 16 bytes；其 Timing 仍为 17.879 ns，表示 512 bytes。
输出 occurrence 为 `source.occurrence.30.phase.5084a7bff8ff98398184`。

这不是变量值拿不到：本次 scalar context 明确有 d_state=16、block_n=32，
对应 TIR 的不等式和相等谓词也都保留。当前采用的完整逻辑域访存量没有收窄到有效点集。
尤其 y_out 的模型流量是实际逻辑输出的 32 倍，是可直接核对的计费差异。

不能把整个 phase 都乘 1/2 或 1/32：例如 exp 在源码里位于访存谓词之外，
对 nn 的整个 32 范围仍有表达式计算；是否被后端优化是另一件事。
需要分别记录每次访问和每个表达式的执行条件，而不是仅给整个 phase 一个统一有效比例。
shared reduction 的 `nn < stride` 也应按同样原则核对；本轮不修改这些处理。

当前 524,288 CTA、3,972 waves；上述流量差异会累计，但仍不能把总误差全部归给这一项，
因为分派、依赖完成时间等可能产生方向相反的误差。实际完整时间不是 phase 时间的实测拆分。

## 16. MHCPost：理想服务时间偏低，尚未确定单一根因

`c7d14534e93d38eb`：x_layer_out `[8192,1280]` BF16、h_post `[8192,4]` FP32，
x_res/x_out `[8192,5120]` BF16。模型 77.611 µs，CUPTI 103.312 µs，误差 −24.88%。
三次测量均有效，进程间中位数范围约 0.123%。

TIR 用 163,840 个 CTA，每个 CTA 128 threads，处理 4×64 个输出。
主要步骤是将 h_post、x_layer_out、x_res 搬到 shared，
在 shared 上计算乘加，再转换为 BF16 写出。没有周期循环。
实际提交的五个 phase 完成时间为 0.210、4.470、17.879、22.050、17.879 ns，
其中 22.050 ns 由 SMEM 服务决定；串行相加得到每工作单元 62.489 ns，再组合 1,242 waves。

这项确实消费了 shared 服务，不是完全漏掉 SMEM；h_post 也含缓存后的低 DDR 服务。
在已查的 TIR/Timing 中没有发现足以确定根因的循环重复或 dtype 字节错误。
需继续研究小 CTA 的分派/完成成本、同一 phase 内资源重叠以及 shared 访问效率。
这些是可能解释，不是已经通过硬件计数器测得的瓶颈，也不以 25.701 µs 的总差额拟合固定开销。

[SSD/MHC 证据](../manifests/tileops-large-only-ssd-mhc-evidence-20260909.tar.gz)
SHA-256：`062f26c8f2193a374a46b6619b2ae08e0c70d610ac998da537d3081962b7b44e`。
包含两项原始模型/TIR/参数及三进程捕获/测试/设备 JSON。完整 nsys/sqlite 留在服务器。

## 17. AdaptivePool2d：两层有限循环被访存工作量和执行结构重复计算

两例实际输入均为 FP16 `[1,128,55,57]`，共 401,280 个元素，输出为 `[1,128,7,7]`。
它们满足输入规模要求，但只有 25 个 CTA，实测约 5 µs；不能把“输入超过 8K”称为长时间 kernel。

| Case ID | Kernel | 模型 µs | CUPTI µs | 误差 |
| --- | --- | ---: | ---: | ---: |
| `9f3f6ce2daf4c456` | AdaptiveAvgPool2d | 117.324 | 4.944 | +2273.07% |
| `728d769ff3804f94` | AdaptiveMaxPool2d | 117.583 | 4.896 | +2301.62% |

两例各有三次有效测量，进程间中位数范围分别为约 1.29%、1.31%。
平均池化三次中位数为 4.944、4.928、4.992 µs，最大池化为 4.864、4.928、4.896 µs。

TIR 中每 CTA 256 个逻辑输出，输入窗口用 `for kh, kw in T.grid(9, 9)` 遍历。
固定一次 kh/kw 时，不考虑窗口谓词和最后一个 CTA 的无效输出，读取上界为 `256 × 2 = 512 bytes`。
但实际 read phase 的 DDR service 为 1448.229 ns，按本轮官方 H200 带宽、0.9 利用率和
132 SM 的分摊公式逆算，表示 `41,472 bytes = 512 × 81`。

与此同时，完整时间的 region tree 仍包含两层 trip_count=9 的 finite loop，
该 phase 又执行 81 次。因此窗口循环次数同时进入了单次访存量和外层重复结构。
平均池化对应 occurrence 14（`phase:49584e4e2a4a10172289`），
最大池化对应 occurrence 15（`phase:d535d218fcd2d33e8238`）。
这与前述 DeltaNet FP32、GLA FP32、GroupConv1d 的有限循环重复计数属于同一类可核对的问题。

这里逆算的是模型提交的服务所代表的字节量，不是硬件测得的 DDR 流量。
窗口有效谓词、跨输出复用以及尾 CTA 还会影响实际访问；修正 81 倍重复也不意味着总时间必然与 CUPTI 相等。
本轮仅保存证据，不调整循环、cache 或固定完成时间的实现。

[AdaptivePool 原始证据](../manifests/tileops-large-only-adaptive-pool-evidence-20260909.tar.gz)
SHA-256：`4f97b13cbf6d83b0882abbd19dd3d8016c26f6f4f73459afe04cca9500e01ad8`。
包含两个 case 的参数、TIR、模型和三进程测量记录；完整 nsys/sqlite 留在服务器。

## 18. EngramDecode：缓存服务同样受有限循环重复计数影响

`2130cee7d6335934`：batch=8192、d_mem=512、d=256、max_conv_len=12、
conv_kernel_size=4、dilation=3、FP16，128 threads/CTA，8192 CTA。
模型 199,345.095 µs，CUPTI 1,298.791 µs，误差 +15,248.51%。
三次测量均有效，进程间中位数范围约 0.108%。

主要源码结构是每 CTA 处理一条数据：

```text
for i in range(512):
    for j in parallel(256):
        k[j] += e[i] * float32(W_K[i,j])
        v[j] += e[i] * float32(W_V[i,j])
```

固定一次 i，W_K、W_V 各读取 `256 × 2 = 512 bytes`。
实际两个 occurrence 3、4 的 Timing 各为 L2 3089.482 ns、L1.5 3013.622 ns，
没有 DDR service；因此这项不能归因为“没有 cache 分析”。
同一模型中 512-byte h_local 读取的 L1.5 service 是 5.885980 ns，
上述权重读取恰好是它的 512 倍，对应整个 i 循环的 262,144 bytes，而不是一次 i 的流量。

region `resolved_region:2d539af8520a4e0931dc` 又以 trip_count=512 执行这两个 occurrence。
仅这一段就贡献 `2 × 3089.481692 ns × 512 × 63 waves = 199,308.643 µs`，
占整个预测的约 99.98%。这确定了数量级错误所在：缓存层服务的工作量与外层循环重复范围不一致。
它不是测量抖动，也不是单纯把 DDR 利用率从 0.9 改成 1.0 可以解释的问题。

其他有限循环并非一律出错：本例 p=3、s=11 没有成为独立 finite region，
相应工作量可在 phase 内计入；不能无条件删除所有循环乘数。
修复应核对每个轴由 phase 工作量还是执行 region 唯一承担，但本轮只记录，不实施。
即便消除上述重复，真实矩阵向量累加的依赖完成时间、缓存共享及其余工作仍须重新核对，
不以总误差反推一个补偿系数。

[Engram 原始证据](../manifests/tileops-large-only-engram-evidence-20260909.tar.gz)
SHA-256：`d3f9fea07c2dcf53b492260b5ea094dfda018ab9129063532182ef1a4aed4082`。
包含参数/TIR/模型和三个进程的捕获、测试、设备、日志记录；完整 nsys/sqlite 留在服务器。

## 19. GatedDeltaNet 与 GLA：dtype 分支改变源码结构，计数错误的方向也不同

以下三例均为 batch=8192、heads=4、DK=DV=64，三次测量均满足比较条件。

| Case ID | 实际 Kernel / dtype | 模型 µs | CUPTI µs | 误差 |
| --- | --- | ---: | ---: | ---: |
| `19b548e8b7af36b8` | GatedDeltaNetDecodeFP32 / FP32 | 9848.032 | 1428.422 | +589.43% |
| `83405a605c4fdeae` | GatedDeltaNetDecode / FP16 | 4930.072 | 2135.201 | +130.90% |
| `251cf0552edbe1b0` | GLADecode / FP16 | 131.199 | 962.809 | −86.37% |

前两例的源码都先用串行 kk=64 读取 state 的一行并更新累加器，
后面再用 kt=4、num_stages=2 的循环写出新 state。
首段 occurrence 8 的单次 state 读取应分别为 `64 × 4 = 256 bytes`、`64 × 2 = 128 bytes`。
提交的 DDR service 却分别为 572.140、286.070 ns，对应 16,384、8192 bytes；
它们又处于 trip_count=64 的 finite region 内，均有确定的 64 倍重复计数。
这里不能把 FP16 路径直接等同于 DeltaNet FP16：它的首段确实是 kk=64，而不是 kt=4 内嵌 kk=16。

GLA FP16 则与前述 DeltaNet FP16 类似：两个 kt=4、num_stages=2 的循环中，
第一个包含 kk=16 的有限循环。当前后端因 periodic region 内含 finite loop 而明确改用 source-serial 组合。
最终 region tree 只有 kk=16 的 finite loop，未保留 kt=4 的独立重复节点。
两次 T.copy（occurrence 5、13）各提交 DDR 71.517 ns，即一个 `16 × 64 × 2 = 2048 bytes` tile，
在该树中各执行一次；但源码每次 T.copy 都执行四次，需要搬运 8192 bytes。
另一方面最终 new_state phase 的 DDR 286.070 ns 已包含四个 tile 的 8192 bytes。
因此不能将整个串行图统一乘 4：copy 与 pointwise 的循环计数处理并不一致。

这些核对说明两种方向的误差可以来自同一处职责不一致：执行结构、普通访问工作量和 tile copy
并未统一决定循环次数由哪一层承担。它们不是“某类 kernel 应统一加一个系数”。
已确认的缺失/重复仍不能解释所有实际依赖与完成时间，修复后需另行比较；本轮没有改代码。

[GatedDeltaNet/GLA 原始证据](../manifests/tileops-large-only-gated-gla-evidence-20260909.tar.gz)
SHA-256：`1a3cd816dcc88a4138d0b79eea4ab63ca68f579d4b7dedc634eefb3ae2e594d3`。
包含三例模型、TIR、参数及三进程测量 JSON；完整 nsys/sqlite 留在服务器。

## 20. 大规模逐元素测例：逐项服务核对，不统一调整带宽

下面各例均为 67,108,864 个元素，已经满足三进程有效比较条件。
除单列的 int32 位运算及 bool 输出外，输入、输出为 FP16。
这里补齐第 6 节尚未展开的检查；GELU、Mish、PReLU、Pow、Lerp、bool BitwiseNot 的独立问题见前文。

所有下表使用 T.copy 的 2048-element 测例均为 32,768 CTA、249 waves。
每次 FP16 tile load/store 的模型 DDR service 为 143.035 ns；int32 为 286.070 ns。
单目读写计两次，双目读写计三次；检查到的 dtype 和 tile 字节量没有缺失或重复。
完成时间按源码次序相加，所以计算服务也会增加完整时间，并未与前后 copy 自动重叠。

| Case ID | Kernel | 误差 | 计算 phase ns | 本项核对结论 |
| --- | --- | ---: | ---: | --- |
| `327507486088d7c4` | ELU | +15.22% | 6.072 + 73.381 | 含条件处理和 SFU；不能称为漏计 exp |
| `092648bcb188efd0` | Hardswish | +11.67% | 48.581 | 算术与两次搬运串行；本轮不强行消除这一级差异 |
| `d7da039780529a69` | Hardtanh | +20.05% | 6.072 + 24.294 | 条件及 clamp 表达式分别计费；未证实单一错误项 |
| `75718c86e30a250a` | LeakyReLU | +16.77% | 21.871 | 条件表达式开销与前后搬运串行，未发现循环次数错误 |
| `68c498f3aa727601` | ReLU | +14.86% | 15.793 | 每工作单元 301.863 ns；保留官方利用率 0.9，不按误差调参 |
| `80fa202882623117` | SELU | +16.18% | 73.381 | SFU 已参与；与 Tanh 相同完成 service 不意味着表达式实现相同 |
| `dfe5038359cdd1f9` | Tanh | +17.89% | 73.381 | 单目两次搬运及 SFU 串行，工作量到指令等价的精度未单独验证 |
| `0f8ea9e0eaa3b917` | Div | +15.18% | 6.078 | 两输入一输出字节正确；除法和普通算术的等价计数仍是模型假设 |
| `6a489a9054455436` | Mul | +15.57% | 6.078 | 与 Div 给出相同服务，实测也接近；不足以证明两者指令耗时相等 |
| `18e2776a987bb163` | Maximum | +27.38% | 49.808 | TIR 含两次 isnan、cast 和条件选择，不只是一次 max |
| `a8d62e3238865632` | Maximum（另一测试入口） | +27.38% | 49.808 | 与上一项同结构，不去重删除实测记录 |
| `81257f88660aeb40` | Minimum | +27.36% | 49.808 | 同样有 NaN 传播分支；表达式计费较 Mul 高，不是多读了一个 tensor |
| `927af3e3e69e9030` | Minimum（另一测试入口） | +27.40% | 49.808 | 保留独立测试入口及三进程样本 |
| `4b419a296a54d0f6` | Remainder | +25.64% | 42.522 | 复合算术表达式计费高于单乘，不能简单等同于一条余数指令 |
| `71db5f6ec1592a2b` | FloorDivide | +22.40% | 30.366 | 复合表达式与搬运串行；尚未确定实际重叠及简化程度 |
| `3f71c3422ba372c0` | BitwiseAnd / int32 | +15.71% | 9.715 | 8192-byte tile，两个输入及输出字节正确 |
| `6cb938307356a155` | BitwiseOr / int32 | +15.76% | 9.715 | 同上；相近误差支持检查共同组合假设，而非逐 kernel 调常数 |
| `f787e2c8c0738d45` | BitwiseXor / int32 | +15.78% | 9.715 | 同上，未发现 SFU 或 tensor 误路由 |

以 ReLU 为例，模型读写 service 之和贡献约 71.231 µs，计算再贡献约 3.933 µs，
形成 75.164 µs；实际为 65.440 µs。两部分不能分别与硬件实测 phase 对照，
因为 CUPTI 此处只提供完整 kernel 时间。
双目 FP16 的三次搬运贡献约 106.847 µs，而 Div/Mul 实测约 94 µs；
模型使用 0.9 带宽利用率、整机吞吐分摊以及源码串行组合，实际还可能存在缓存和跨 CTA 的重叠。
这只能定位到共同假设需要研究，不能据此声称实测 DDR 带宽是多少，也不修改 0.9。

Maximum/Minimum 的 NaN 判断来自真实 TIR，不应因为它们比 Mul 慢于模型预期而删除该语义。
输入是否含 NaN、后端如何处理 select/isnan、操作计数是否包含可简化的表达式，
都需与实际输入生成方式和模型合同一起核对；本轮不抓 CUDA/SASS，也不将候选原因写成已证实结论。

另有两个不走上述三次独立 copy 形式的测例：

- `1c3074afdd3890b8` LogicalNot：FP16 输入、bool 输出，每 CTA 1024 元素，65,536 CTA、497 waves。
  读取 2048 bytes、写出 1024 bytes，共 3072 bytes，对应单个 direct-access phase 的 DDR 107.276 ns。
  模型 53.316 µs、实测 66.688 µs，误差 −20.05%。字节数与混合 dtype 一致；
  内部读/比较/写的完成依赖、转换/存储效率和大量短 CTA 的完成成本仍未区分。
- `113a103b42a6c40a` Dropout：FP16，64 threads、每线程 16 个输出，65,536 CTA。
  TIR 有 RNG 初始化、逐元素 uniform 随机数、keep 条件及缩放；模型非零 Timing 为 0.009、3.036、143.035 ns，
  497 waves 后为 72.602 µs，实测 63.984 µs，误差 +13.47%。
  direct-access 读写全域为 4096 bytes，而读取位于 keep 的条件表达式内；
  RNG 语义工作量也不等于已经验证了 Philox 的实际指令成本。此处同时涉及条件访问和完成时间假设，
  不能根据正误差把随机数生成成本删除。

本节及之后的静态模型核对可复查[173 项模型完整归档](../manifests/tileops-large-only-extended-model-20260909.tar.gz)，
SHA-256：`b8b3e55a05d08c62cbe4ec735e6da18c3fc12288a99367d3e5d5d0db3384dd72`。
归档包含实际 TIR、参数、完整预测、测试日志和批次源文件摘要；本节数值来自 r6 原始测量快照。
归档操作没有重新执行模型或 kernel。

## 21. 其他池化：重复循环与无法成立的整 tile 分支同时存在

| Case ID | 参数摘要 | 模型 µs | CUPTI µs | 误差 |
| --- | --- | ---: | ---: | ---: |
| `8c4bda64d871255b` | AvgPool1d BF16 `[1,48,255]`，K=4、stride=2、pad=1、ceil=True、include_pad=True | 0.416 | 1.568 | −73.47% |
| `c6a4c418a5a71c68` | AvgPool1d FP16 `[2,32,257]`，K=5、stride=2、pad=2、ceil=False、include_pad=False | 0.631 | 1.632 | −61.32% |
| `c5b2f16cb541dd41` | AvgPool2d FP16 `[1,128,55,57]`，K=(3,5)、stride=(2,2)、pad=(1,2)、ceil=True、include_pad=False | 16.256 | 2.080 | +681.54% |

均有三进程有效比较，完整参数和输入生成方法在 173 项模型归档及 r6 中。

AvgPool2d 每个 kh/kw 的逻辑访问上界是 256 个 FP16，即 512 bytes；
occurrence 11 提交 DDR 268.190 ns，对应 7680 bytes，已乘窗口 3×5=15。
最终树又有 trip_count=3 和 5 的有限循环。该项与 AdaptivePool 一样有确定的重复计数，
并非仅因输入比 GEMM 小就可以把误差都归为固定时间。

两个 AvgPool1d 还保留了两个互斥路径：一个不检查窗口边界，另一个逐点检查。
源码根据 `tile_same_row` 决定是否可走第一条路径；两个测例的 tile 都有 256 个连续输出，
而单行输出分别只有 128、129 个。因此 tile 起点和终点不可能位于同一行，第一条路径在本参数下恒不可达。
但当前模型保留了该路径的 finite loop 和 phase。
`native.py` 的递归组合对未消除的 conditional 使用其子节点的顺序组合，并没有在这里选择实际分支。
这属于可以从 Python/TIR 和整数范围直接证明、但尚未完成的分支简化。

第一条路径的读取 Timing 还分别包含了 K=4、5 的全部访问量（DDR 71.517、89.397 ns），
其外层 finite loop 再重复 K 次；另一条路径则含缓存后的 L1.5 服务。
不能把互斥路径当作依次发生，并据此推断后一条路径的缓存状态；当前记录足以要求进一步核对这一点，
但没有独立保存中间 cache projector 对象，具体缓存命中的推导步骤还需后续检查。

这些偏高方向的结构问题与最终 −73%/−61% 并存：实测只有约 1.6 µs，
24/33 个 CTA 的分派、服务完成和低并行度假设可能产生相反误差。
因此总预测接近或偏低，都不能反证分支和循环结构正确；也不能直接以总时间拟合固定补偿。

## 22. 其他卷积及 FP8 量化：已消费对应 workload，剩余差异尚不能单因归结

| Case ID | 实际参数摘要 | CTA / K-loop 次数 | 模型 µs | CUPTI µs | 误差 |
| --- | --- | --- | ---: | ---: | ---: |
| `84d3e78937f54885` | Conv2d1x1，BF16 `[1,64,28,28]`，Cout=64，1×1 | 7 / 1 | 2.489 | 3.200 | −22.22% |
| `896f59d9ec9f214a` | GroupConv2d，FP16 `[1,128,28,28]`，Cout=256，3×3，groups=32 | 416 / 1 | 5.225 | 5.840 | −10.52% |
| `aa17eb93759a5c20` | Conv3d，FP16 `[1,16,8,32,32]`，Cout=32，3³，dilation=2、pad=2 | 128 / 7 | 8.427 | 12.528 | −32.73% |
| `4237538b88ec18b3` | GroupConv3d，FP16 `[1,64,8,28,28]`，Cout=128，3³、groups=32、pad=1 | 3136 / 1 | 37.110 | 43.152 | −14.00% |
| `6f88101e0c5529af` | Conv3d，BF16 `[1,16,8,32,32]`，Cout=32，3³、dilation=1、pad=1 | 128 / 7 | 8.699 | 17.504 | −50.30% |

这里所有 stride 均为 1；未列出的完整参数继续由 case 记录负责，不依赖这张摘要重建输入。
上述五项均通过三进程比较。实际 TIR 都含 T.gemm，且已映射到 tensor 和 SMEM 两类服务，
没有把整个卷积当成 pointwise，也没有因其类名启用专用卷积成本补丁。
1×1 的 tile 为 64×128×128，tensor 331.534 ns、SMEM 264.600 ns；
其余 tile 为 64³，tensor 82.884 ns、SMEM 88.200 ns。
K-loop 的 1 或 7 次以及 block grid 均与捕获的 TIR 一致。

未发现可像前述有限循环那样直接证明的数量级重复；需继续研究隐式展开地址计算、
带 padding 的访问、短 K 流水边界以及仅 7/128 CTA 的资源分摊和完成时间。
这些因素不能由一个总时长分离。尤其两个 Conv3d 同时改变了 dtype 和 dilation，
不能把差额全部解释为 BF16 比 FP16 慢。GroupConv2d 的 10.52% 和 GroupConv3d 的 14.00%
仅保留为研究项，不为满足阈值调整吞吐或统一常数。

`f117e0d8fda81f81` FP8Quant 输入 FP16 `[1,8192,1,64]`，输出 e4m3fn 和每行 FP32 scale，
block_m=32、256 CTA。模型 0.511 µs，CUPTI 2.080 µs，误差 −75.43%，三进程有效。
每 CTA 的输入 4096 bytes、FP8 输出 2048 bytes、scale 128 bytes，
分别提交 DDR 143.035、71.517、4.470 ns，与 dtype/数量一致。
absmax reduction 计 CUDA 5.977 ns，量化算术/cast 30.366 ns，另有两项各 0.095 ns，
形成每工作单元 255.555 ns、2 waves；没有漏掉整个 reduction 或误把 FP8 当两字节输出。
这些理想 service 并不保证能在约半微秒内完成两个实际 CTA waves。
短 kernel 完成成本、归约依赖和 FP8 conversion 的等价计数仍是候选差异来源，不能凭总差额决定是哪一项。

本节核对不消费 CUDA 或二进制产物，也不引入本地定标。全部原始模型见第 20 节的完整归档。

## 23. 补充归一化：按实际输入和输出区分流量

| Case ID | 实际 kernel 输入摘要 | 模型 µs | CUPTI µs | 误差 |
| --- | --- | ---: | ---: | ---: |
| `45a849a901f9c15e` | AdaLayerNorm，x/scale/shift 均为 FP32 `[1024,8192]` | 44.011 | 35.152 | +25.20% |
| `4c26dadc23b82741` | FusedAddLayerNorm，x/residual 为 FP32 `[1024,8192]`，weight/bias 各 `[8192]` | 50.316 | 41.152 | +22.27% |
| `2e58b36fa405f86e` | GroupNormNoAffine，实际传入 FP16 `[8,8192]` | 1.564 | 2.496 | −37.36% |
| `589d2b5741a315b1` | LayerNorm，FP16 `[4,8192]`，weight/bias 各 `[8192]` | 1.843 | 2.816 | −34.55% |

四项均有三进程有效比较。GroupNormNoAffine 上层参数是 n=2、c=16、spatial=(4,4,128)、groups=4；
经 Op 准备后 kernel 接到的是 8×8192，不能按原 tensor 轴推断 kernel grid。
前两项为 1024 CTA、8 waves，后两项分别只有 8、4 CTA。

AdaLayerNorm 的 scale/shift 是每行不同的数据，不是上一节 LayerNorm 那样全 grid 共享的一维参数。
四次 32,768-byte global 搬运各为 DDR 1144.279 ns，分别对应三次输入和一次输出；
另有四次 shared/fragment copy 各 176.400 ns，以及归约和算术，得到每工作单元 5501.337 ns。
本项没有把二维 scale/shift 误认为免费广播，但串行 shared 搬运与计算能否被实际实现重叠还未证明。

FusedAddLayerNorm 包含残差相加以及两个结果的存储，不能拿它与只有一个输出的普通 LayerNorm 做等流量对照。
四次 global 搬运同为 1144.279 ns，weight/bias 的 affine phase 为 L2 860.977 ns，无 DDR；
四次独立 shared copy 和加法、归约等形成每工作单元 6289.452 ns。
它已经消费缓存和归约服务。+22.27% 尚无明确的循环计数根因，留待分析同一工作单元内的完成时间和重叠。

两个很少 CTA 的 FP16 测例每行读取/写回各 16,384 bytes、DDR 572.140 ns，
shared/fragment copy 各 88.200 ns、两次 reduction 各 24.284 ns。
LayerNorm 的 affine phase 还含缓存服务（L1.5 376.703 ns，DDR 286.070 ns），
因此差异不应表述为“完全没有处理权重流量”。
少量 CTA 时的资源服务分摊、完成时间及归约依赖更值得核对；
这些是未拆分的模型误差候选，不是本轮实测到的 phase 开销。

本节没有调整模型；完整 TIR、Timing、测试参数和输入生成方式见第 20 节归档及 r6 测量快照。

## 24. 后续逐元素与归约测例：表达式成本不能仅看数学函数名

下表来自 r6 之后已完成的三个有效 session；仍未重复采集或调整模型。

| Case ID | 测例 | 模型 µs | CUPTI µs | 误差 |
| --- | --- | ---: | ---: | ---: |
| `319e431119e4d251` | LogSumExp，FP16 `[4,32768]`、dim=-1 | 4.107 | 5.344 | −23.15% |
| `7059f0fd705b7be7` | Alibi，S=8192、heads=8、FP16 | 653.576 | 277.390 | +135.62% |
| `d788c4fce2340b15` | Clamp，FP16、67,108,864 元素、范围[-0.5,0.5] | 86.352 | 65.760 | +31.31% |
| `2b3a43e3bf85b7d6` | Isfinite，FP16 输入、bool 输出、67,108,864 元素 | 53.316 | 70.160 | −24.01% |
| `f7265b117a5aadf5` | Isinf，同上 | 53.316 | 70.895 | −24.80% |
| `a7167ae81e3cb1e1` | Isnan，同上 | 53.316 | 70.272 | −24.13% |
| `3a08d4d01e47edfc` | MaskedFill，FP16、67,108,864 元素 | 93.345 | 79.247 | +17.79% |
| `d19573797f7fd86a` | NanToNum，FP16、67,108,864 元素 | 108.433 | 69.663 | +55.65% |
| `b662edbce78bff46` | Sinusoidal，S=8192、d_model=256、FP16 | 1.924 | 10.272 | −81.27% |

逐项检查结果：

- LogSumExp：实际 TIR 包含 max/sum 归约和 exp/log 等计算，SFU 587.048 ns 已参与。
  只有 4 行，不是 32768 个 CTA；其短 kernel 完成时间、归约依赖与工作量细节仍需检查。
  另一个已完成的 Softmax `36c9443755ddff65` 三次为 8.352、8.352、8.368 µs，
  模型 8.351 µs，说明不能统一提高全部 reduction 的 cost 来修正此例。
- Alibi：实际输出 536,870,912 个 FP16，262,144 CTA、每 CTA 2048 个输出。
  phase 为 CUDA 329.092 ns、SFU 73.381 ns、DDR 143.035 ns，CUDA 最大项经 1986 waves 得到完整时间。
  写出 4096 bytes/tile 的数量正确；当前瓶颈是模型算术服务，不是没有计入 1 GiB 输出。
  h=`flat//67108864` 在一个 CTA 内恒定，slope=`exp2(-(h+1))` 也不依赖 tile 内坐标，
  可证明存在计算复用机会。当前模型按元素计算表达式成本，需研究不随内层轴变化的表达式如何计数。
  仅凭 TIR 不能声称真实机器码已采用何种共享/常量化方式，因此不将全部误差归为 exp2 重复。
- Clamp：除两次 143.035 ns 搬运，非零计算 Timing 依次为 6.072、12.144、18.215、24.294 ns。
  TIR 有 val、v32、v32_1、v32_2 及最终 cast；相邻 Timing 的增长提示应核对前缀表达式是否被重复计算。
  系统已经有 `owned_compute_nodes` 和变量定义表，不能把问题描述成完全缺少变量表。
  还需区分真实不同表达式节点、IR 内联产生的重复树以及相同计算的跨 operation 复用；本轮不改所有权规则。
- Isfinite/Isinf/Isnan：每 CTA 1024 元素，FP16 读 2048 bytes、bool 写 1024 bytes，
  单 phase DDR 107.276 ns 经 497 waves 得到 53.316 µs，混合 dtype 字节数正确。
  与 LogicalNot 类似，实际读/判断/写完成时间和存储效率不能只用最大资源 service 唯一决定，
  但目前无法单独归因于读写串行或 bool store。
- MaskedFill：每 tile 的 bool mask、FP16 输入、FP16 输出分别提交 DDR 143.035、286.070、286.070 ns，
  另有计算 31.586 ns，125 waves 后为 93.345 µs。
  mask 不是免费输入，已正确计入；按条件可选的输入读取、源码顺序串行和实际 overlap 是待查项。
- NanToNum：NaN 替换为 0，正负无穷替换为 ±10000。计算 Timing 为 6.072、71.666、71.666 ns，
  两次搬运仍各 143.035 ns。result 定义和最终写回都出现相同较大的计算服务，
  应与 Clamp 一起核对表达式复用/所有权，而不是把整个过程简化成无成本 copy。
  原始测试含哪些特殊值由固定输入生成方法记录；不能仅凭 class 名称推断分支实际分布。
- Sinusoidal：每元素包含 pow(10000, dim_pair/128)、除法以及按奇偶选择 sin/cos，
  单 phase CUDA 240.446 ns、SFU 146.762 ns、DDR 143.035 ns，8 waves。
  sin/cos 已进入 SFU，pow 却不在 `_SFU_TOKENS` 中，与第 9 节 Pow 的分类不一致相同。
  同时最大 service 不能表达 pow→除法→sin/cos 的完整依赖完成时间；
  dim_pair 的复用也与 pos 的变化不同。只补一次 SFU 不保证解释 −81.27% 的差异。

[本组 CUPTI 证据](../manifests/tileops-large-only-late-main-evidence-20260909.tar.gz)
SHA-256：`eaf3be1c8450bea695ac7f0c19d413ffdfe48e5b1477d33adbbdfbc1d21ab87b`。
包含上述九例及 Softmax 的三进程捕获/测试/设备 JSON；实际 TIR 和参数在第 20 节完整模型归档。

## 25. 续跑中的数学函数：相同模型工作量不意味着相同实测时间

下表应用了两次设备占用的排除清单。Log 使用原 session 1 和续跑 2/3；
其余四例均使用续跑 1/2/3。每项都通过三进程、数值正确性、单 kernel Activity 和稳定性检查。
不包含第二次中断前不能确认独占的 Sign session 1。

| Case ID | 测例 | 模型 µs | CUPTI µs | 误差 |
| --- | --- | ---: | ---: | ---: |
| `df933771156f2e04` | Log | 89.503 | 103.343 | −13.39% |
| `4c4db59853177349` | Neg | 72.745 | 65.616 | +10.86% |
| `ccdd0338c367768c` | Reciprocal | 75.769 | 70.432 | +7.58% |
| `ff6dc0e1ea15c9a5` | Round | 75.769 | 65.855 | +15.05% |
| `84b54babc154c439` | Rsqrt | 89.503 | 65.967 | +35.68% |

共同参数为 67,108,864 个 FP16 输入/输出元素；TIR 为 32768 CTA、256 threads、
每 tile 2048 元素，两个 `T.copy` 包围计算。每次读/写 4096 bytes，
各自 DDR service 为 143.035 ns，249 waves 后单独搬运部分为 71.231 µs。
这五项没有有限循环乘数，访存数量和 dtype 相同，不属于此前的循环重复计数问题。

- Log 和 Rsqrt：TIR 都是 cast→数学函数→cast，当前提交同样的 CUDA 12.150 ns 和 SFU 73.381 ns。
  计算 phase 取 SFU 最大项，再与前后搬运串行组合，因此两项得到完全相同的 89.503 µs。
  相同的 SFU 数量和整机吞吐不能区分两种操作的实际完成时间及其与访存的重叠。
  本记录未检查生成代码，也不声称实测到了某条 SFU 指令的延迟；这是现有成本抽象的待查点。
  Log 低估、Rsqrt 高估，不能用同一个带宽系数同时对齐。
- Neg：TIR 是 FP16 乘 -1，计算服务 6.078 ns，给模型增加约 1.514 µs。
  模型搬运部分本身已高于 CUPTI 总时间；本例主要应与其他简单逐元素算子一起检查
  波次数/服务分摊和读写计算的组合假设，不是遗漏了负号计算。
  +10.86% 刚过调查线，记录即可，不强行修改统一利用率。
- Round：`nearbyint(float32(x))` 后转回 FP16，计算服务 18.222 ns；
  当前模型与 Reciprocal 完全相同，后者 TIR 却是 `1.0 / float32(x)`。
  Round 与 Reciprocal 实测相差约 4.577 µs；“一次普通算术+两次转换”的统一计数
  无法解释这一差异。是否需要更细的官方操作成本或不同组合假设，留待集中设计。
- Reciprocal：误差在 10% 内，保留作为对照，不用它证明所有除法/转换组合都准确。

这些是实际 TIR、提交成本和整体 kernel Activity 的对照，不是实测 phase latency。
全部原始续跑证据位于 `artifacts/tileops-large-only-20260909/extended-cupti-resumed-interrupted.tar.gz`，
SHA-256 `62d67dd9538610c3605f95942ecdc1072129800aca8242ca339cdc1111fe92c6`。
完整预测/TIR 仍在第 20 节模型包；两次原始测量中的排除项保持可追溯。

## 26. 补齐主批其余超过 10% 的逐元素记录

以下是原主批已经完成的结果，不是新一轮重测。除 Where 外，规模及 tile 与第 25 节相同。

| Case ID | 测例 | 模型 µs | CUPTI µs | 误差 |
| --- | --- | ---: | ---: | ---: |
| `e2aa9b7f8463cb72` | Where，67,108,864 个 FP16 元素及 bool 条件 | 129.104 | 108.032 | +19.51% |
| `04726152863f9887` | Abs | 72.745 | 65.552 | +10.97% |
| `a866371c0e6dbc24` | Ceil | 75.769 | 65.968 | +14.86% |
| `4e2b0196f17b0104` | Erf | 75.769 | 106.591 | −28.92% |
| `08ea2488dd655d5b` | Exp | 89.503 | 66.880 | +33.83% |
| `035d031d610061f0` | Expm1 | 89.503 | 66.960 | +33.67% |
| `b1c90dc34760df7c` | Floor | 75.769 | 65.887 | +15.00% |
| `836b78bb3e964c48` | Log1p | 89.503 | 105.264 | −14.97% |

- Where 的 TIR 每 CTA 4096 元素：读条件 4096 bytes、读 x/y 各 8192 bytes、写出 8192 bytes，
  DDR 总 service 1001.244 ns，另有 CUDA 31.586 ns，125 waves。未漏条件数据，混合 dtype 字节数正确。
  TIR 显式读取两路数据后选择，模型保留了这两次读；实际是否能减少读取没有证据。
  待查仍是这一工作单元的读写/选择组合、波次分摊，不将条件分支直接解释成只读一路。
- Abs 只有 `fabs(float16)`，模型 CUDA 6.078 ns，与 Neg 同量级。
  同第 25 节 Neg，基础搬运预测已经略高于实测；不为 +10.97% 单独改变带宽假设。
- Ceil/Floor 各是转换到 FP32、取整、转回 FP16，CUDA 18.222 ns。
  模型相同，实测也接近 Round；这三项可以作为后续统一检查算术/搬运组合的同组证据。
- Erf 的 TIR 明确包含 `T.erf`，却只有 CUDA 18.222 ns、无 SFU service。
  与 GELU/erf 已发现的操作分类不一致相同：语义识别到函数，不等于工作量映射已正确计费。
  这是需要集中处理的表达式类别问题，不应提高所有 CUDA 算术成本来弥补。
- Exp 的 CUDA/SFU 是 12.150/73.381 ns；Expm1 和 Log1p 是 18.222/73.381 ns。
  三者都因 SFU 最大项而得到同样的 89.503 µs。
  但 Exp/Expm1 实测约 67 µs，Log1p 约 105 µs；与第 25 节 Rsqrt/Log 对照一致，
  数学操作的统一 SFU 服务及串行搬运组合不能解释所有函数。
  这不是漏读 1 或漏减 1：相应 TIR 算术和 CUDA 增量已存在，只是未改变最大 service。

各项整体 kernel 的实测差异已确立；具体指令展开和 phase overlap 未测，不把候选原因写成已证明根因。
原始证据在完整主批 CUPTI 包和完整 173 项模型包中，参数及输入生成方法均随 case 保存。

## 27. TopkSelector：得到 latency 不代表工作量和状态语义正确

`4fa795f3ed9ca01f`，batch=4、seq_len=8192、seq_len_kv=1024、kv_group=1、topk=32，
FP32 分数、int32 索引；8K 条件指查询行数，不是候选 KV 轴也有 8K。
输入来自固定 workload 的随机分数，starts 全 0、ends 全 1024。
模型 **3.736 µs**，三个 session 的中位 CUPTI **4878.124 µs**，误差 **−99.9234%**。
不能把这个数量级差异归为带宽利用率或几微秒的完成边界。

已核对的结构和事实：

1. TIR 是每 CTA 一个分数行、1024 threads，共 4×8192 个 CTA。
   初次 `input_idx=s*1024+tx` 遍历整行 1024 个 FP32 分数，使用 shared histogram 和 atomic，
   随后有多轮前缀扫描、阈值选择、候选压缩；不是一次无依赖 load/store。
2. 模型 87 个 Timing 中 45 个为零，所有非零记录未经循环加权的 DDR service 合计仅 2.375 ns，
   按当前 H200 服务分摊对应 68 bytes；完整每工作单元仅 15.005 ns。
   需要检查逐线程 scalar 访问如何提升到 CTA 访问域，与 GEMV 的 thread-domain 问题同类。
   这不意味着把全部 87 个 phase 都乘 1024：共享单点状态、predicated 操作和 collective 的参与域不同。
3. `execution_region_plan` 中 `round` 对应 periodic_loop、trip_count=4；
   交给 native 的同一 region 却是 sequence、trip_count=null。
   当前采用 aggregate-serial 路径，并称未用 periodic 优化。
   这一边界确实丢失了 region 层的四轮重复，需要核对是否还有其他所有者；
   不能仅据此把整个 kernel 时间乘 4，更不能用它单独解释千倍误差。
4. TIR 的 `s_num_input`、`l_num_input` 是由 histogram/atomic 更新的内部候选数量。
   绑定记录却把 buffer:0006/0010 声明为统一值 1024。
   `source_regions.py` 的规则是名字含 `num_input` 就取 Python 的 `seq_len_kv`。
   Python 可以证明初始输入长度，不能证明经过数据相关筛选后每轮候选数仍为该长度；
   这属于命名替代状态语义的问题，必须与依赖、循环及工作量规则一起设计修复。
5. shared atomic、同步和数据相关 break 的服务/依赖也需要审计。
   本记录只确认它们存在、45 个 Timing 为零；尚未完成逐 phase 的 effect→cost 对应，
   不声称已经证明全部 atomic 或 barrier 被遗漏，也不把冲突罚时当作已测事实。

另有独立的验证口径限制：官方 `test_topk_selector.py::_set_compare` 将所有行的输出展平成集合比较，
没有逐行核对 TopK。当前三次 `test_passed` 的含义仅为该官方断言通过；
它不足以证明每一行索引正确。原始结果保留，报告不把“官方测试通过”扩大成更强的正确性保证。
本轮不改测试、模型或 kernel；后续修复方案应同时处理这个测例验证范围。

证据来源为主批完整模型/TIR、固定 TileOps 源码快照、完整 CUPTI 包；
其模型返回状态仍按原值记录为 complete，分析记录明确指出这个状态不足以证明预测可信。

## 28. 9 月 10 日完成的主批余项

同一 H200、相同频率、相同模型和软件版本；以下六例各有三个有效 session，
跨 session 中位数差异均不超过 2%。Sign 使用新三次测量，旧的被排除记录继续保留。

| Case ID | 测例 | 模型 µs | CUPTI µs | 误差 |
| --- | --- | ---: | ---: | ---: |
| `c96d9721e82dd87f` | Sign，67,108,864 FP16 元素 | 79.096 | 70.160 | +12.74% |
| `5fcd4f0e5a10e63d` | Sin，同上 | 89.503 | 94.160 | −4.95% |
| `3ceefafbb39b5027` | Sqrt，同上 | 89.503 | 69.216 | +29.31% |
| `84dc5763ac91c9b5` | Trunc，同上 | 75.769 | 65.935 | +14.91% |
| `3f5293a292c33857` | VectorNorm，FP32 `[4,8192]` | 1.193 | 1.584 | −24.66% |
| `ec03d15eae8c6d3a` | VectorNorm，FP16 `[4,8192]` | 1.242 | 1.696 | −26.79% |

- Sign：TIR 是两层 if_then_else，比较正负后输出 1/-1/0，模型 CUDA 31.586 ns；
  两次 global copy 仍各 DDR 143.035 ns，249 waves。源码顺序组合把判断服务完整加到读写上。
  没有发现本例缺输入/输出或重复有限循环；与第 25–26 节同组检查重叠及服务分摊。
- Sin 和 Sqrt：各为两次 cast 加数学函数，都提交 CUDA 12.150 ns、SFU 73.381 ns，
  预测相同，实测却分别约 94 和 69 µs。
  Sin 在 10% 内，Sqrt 与 Rsqrt 一起明显高估，进一步说明不能把所有 SFU 服务统一乘同一个修正系数。
  保留函数成本区分和计算/访存组合两类待查项；未用机器码推断实际展开。
- Trunc：转换、trunc、转换的 CUDA 服务 18.222 ns，与 Ceil/Floor/Round 同型。
  实测也相近；作为同类表达式组合证据记录，不单独调整参数。
- 两个 VectorNorm 实际都是绝对值后取 max 的无穷范数，不是平方和开根号。
  FP32 每 CTA 一行，共 4 CTA；FP16 每 CTA 两行，共 2 CTA。
  两者每 CTA 都读 32768 bytes，结果写回都是 4 bytes；DDR 服务合计 1144.419 ns，
  因此不能只按元素 dtype 判断 FP16 输入服务应减半。
  模型已包含 abs、max reduction 和 FP16 所需转换；没有遗漏归约语义。
  实测分别只比预测多约 0.391/0.454 µs，少量 CTA 的完成边界、归约依赖和资源服务分摊仍是待查点。
  它们满足 8K 归约长度，却不是长耗时 kernel，不用这两个百分比去统一修改大规模访存模型。

原始包为 `artifacts/tileops-large-only-20260909/extended-cupti-resumed2-complete.tar.gz`，
SHA-256 `94510e7b3e82c17181a7798743f341e936910d8d07a056c422c1e59477c0bb14`。
本节只分析结果；没有对这些 case 进行重测择优或模型修复。

## 29. 首批补充测例：小工作单元与间接索引

以下三例的三次有效 session 已完成，跨 session 中位数变化均小于 3%。

| Case ID | 测例 | 模型 µs | CUPTI µs | 误差 |
| --- | --- | ---: | ---: | ---: |
| `646bc51c9d6a5a5e` | FloorDivide，FP16 `[64,256]` | 0.459 | 1.440 | −68.09% |
| `bdb5641a113e75b2` | DivTrunc，同上 | 0.459 | 1.440 | −68.09% |
| `4e5127e4d87eeaf1` | MoE unpermute，8192 tokens、topk=2、hidden=64、BF16 | 0.551 | 6.624 | −91.69% |

前两例来自官方固定测试体，16384 元素满足本轮数量要求，并不是 67,108,864 元素的长向量。
TIR 为 8 CTA、256 threads、每 tile 2048 元素：两路输入和一路输出各 4096 bytes，
各 DDR 143.035 ns，转换/除法/取整的 CUDA 服务 30.366 ns，源码顺序组合为 459.470 ns。
访存数量和取整语义存在，没有本例特有的有限循环；相对实测约少 0.981 µs。
应与其他少量 CTA 的完成边界问题一起检查，不能拿该百分比统一放大长向量除法成本。
官方数值断言允许 FP16 取整边界有 1 单位绝对误差，本报告沿用该容差，没有宣称逐 bit 一致。

Unpermute 的情况不同：

- 8192 CTA，每 CTA 8 threads；CUPTI 记录的实际 blockX 同样是 8，gridX 同样是 8192，
  不是扫描器捕获到了另一个 grid。TIR 的两轮 k 循环和最终 native periodic_loop 的 trip_count=2 均存在。
- 每轮先读 int32 索引和 FP32 权重各 4 bytes，再按 safe_slot 读取 64 个 BF16，最后输出 64 个 BF16。
  输入 fixture 使用恒等 indices=`arange(16384)`，每个 token 的两个源行不同；这不是反复读取同一源行的测试。
- 索引、权重的 Timing 各提交 DDR 0.140 ns，输出提交 DDR 4.470 ns，
  但按 safe_slot 的 128-byte 输入 copy 只提交 L1.5 1.471 ns，没有 DDR/L2 服务。
  应核对间接地址被映射成怎样的缓存访问假设；不能把无法分析的索引直接等同于已证明驻留。
  本轮没有测量 cache hit，不能据此宣称实际所有读取都来自 DDR，也不能把误差全部归给缓存。
- 当前完整每工作单元仅 8.740 ns，按 63 waves 得到 0.551 µs。
  8 个活动线程的小 CTA、依赖索引后才能发起的 load、以及工作单元完成成本也是独立待查项。
  保留这些候选，不进行 CTA 时间拟合，不把模型的 service time 当成实测 load latency。

模型证据见 27 项补充模型包；CUPTI 原始记录位于服务器 `supplement-cupti/`，
整批仍在执行，完整原始包在批次结束后统一归档，不以三例的小包替代全部记录。

## 30. ClampTensor：三个输入不能当作标量，也不能重复计前缀表达式

`c2e46a118e0b2c17`，67,108,864 个 FP16 元素，输入 x/lo/hi 和输出均为该形状。
三次有效 CUPTI 中位数 **122.3035 µs**，模型 **201.3254 µs**，误差 **+64.61%**。
跨 session 中位数变化约 0.12%，不是测量波动导致的差异。

TIR 为 16384 CTA、512 threads，每 tile 4096 元素。三次输入 copy 和一次输出 copy 各 8192 bytes，
每项 DDR 286.070 ns。125 waves 后，单独的串行搬运贡献约 **143.035 µs**，
计算贡献约 **58.290 µs**。
lo/hi 虽在输入生成时分别填充 -0.5/+0.5，但接口是完整 tensor，不能按标量输入免费处理。
当前四路逻辑访问数量正确；其实际来自哪级缓存没有测量，不等同于实测 DDR 流量。

算术定义顺序为三次 FP32 cast、max、min、三次 isnan 条件选择、最终 FP16 cast。
提交的非零计算 Timing 依次为：

```text
12.144, 12.144, 12.144, 12.144, 24.287,
55.860, 87.433, 119.006, 131.163 ns
```

后续每次定义或写回的成本增长，与第 24 节 Clamp/NanToNum 一样提示前缀表达式所有权可能未分清。
系统已有变量定义表和 owned_compute_nodes，因此后续要核对“同一计算的不同 IR 节点”与
“真正新计算”的区别，不能通过删除变量表或对整个 kernel 乘折扣修复。
当前证据能证明这些 Timing 确实被串行提交，尚未逐节点证明每一项重复的具体来源。

此外，搬运贡献本身比 CUPTI 总时间高约 20.7 µs，说明即便减少重复计算，也不能把剩余差异
全部归为表达式所有权。官方带宽/利用率与串行组合假设仍须独立评估，本轮保持其取值不变。
两类问题分开记录，不按真实耗时反推一个抵消误差的计算系数。

## 31. Tensor Lerp 与 ClampTensor 的等访存量对照

`0e72375c797e6810`，67,108,864 个 FP16 元素；a/b/weight 均为完整 tensor，
weight 是随机值，不是第 1 批 Lerp 的常量零。
三个有效 session 得到 CUPTI **122.031 µs**，模型 **147.594 µs**，误差 **+20.95%**，
跨 session 中位数变化约 0.16%。

它与第 30 节 ClampTensor 的 TIR 都是 16384 CTA、512 threads、每 tile 4096 元素，
三次输入/一次输出各 8192 bytes、每次 DDR 286.070 ns，模型搬运贡献都是约 143.035 µs。
区别是 Lerp 的计算是一个表达式 `a + weight * (b - a)`，CUDA service 36.470 ns，
125 waves 后约 4.559 µs；没有 ClampTensor 那样逐层递增的多条计算 Timing。

两例 CUPTI 都约 122 µs，而模型相差约 53.73 µs；差值全部来自提交的计算服务，
不是给 ClampTensor 多算了一路输入。
这加强了应审计表达式所有权与资源组合的理由，但不证明两例真正计算成本必然相同：
ClampTensor 有 FP32 转换、NaN 条件选择，Lerp 是 FP16 算术，实际实现仍可能不同。
Lerp 本身的 +20.95% 也说明基础访存服务/完成组合仍有偏差，不能只修表达式计数后宣称全对齐。

另一个完整三次测量的对照是 `1c2117f95a323eab` / RopeNeoxPositionIdsKernel：
8192 tokens、FP16，模型 11.920 µs、CUPTI 12.224 µs，误差 −2.49%。
保留这个通过样例，不因其他函数偏差而统一提高所有访存或数学操作成本。

## 32. 布尔存储与标量 tensor 的访存对照

以下各项三个 session 均有效，输入规模均为 67,108,864 元素：

| Case ID | 测例 | 模型 µs | CUPTI µs | 误差 |
| --- | --- | ---: | ---: | ---: |
| `6b47888e56e924b1` | EqBoolStorage | 58.495 | 48.495 | +20.62% |
| `a6669ec6b3f4e6d5` | GeBoolStorage | 58.495 | 47.919 | +22.07% |
| `80fc5e97140d42bc` | GtBoolStorage | 58.495 | 47.376 | +23.47% |
| `bc0edbad071c308b` | LeBoolStorage | 58.495 | 47.951 | +21.99% |
| `21edec3ca3767977` | LtBoolStorage | 58.495 | 48.016 | +21.83% |
| `82c9828700994120` | LogicalOrBoolStorage | 56.067 | 48.144 | +16.46% |
| `9742aaa589077539` | MaskedFillTensorValue | 93.348 | 79.280 | +17.75% |

前六例的 Python 输入是 bool，TIR 明确使用 uint8 存储，不是 FP16；每 CTA 两读一写各 4096 bytes，
16384 CTA、125 waves，串行 DDR 服务贡献 53.638 µs。没有把一个 bool 当作两个或四个字节。
比较通过位运算表达，例如 Eq 为 `(a xor b) xor 1`；前五项 CUDA 服务 38.859 ns，
LogicalOr 为 19.429 ns，分别在完整预测中增加约 4.857/2.429 µs。
这一组没有有限循环或已发现的倍数级访问计数问题。
当前带宽/利用率假设得到的串行搬运部分已高于实测整体，继续叠加计算使差异增大；
应与前面的简单逐元素组统一检查服务组合，不在本轮按函数各自调整系数。

MaskedFillTensorValue 的 value 是形状 `(1,)` 的 FP16 buffer，TIR 在并行元素循环外读取 `value[0]`。
这不同于 ClampTensor 的完整上下界 tensor，也不同于 PReLU 中按索引重复访问的参数。
它的预测与第 24 节标量版本相差约 0.003 µs、实测同样接近，未出现把单元素 value
计成完整 67M 元素输入的问题。主要差异仍来自 mask、输入和输出的服务/组合，
不能笼统断言所有广播读取都被重复计数。

NeBoolStorage 和另一项 LogicalAnd 广播虽已有三次运行时记录，但部分 session 波动超限，
不在本表给出有效误差，也没有挑选其中一条或重测直到通过。

## 33. 大池化：窗口遍历次数同时进入读取成本与外层循环

以下四例均有三个有效 session：输入 FP16，1D 为 `[8,64,16384]`，2D 为 `[8,64,128,128]`，
均为 kernel_size=3、stride=2、padding=1；WithIndices 同时写出 int64 索引。

| Case ID | 测例 | 模型 µs | CUPTI µs | 误差 |
| --- | --- | ---: | ---: | ---: |
| `99311ed4f15961c0` | MaxPool1d | 22.729 | 17.808 | +27.63% |
| `7a6381ee1dce6a81` | MaxPool1dWithIndices | 44.134 | 26.976 | +63.61% |
| `47e85e27ae9d7e31` | MaxPool2d | 94.220 | 17.392 | +441.74% |
| `4a022b7161c1a7b5` | MaxPool2dWithIndices | 132.721 | 32.896 | +303.46% |

共同 TIR 结构是在 256 个输出点的并行域中循环访问窗口，每个窗口位置的输入至多
256×2=512 bytes，边缘 mask 只会使它更少。当前输入读取 Timing 和保留的 region 分别为：

| 结构 | 单条读取 Timing 中的 DDR service | 按当前带宽对应的 bytes | native 仍保留的次数 |
| --- | ---: | ---: | ---: |
| 1D 三点窗口 | 53.638 ns | 1536 = 512×3 | 3 |
| 2D 九点窗口 | 160.914 ns | 4608 = 512×9 | 3×3 |

读取 Timing 已覆盖整个窗口，外层有限循环又把它重复；这是与前面 AvgPool/AdaptivePool 一致的
次数所有权问题。2D 模型因此出现接近 5.4 倍实测的结果，不能通过带宽 .9/1.0 之类调整消除。
WithIndices 还包含索引写出、first_valid、NaN 和更新最大值的分支/状态，
不应把其额外成本当成纯 max 的同一 phase，也不能只为 indices 版本增加一个固定比例。

1D 整体误差只有 +27.63% 仍不代表读取次数正确；不同误差可能相互抵消。
修复计数后是否还低估完成/依赖成本，必须在统一修改后重新验证，不能承诺删除重复因子就会全部对齐。

另有 `fc852ce949046d1f` / AdaptiveMaxPool2dWithIndices，输入同为 `[8,64,128,128]`，
输出 `[8,64,16,16]`，8×8 窗口。相同问题表现为输入服务 1144.279 ns 对应 32768=512×64 bytes，
native 仍保留 8×8 次循环，模型为 301.068 µs。
其三个原始中位数约 12.336–12.400 µs，但进程内 spread 为 7.74%–8.29%，没有有效正式误差；
这些原始数值只用于披露观测范围，不能当成通过稳定性检查的测量。
重复计数结论来自 TIR 和提交 Timing，不依赖这些不稳定时间。

全部补充 CUPTI 原始包已完成归档：
`artifacts/tileops-large-only-20260909/supplement-cupti-complete.tar.gz`，
SHA-256 `929fa0b7927dbffbcf074ca212b715cfc0a35ea9dfb2a03cab61cb52f3263798`。
配合 27 项补充模型包，可以逐项重算上述工作量和时间；本轮没有修改计数实现。

## 34. 非零权重 Lerp：排除零权重导致的读取消除后仍有约 19% 差异

`9673807c8f308e36`，FP16，67108864 元素，标量 weight=0.3，两个输入和一个输出。
实际 TIR 为 32768 CTA、256 threads、2048 元素/CTA；并行循环 256×8，
表达式为 `a + half(0.3) * (b-a)`。这次两个输入都被使用，不存在 weight=0 的死输入。

模型 111.387584 µs；三个有效 CUPTI session 中位数 93.631、93.600、93.7275 µs，
汇总 93.631 µs，误差 +18.9644%。单 Activity、测试、锁频和稳定性检查通过。

模型逐 CTA 提交三个 4096 B 的搬运，各自 DDR 服务 143.034921 ns，
算术 CUDA 服务 18.234933 ns，另一个索引阶段为零；这些阶段按 source serial 组合，
共 249 波。输入/输出字节数和 256×8 的计算域在该证据中一致，
没有发现相同工作量被有限循环再乘一次的数量级错误。

候选差异仍在普通合并访存的有效服务、计算与搬运的串行组合、跨 CTA 的完成模型。
不能因为整机带宽表相同就断言其在这个 workload 上达到相同带宽；也不能直接把约 19%
当成修正系数。本轮保持 TileSight 官方表及 0.9 利用率不变，不用实测回填 cost。

这项与旧 weight=0 Lerp 是不同测例，应同时保留，不能以后者的输入消除解释前者。
完整证据见最终模型包的本 case JSON/TIR，及 `final-leaf-cupti-complete.tar.gz`。
