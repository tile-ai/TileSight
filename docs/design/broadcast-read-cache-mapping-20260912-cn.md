# 只读广播访问的缓存映射修复计划

状态：v0.2，已实施并完成独立代码审阅及定向验证。见 [审阅记录](broadcast-read-cache-mapping-review-20260912-cn.md)与[验证结果](../validation/broadcast-read-cache-mapping-20260912-cn.md)。

## 1. 问题与边界

见 [LU 排查记录](../validation/lu-activation-diagnosis-20260912-cn.md)。冻结 PReLU FP32 case `71852e7cff101197`，输入 `(1,64,1048576)`、权重 `(64,)`、256 threads、每线程 4 元素。预测 213.276 µs，101 CUPTI 132.178 µs。

IR 中 `weight[(bx*1024+i*4+j)//1048576%64]` 在本例每个 CTA 内地址恒定，等于 `weight[bx//1024]`。当前 generic cache 投影只保留依赖轴 `Projection((0,))`，把相邻 CTA 当作不同数据；还把每 CTA 1024 次逻辑读取的 4096 字节视作独立缓存区域。官方 cache 确实被调用，但输入丢失了复用关系。

目标：通过语义事实中的地址和作用域，证明并表示“一次 phase 执行内重复读取同一个只读标量”的复用。不得按函数、参数或 buffer 名称判断。逻辑 Work、phase/dependency、occupancy、官方带宽和 DAG/grid 算法均不改。bool/direct ReLU 的吞吐差异不在本轮范围。

## 2. 核心设计

### 2.1 复用已有变量求值，不增加一套表达式解释器

新增缓存内部的集中 helper，消费 SemanticValueIndex / WorkloadValueResolver、BufferAccessFact、对应 operation/region、明确的 block 轴和逻辑 Work。

使用已有 `at_axis_values()` 按 axis fact ID 绑定一个 grid 坐标，其他局部轴保持范围。对地址根表达式求值，只有各维返回 exact integer，才证明该 CTA 中所有参与点访问同一地址。定义引用沿现有 definition ID 求值，不从变量名或 Python 文本推断。表达式包含 tensor 内容、未知状态、未绑定外部输入或不支持语义时不声称证明成功。

首轮只支持有限、非 periodic 的单次 phase 标量只读访问：region_shape 的元素数为 1，局部执行域仅 parallel/vectorized/thread-binding，排除 serial/unrolled/periodic 和 finite-region 外层重复。源 buffer 在整个 semantic 程序中无 write/read_write/atomic/unknown 访问，地址在声明 shape 内。沿用模型中独立 buffer 身份的假设，不声称不同 buffer ID 已证明实际参数不别名；报告注明这一前提。发现显式 alias/不明副作用则不启用。非零轴起点使用已有轴范围，不默认从零开始。

地址依赖首轮仅接受整数 literal、按 identity 绑定的轴、definition 引用、add/sub/mul、正整数除数的 floordiv/floormod、无损 integer cast。逐个检查完整 definition/表达式依赖链：全域区间必须有限、整型且不越该节点 dtype 的范围；cast 的输入范围必须能由输出 dtype 无损表示。仅地址根 exact 不算安全证明；tensor load、未知语义、未绑定输入、可能溢出的中间节点都退出。复用求值器计算区间，这个 helper 只验证使用条件，不另行实现运算。

证明采用有限 grid 坐标穷举，但**不枚举 thread、元素或运行 tensor 数据**；每个坐标通过区间求值证明所有局部点地址相同。上限集中定义为 262144 个 grid 坐标；超限/不能证明则不启用新转换，保留原通用近似和明确原因。这不是 cache 抽样，不能只证明几个采样点就把结论扩展全 grid。PReLU 的 65536 CTA 在范围内。确定不适用的连续大块 copy 应尽早跳过，避免给 GEMM 等增加重复扫描。

产物为不可变的只读访问证明，包含 access/operation/region ID、地址表达式 ID、block 轴顺序、grid shape、每坐标地址 key、逻辑字节数、独立字节数和证明方法。构建后复用，不能在成本计算时再证明一遍。

### 2.2 三个量分开

| 量 | 含义 | 本例每 CTA |
|---|---|---:|
| logical_access_bytes | 原 Work 中所有逻辑读操作的字节总和，不改 | 4096 B |
| unique_region_bytes | 证明访问的不同数据大小 | 4 B |
| hierarchy traffic | TileSight 根据区域和复用计算的层级流量 | 由官方模型给出 |

采用显式的“理想 CTA 内只读广播复用”建模假设：该 phase 的同址只读读取向 cache 模型表达为一个标量区域请求；不声称实测只发出一次 load，也不分析 SASS。现有普通访存本就采用理想合并服务，此处将同址复用作为同层级的明确假设。它不改变计算工作量或逻辑读取计数。

官方 `TensorTileRegion` 要求 payload <= allocation。因此不能传 payload=4096、allocation=4；也不能用 frequency_weight=1024 或 repetitions=1024 冒充同时读取：官方 repetitions 是顺序的真实 cache 事件。

通过证明时：tile_shape=(1,)，element_bytes=4，payload=allocation=4；transaction 沿现有 payload_only/ideal_aligned 策略处理，repetitions 和 phase/grid 倍率不变。Work 中 4096 B 原样保留，证明记录解释两者差异。对于独立读取、写入、atomic、跨通道非均匀访问，不能套用此规则。

### 2.3 地址 key 与官方接口

官方 `IndexMap` 扩展点要求 `key(coordinate)` 和 `canonical()`；现有 `AffineIndexMap` 不支持 floor division。因此用薄的确定性有限坐标映射实现该接口，保存上一步已经证明的地址 key，不新增 cost 或 cache 模型，不修改 TileSight。

映射 canonical 包含版本、grid shape 与有序地址表，digest 不依赖对象 repr/内存地址。坐标 rank、范围必须验证；同一 shape/表产生相同 canonical。PReLU bx=0/1/1023 对应同一地址，bx=1024 切换；buffer identity 仍隔离不同 buffer。首轮不扩展官方 parser，只使用现有 IndexMap 对象接口，并测试真实 model_cache 能消费它。

相同 buffer 的不同访问视图不得仅按 payload 或依赖轴合并。新证明视图与旧近似视图隔离。官方 CacheProblem 要求同一 region.value 的完整 index_map.canonical() 与 allocation 相同；因此只有完整地址表 canonical 和 allocation 均相等才共享 value。不同表即使部分坐标地址重合也完全隔离，首轮不做跨视图复用。

### 2.4 集中证据与接线

`model/lowering/` 增加独立 helper，generic projection 调用它；regular contraction/copy 映射不改。沿现有 cache binding → memory timing evidence 增加可选、不可变的读取区域证明，集中在 contracts/cache 与 contracts/results 中定义（不在多个组件复制字典结构）。至少保留原逻辑字节数、独立字节数、表达式及 fact 来源、映射 digest、采用的理想复用假设。

缓存层只改变区域及复用输入；memory cost 仍唯一消费官方层级流量形成 Timing，不额外减去某个固定时间。一个 semantic access 仍只有一个 owner。原无广播映射的 Work/payload 一致性检查保留；新增缩减只允许带证明的数据，不无条件放宽所有检查。

不适用或证明失败只影响该优化，不阻塞原可用路径；报告保留其使用旧地址近似的事实。不能把旧近似标成精确映射。复杂 alias、任意跨通道 tile 分块、动态地址分布作为后续问题，不用本次修复构建完整地址分析器。

## 3. 阶段与通过条件

### A：独立设计审阅

检查真实 TileSight IndexMap/region 接口、已有求值器能力、范围证明是否可靠、逻辑 Work 与缓存量的区分、所有消费者和退出边界。修改文档直到 DESIGN PASS。此阶段不改产品代码。

### B：集中实现与定向测试

验证：

- 同址广播、block 分组整除、模运算、常量权重、变量重命名、同名不同词法轴；检查 key，不只检查最终时间。
- CTA 跨越两个通道、未知数据地址、写/atomic 同 buffer、地址越界、超预算、periodic、非零轴起点等不能误证。
- 普通连续 scalar pointwise、不相交 buffer、已有 tile copy 保持原行为。
- canonical/digest 确定性、证据 JSON 表达、逻辑字节数未被更改；Timing 字节与官方 hierarchy 对应，无重复 owner。
- 原 cache/source-work/官方 memory cost 定向合同测试。

Gate：PReLU weight logical=4096 B、unique=4 B，key(0)=key(1)=key(1023) != key(1024)，x/y 仍为4096 B 独立区域，计算量/phase/dependency/grid 不变。不是靠最终误差阈值做绿。

### C：101 真实重放

使用现有 101 环境和固定 TileOps/TileSight revision；另建诊断目录，保留原全仓记录，不重跑 CUPTI、不全仓扫描。

1. 三个 PReLU dtype 保存修复前后：TIR digest、phase/work/dependency/grid、weight cache key 与区域、层级流量、Timing、完整预测和原 CUPTI（不稳定测量单独标记）。特别记录官方 minimum allocation/reuse unit 在 FP32 案例由 4096 B 变为 4 B，不能忽略它对整个 cache problem 的影响；用真实 model_cache 验证而不是手算替代。
2. 四个正式示例 WS GEMM、GQA、Sum、GELU，以及已修复 BMM、ReLU direct/explicit 的前后回归。相同环境下不受影响项状态/整数结构完全相同，时间使用 rel_tol=1e-10、abs_tol=1e-12 秒。变化必须有证据解释，不自动更新 expected。
3. 记录 65536/262144 grid 坐标证明的耗时，以及 copy/非均匀访问的早退出；上限用于限制分析工作，不是抽样。若开销不可接受，先报告并调整设计，不扩大预算或偷偷删证明。
4. 如存在既有失败，列出原基线同样失败的证据；不重复执行无关全仓 gate。

### D：实现复审与记录

独立 session 审计是否出现 family/name 特判、逻辑次数丢失、复用误证、隐式 fallback 或旧路径退化。通过后保存实现/验证结果，记录剩余差距；不以“修复必须进入 10%”为验收标准，不自动 commit/push。

## 4. 不做的事情

不修 bool/ReLU direct 执行吞吐，不加新定标/修正系数，不读 CUDA/SASS 或改变 occupancy，不模拟 kernel 数值输出，不声称任意访存都已精确建模。不重写全仓扫描，不动现有无关未提交工具修改。
