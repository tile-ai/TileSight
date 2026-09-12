# 全局访问与局部矩阵视图的缓存映射修复

状态：v0.2，独立审阅 DESIGN PASS 后已实施。见 [审阅记录](bmm-cache-access-mapping-review-20260912-cn.md)和[实现与验证结果](../validation/bmm-cache-access-mapping-20260912-cn.md)。

## 1. 问题与目标

全仓 case `212f9f2780424461`：BmmKernel，FP16，batch=1，8192³，tile=64³，2 stages，128 threads。固定 adapter `df0127a`、TileOps `7435f741`、TileSight `48e41584`。预测 10606.708584 µs，101 CUPTI 3747.9655 µs，183 历史 CUPTI 3507.655 µs。

只读重放确认：A/B 全局访问形状 `(1,64,64)` 与局部 contraction 操作数 `(64,64)` 被直接比较，抛出 `_RegularContractionContradiction`。缓存投影退出，没有尝试 generic projection；访存成本退回 `fallback_streaming`，全 grid 32 GiB 逻辑加载均计入 DDR。

目标是修复访问视图的解释，不是调到实测数字。仍使用官方 TileSight 缓存模型、H200 数据、DAG 和 grid 分析，不改 bandwidth、occupancy、phase 调度或 kernel。不得按 BMM/GEMM/Attention 名称分类。

## 2. 设计

### 2.1 保留全局坐标，解释局部视图

增加一个缓存内部使用的不可变访问映射记录与纯函数，统一记录：

- global access、copy operation、copy destination、contraction operand 的 fact ID；
- 全局访问形状与索引表达式 ID；copy 目标及 contraction 操作数形状；
- 源维度到局部维度的有序对应；未进入局部矩阵的外层维度及其索引表达式；
- 证明结果：可采用、无法证明、事实矛盾，以及具体原因。

沿 typed copy 的 source/destination 与 contraction operand buffer 关系确定来源。要求唯一 copy、目标访问与实际 operand 访问兼容，不能只凭 buffer 名称或元素数相等。映射使用 copy 的保序局部区域语义，不能跨越显式 transpose/reshape/reinterpret；contraction 的 transpose 标记在局部 operand 验证中处理。

分别将 global source、copy destination、contraction operand 三份访问视图映射到 contraction 的预期物理二维形状（由 M/N/K 及 transpose_a/b 决定），再比较局部维对应。不能只做 source→destination 原始 shape 的单向嵌入：已有 WS GEMM 的 source=(128,64)，destination/operand=(1,128,64)，后者首维是 staged shared-buffer 选择。

对每份视图做有序维度嵌入，只有访问 extent=1、且不对应任何矩阵维度的维度才可从局部形状中移除。目标中 extent=1 的合法矩阵维度不能被自动删掉。映射不唯一时返回无法证明，不任意选择；extent>1 的维度不得删除。global 外层维保留地址身份；destination/operand 外层维保留其 stage 选择表达式。现有二维路径也经过同一验证或得到完全等价的验证结果。

copy destination 与 operand 的局部二维起点必须相同（比较表达式内容而非 expr ID）；常量不一致属于矛盾，符号关系无法证明则不能使用 regular 投影。额外 shared stage 维：相同表达式可直接对应；不同常量 stage 属于矛盾；不同符号 stage 只有已有 resolved pipeline buffer 同时包含这两个 access ID 且对应 producer/consumer phase 时才可采用，并在映射记录中注明依赖该 pipeline 关系、未重新证明运行时 stage 值相等。这是缓存层消费已有调度关系的受限合同，不是再次构建流水或验证 kernel 正确性。缺少关系则走无法证明出口。不能仅因同一个 shared buffer 就放行任意不相交的 stage。

例：`A[bz, by*64:..., ki*64:...] → A_shared[0:64,0:64]` 的源维度 1、2 对应局部维度 0、1；源维度 0 的 `bz` 仍保留为地址事实。不是无条件 squeeze。

### 2.2 缓存投影选择与 batch 边界

规则明确区分：

1. 视图证明成立，且当前 regular cache grid 能表达全部变化的全局坐标：用既有 regular projection。batch=1 经 TIR Simplify 归约为常量 0，局部 tile 证明后应进入此路径；既有 panel traversal、inner_iterations、payload 和 cost owner 不变。
2. 视图结构合法，但 regular 的二维坐标模型不能表达额外变化的外层轴：交给既有 generic projection，从原始全局索引保留依赖轴。不能把额外轴挤进 M/N，也不能丢弃它。
3. 映射不唯一或证据不够：不可声称验证成功；只允许使用不依赖该局部矩阵推断的 generic projection。generic 也不支持时沿用显式 streaming fallback 并保留原因。
4. 事实确实矛盾，例如 copy 局部尺寸与 contraction 读取范围冲突：维持当前拒绝规则，不通过改异常类型绕过。

本轮不新增 TileSight 三维 panel traversal。batch>1 的验证要求缓存键保留 batch 坐标、不能跨 batch 虚构复用；generic 对三维 traversal 的近似必须保留报告中的假设，不称其精确还原 swizzle。若实际 generic 不满足地址隔离，就保留 unsupported/fallback 并记录，不以取得 latency 为由删除该坐标。

不得更改 Semantic Work 数量。缓存只确定流量分层和复用，阶段 cost 继续消费这些事实；一个访问仍只有一个 owner。新映射记录尽量留在缓存模块内部，不扩展整个 semantic 或 report schema。

## 3. 实施顺序与阶段验证

### A：设计审阅

独立 session 阅读真实代码和本计划，重点审核：维度映射证明是否足够、是否会误删 batch 或合法 size-1 矩阵维、真实矛盾是否被绕过、是否影响已有路径。修改计划直到通过。通过前不改实现。

### B：实现和定向测试

集中增加访问视图解释 helper 并接入 cache projection，不增加 kernel-family 条件。

测试覆盖：二维 identity；三维固定选择；两个以上外层 singleton；局部合法 size-1 维及歧义；transpose 与非方形；copy destination/operand 范围不一致；payload 不一致；额外 extent>1 不能删除；缺少/多个 copy；batch 变量影响缓存键；共享/broadcast 外层轴按实际依赖保留。

验收：本例不再因 `(1,64,64)` 失败；原有真实尺寸矛盾测试仍拒绝；语义 workload、phase、依赖、K 次数、grid 不发生改动。测试证明按来源关系解析，不根据变量或 kernel 名称。

### C：真实源码重放与回归

使用 101 现有环境，在独立诊断目录以同一 TileSight revision 运行；仅更新本轮修改文件，保留原始全仓产物。无需重新跑 CUPTI，也不全仓重扫。

- 固定 BMM 8192³ case：保存修复前后 cache status/诊断、hit rate、每访问 payload 与层级流量、phase Timing、II、CTA 数、waves、完整预测及历史两机 CUPTI。memory 不再 fallback，且进入官方 DAG 全流程；不以误差必须 <10% 为通过条件。
- batch>1 的小型 BMM 结构样例：证明不同 batch 的缓存键不同；复用 axis 仍正确。不做 GPU 测量。
- 冻结本 repo 四个自包含示例（WS GEMM、GQA、Sum、GELU）的修复前后输出；同环境比较状态、phase/work、依赖/循环/grid 和完整时间。未受本次映射影响的示例应保持一致，浮点比较 `rel_tol=1e-10, abs_tol=1e-12`（秒）。任何变化逐项解释，不更新 expected 掩盖变化。
- 加跑已有 cache projection/source work/官方 memory-cost 的相关合同测试。旧测试有已删除 fixture 或未安装依赖时，明确记录，不用跳过冒充通过；以可运行的定向合同及四个真实例子补充证据。

### D：交付

记录修改文件、测试命令与结果、前后预测差异和仍未解决的问题。对真实 BMM 的收益与剩余误差分别说明。不自动提交、push，不改全仓扫描数字。

## 4. 范围之外

不实现新的成本模型或计时，不调整频率，不读取 CUDA/SASS/寄存器编译产物，不新增精确的任意 reshape/alias 分析，不修复全仓其他 outlier，不要求此次修复解释全部误差。
