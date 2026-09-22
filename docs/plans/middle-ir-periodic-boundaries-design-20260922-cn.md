# S1b/S4a：同步通道与有限前置循环的折叠边界

日期：2026-09-22。状态：独立设计及代码审阅通过；九项正式端到端通过。主 session 实施。
接续已通过审阅的 generic prelude、S2a 和单视图矩形 frontier；不改变同步事件或成本。

## 1. 已取证的两个不同问题

### 1.1 数组不等于同步通道

`attention-decode-nosplit-f16-k8192` 的中间层同步证明完整、数据证明完整。
保存件 `s1-prelude-11-r1` 中，`buffer:0016` 有：

| async 来源 → wait 来源 | 实际槽 | 代次记录 | 时间轴 |
|---|---|---:|---|
| operation:0001 → control:0005 | 0,1 | 64 | producer axis:0008 / consumer axis:0019，均0..63 |
| operation:0002 → control:0007 | 2,3 | 64 | 同上 |
| operation:0000 → control:0004 | 8 | 1 | generic 前置，无重复轴；consumer仅第0轮 |

旧 `_align_coordinates` 把三种用途的槽组合成长度5的环，因此 q-value 不再是常量，
报 `no_barrier_links_all_repeated_actor_axes`。这不是实际缺 barrier，也不能删除检查。

### 1.2 前置循环不是流水时间轴

DeltaNet/GatedDeltaNet/GLA 四项在访问证明修复后：初始化/变换有 generic 的独立有限轴，
之后 producer/consumer 有可对齐的另两个轴。旧 fold 要求每个有限实例的轴都属于
已对齐流水轴，因此报 `finite_instance_has_unaligned_time_axis`。
有限实例、Work 所属次数、同步和数据版本已经保留；不能删这些前置实例。

## 2. S1b-1：显式同步通道候选

保留已有整数组对齐快路径及其通过时的行为，避免无关结果变化。
若它不能证明对齐，再按 barrier identity 与下列结构身份划分通道候选：

- async completion 来源的 `(source_fact_id, actor_id, iteration axis IDs)` 集合；
- waiting 来源的同类身份集合；
- 计算周期时同时纳入 arrival 来源，区分复用许可通道与数据就绪通道。

这些是编译器给出的 operation/control/axis 身份，不按显示名或 kernel 类别分组。
槽号只是这个已分组通道中的真实槽；不靠连续区间或固定偏移猜其用途。

候选仍须证明：每个 required actor/axis 的全部实际迭代都有对应 generation，
`ordinal(slot)+slot_count*generation - iteration` 恒定；不只取前两个样本。
缺任何轮次或常数偏移不成立时仍拒绝该候选。多个有效候选按结构身份确定性选择。
bootstrap 通道因没有覆盖全部 repeated actor/axis，不能作为对齐依据，但事件仍在有限图中。

仅在新通道路径成功时，折叠候选周期取各实际重复通道槽数的 LCM，而非整个 packed allocation
长度。它只是候选：保留原来对全部内部窗口节点/边多重集的平移不变性证明；不能因候选
周期看似正确就省略校验。单次前置通道不参与 LCM。现有整数组对齐成功时保留原周期口径。
坐标的 barrier identity 和 generation evidence IDs 完整保存；不新建同步边、分配资源或时间。

## 3. S4a-1：有效有限图不因不能周期折叠而丢弃

新增一个明确 typed capability reason，只覆盖“已验证有限图包含额外、未对齐时间轴”。
原 fold 在检测到该情况时返回此能力缺口，正式 binder 复用已存在的有限 DAG 路径。

必要条件仍为：同步 proof complete、finite expansion complete、实例覆盖完整、数据 proof
complete、所有摘要匹配。输入缺失、访问冲突、同步未满足、循环不完整、平移模式缺边等
不是这个 reason，不允许捕获普通 ValueError 后一概回退。

正式有限路径保留所有前置/主体/后置实例和原坐标，用官方有限调度接口得到一条合法执行，
再由既有 grid/residency 接口组合。每个实例恰好一个 Work owner；不能重乘循环次数。
输出明确说明 `finite_instance_has_unaligned_time_axis`、有限候选范围，periodic II 为 None，
不冒充最优 II 或已完成周期搜索。这是已有有限路径的适用域扩充，不新增成本模型。
后续可单独优化前后区域与周期核的混合汇总；不阻断本轮 latency 端到端覆盖。

## 4. 验收

S1b-1：单数组两数据通道+前置槽的可手算反例；不同起点和不连续真实槽；同数组但不同
来源不能拼接半覆盖；删一轮 generation 仍拒绝；改变一条内部边仍拒绝；原 offsets、
窗口和四 examples 已成功结果不改变。五项 decoder/prefill 正式路径记录实际结果。

S4a-1：原有效循环添加独立有限前置轴，回退后该前置 Work 只计一次且坐标未丢；
typed reason 进入既有有限 binder，文本相同的普通异常仍拒绝；错误数据 proof 仍拒绝。
四个真实循环前置 case 通过正式入口验证，记录 latency、scope、II缺失说明和耗时。

两部分分别审阅代码，不以中间证明通过代替54项最终端到端验收。
