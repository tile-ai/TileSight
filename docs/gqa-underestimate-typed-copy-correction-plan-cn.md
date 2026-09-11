# GQA 低估：事实定位与第一组通用修改方案

日期：2026-09-10。状态：待独立设计审阅。本文不授权增加定标或修改kernel。

## 1. 已经能够确定什么

### 1.1 工作规模没有发现矩阵乘数量级错误

固定8192场景每CTA处理128行Q，两个consumer各64行；每个consumer经历64次QK和64次PV。
两种乘法分别为 `(64,128,64)` 与 `(64,64,128)`，每次均为1,048,576 FLOPs。
整个有限CTA共256次乘法、268,435,456 FLOPs；grid1024个CTA，共274,877,906,944 FLOPs。
冻结输出与源TIR一致。不能再把矩阵乘次数乘一次consumer数或线程数。

### 1.2 显式同步已保留，未发现可据以修改的缺边

源TIR明确包含TMA发起、ready/free barrier、WGMMA提交与wait(1)/wait(0)、两个consumer的named barrier。
现有图保留actor内发起顺序和完成端点：wait(1)等待较早QK组、wait(0)再等待PV组；不能把两者等同。
有限图的barrier按generation/slot/parity连接，数据版本证明单独验证读写顺序和槽位重用。
现阶段不凭总kernel耗时向图中添加等待边，异步硬件开销仍属于模型适用性问题。

### 1.3 发现明确漏项：typed copy中的数值转换

源 `T.copy(acc_s, pcast)` 从FP32 fragment复制到FP16 fragment，既有数值转换，又有存储位置变化。
当前读取了不同dtype和字节数，但 `TileLangSemanticInterpreter._transfer()` 无条件设 `flops=0`，
官方operation binder遇到transfer无条件返回None；fragment访问又合法地没有显存/SMEM服务。
因此这类copy最终被计为零Timing。fragment FP32→shared FP16的输出copy则只计SMEM，转换仍漏掉。

这不是新GQA特有结构，也不能在GQA后端补一项成本。应修通用typed-copy解释和官方计算绑定。

### 1.4 其余差异不可冒充已经定位的代码错误

- 官方microbench配置为1730MHz，本次CUPTI设备为1500MHz。不能仅修改freq字段声称已重标定固定吞吐表。
- 正式grid使用2CTA/SM及官方resource_bound，再次允许CTA间资源重叠。8192 resident-group时间为
  `max(61.2205, 2*42.4364)=84.8728us`；最终339.491us落在tensor服务界上。
  这是明确披露的非构造性下界，不是已经发现了“多除一次SM数”的bug。
- 仅把驻留输入改成1，三个场景为489.764/1941.101/828.314us，仍低于CUPTI。
- TIR中存在两组128线程请求240寄存器、另外128线程请求24寄存器的政策。
  它提示寄存器约束值得讨论，但源码政策尚未证明实际同时驻留分配；本轮不将条件性算式自动升级为精确occupancy。
- 当前没有独立phase实测，不能从总时间反推出缺失phase的常数或认定某个同步耗时。

## 2. 修改方案：同一copy事实同时提供计算与访存工作

保留同一个semantic operation、phase及全部access事实，不拆造新的kernel类别或影子phase。
仍用transfer Work表示搬运语义，但增加可审计的转换属性；compute binder只在转换确有证据时生成官方标量Work。

### 2.1 统一解释位置

在 `lowering/work.py` 的typed transfer解释处处理，不在memory binder重新判断dtype。

1. 从已解析access找出一个源read与一个目的write，以及各自dtype和逻辑元素数。
2. dtype的纯拼写别名先规范化；相同dtype保持既有纯搬运语义，无转换成本。
3. 源/目的dtype不同且一一对应的元素量可证明，保留源dtype、目的dtype、转换元素数、来源access IDs。
4. 转换计数来自typed logical domain和已有Work乘数，禁止再乘线程数或外部展开的周期数。
5. 不把字节差除以某个经验常数当成转换数。量或对应关系不明时明确compute incomplete，access事实继续保留。
6. 本次不新解释broadcast、reinterpret、压缩/量化等不同语义；没有已证明的数值cast合同就不冒充普通转换。

属性集中在 `lowering/transfer_contracts.py` 定义并由解释器、执行次数处理、验证器、官方binder共同读取。
使用带版本的 `tl.work.copy_conversion` 属性，统一helper编码/读取以下字段：
`schema_version, source_dtype, destination_dtype, base_elements, execution_multiplier, source_access_ids`。
source_access_ids包含源和目的两端事实，由access_kind区分；不维护另一份buffer对应表。
`logical_elements` 是 `base_elements * execution_multiplier` 的只读派生量，不再维护第二份可变计数。
`_transfer` 记录intrinsic域的base_elements、乘数1；`_with_execution_count` 唯一拥有额外执行次数的乘入，
更新该记录的execution_multiplier并同步原有access bytes。官方binder消费最终logical_elements；
transfer转换禁止再携带非1的official_repetitions。外部已展开的轴仍由现有domain ownership排除。
验证器把最终logical_elements与两端最终access字节数/各自元素宽度对照。
只接受实际源/目的copy访问所证明的一一元素关系，不把仅靠peer shape补出的未知访问映射当作转换证明。
数值类型别名只允许纯拼写等价（如float/float32、half/float16），不复用issue-equivalent整型宽度映射。
语义FLOPs与指令等价工作量分开：cast不是数学浮点运算，不能把它标成新增加的tensor FLOPs。

### 2.2 官方TileSight消费

官方 `ElementwiseOpSpec` / `ScalarWorkSpec` 可以表达cast标量工作；当前没有专用dtype-pair转换吞吐定标。
因此明确使用官方通用CUDA计算吞吐作为issue-equivalent代理：

- 输入operand dtype=源类型；result dtype=目的类型。
- count=解释器输出的转换元素数。
- semantic_flops_per_op=0；issue_equivalent_flops_per_op=1。
- issue dtype固定为规范化后的目的dtype，与现有表达式cast histogram的dtype选择一致；不得按kernel或CUPTI选择。
- 证据必须注明generic CUDA proxy、官方capacity字段和没有专用cast定标；不能把官方返回fallback=none解释成已有专用支持。
- 使用此代理的phase confidence明确为low；不能只在reason写proxy却仍由fallback=none推导high。

本轮与现有pointwise cast只统一issue dtype和次数策略。既有pointwise cast的semantic_flops=1历史口径另记问题，
不在本轮悄悄改变全部历史表达式报告；typed-copy转换新增记录明确semantic_flops=0。

同dtype copy仍没有compute Work；原fragment memory访问仍为local_no_service。
不同dtype fragment→fragment只有CUDA资源；fragment→shared同时具有CUDA转换和既有SMEM服务。
各资源仍各有一个owner；组合沿用当前官方OpGroup规则，公开实际Timing，不修改其组合公式拟合实测。

### 2.3 解释与适用性

Phase证据记录原copy、两端dtype、元素数、官方cast标量请求、capacity、单位、服务时间和代理假设。
保持完整kernel结果的achievable/nonconstructive标识；不能把补齐转换称为已经解决约一半的低估。
频率与驻留问题作为独立未决项，不捆绑“改善误差”的隐式默认值。

## 3. 验证顺序

1. 解释合同：同dtype、不等dtype、不同rank但同元素数、有限循环、外部展开迭代、不明确映射；零轮转换保持零work，不制造带空resource的虚假complete Timing。
2. 官方绑定：FP32→FP16有非零CUDA service且semantic FLOPs为0；同dtype纯fragmentcopy无新cost。
3. 多资源：fragment→shared转换与SMEM唯一归属，输入Timing和证据一致；不重复计bytes。
4. 三个冻结GQA从同一原始bundle重算，再从公开Python入口跑至少8192正式gate；graph/phase数量不变。
5. GEMM/Attention/elementwise/reduction旧case回归。没有typed conversion的旧输入需结果不变；有该漏项的场景允许有明确可复算的cost增加，不刷新旧证据。
6. 对照已有同一kernel CUPTI；解析器修改不改变kernel，无需为了相同采样反复重测。若发现代码或实验条件不同，才重新采集。
7. 独立实现审阅，记录剩余误差。既有报告仅新增实验结论，不在本轮完成报告模块重构。

本方案先修已证明的通用漏项。它不是保证将三组GQA拉到10%以内的方案；大部分差异是否来自模型下界与实际实现的距离，仍需如实区分。
