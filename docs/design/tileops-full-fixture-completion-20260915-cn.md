# TileOps 全仓显式测例补齐

本补充落实用户要求：43 例只是工具验证，不是全仓结束。以固定 TileOps `ec7637d9` 全部 manifest 关联及真实 Kernel 声明为范围逐项补齐。模型和上游源码不改，Op.forward 不执行。

## 待补关联

已有清单 228 条关联：42 条有 case，163 条尚未登记，23 条路径待核对。163 条按来源分组：elementwise 43、linear_attention 19、attention 17、pool 15、reduction 14、convolution 10、norm 10、gemm 7、mamba 6、moe 6、rope 6、engram 3、mhc 2、其余 indexer/topk/dropout/fp8 quant/fft 各 1。

独立源码审计已定位全部 23 条路径，涉及 21 个类，并无符号缺失。详见[逐项台账](../validation/tileops-manifest-source-resolution-20260915.md)。静态清单需保留 manifest 原声明以及正确的定义路径，接受路径列表，扫描 `ops/` 中确实继承 Kernel 的包装类；包装类与其实际 leaf 分开记录。

## 统一补表方式

1. 从同版本 manifest 指向的 `tests/ops`、`benchmarks/ops` 和原函数签名复用合法配置。记录证据路径及明确的 builder/JIT 参数，不能复制 Op 分派条件。
2. 原 factory 和原静态 op_func 优先。构造期闭包只调用原来的纯闭包生成方法，参数/字段显式登记；不复制算法，不执行会编译的 Kernel 初始化函数。
3. 每个独立 leaf 都给出完整 ABI，包括上游调用时分配的输出和 scratch 缓冲。原 JIT `out_idx` 自动生成的输出不再作为调用输入；需要调用者显式传入的输出/scratch 必须登记。多 leaf 分开，不合并 Op latency。相同 leaf/配置/输入场景可用一个 case 关联多个 Op，避免重复 GPU 采集。
4. 参数优先包含适用的 8192 以上维度或至少 8192 总元素；明确是哪一维。decode、pool 等不能强制所有轴均为 8192。读取上游约束，避免显然不合法的配置和 OOM。
5. 未补项始终是待补项，不等于不支持。只有明确无独立 leaf、外部依赖不可用等有源码证据的条目才能排除。模型/编译真实失败保留为实际结果，不在扫描时修复。

## 少量共用 fixture 能力

当前浮点连续 tensor 配方不足以表示页表、分组、varlen 和显式输出缓冲。只扩充 tools 的输入描述，不修改产品模型和 runtime：

- 增加 bool、整数和 FP8 dtype；CPU 确定性生成后复制到设备。整数索引不能用任意正态随机数，采用明确的常量、有限列表或等差序列，可显式取模形成合法页表/索引。
- 增加 `values`（与 shape 元素数一致的完整值列表）及 `arange`（start/step，可选 modulo）配方。值必须有限，dtype 可表示；所有 output/scratch 同样作为明确输入记录。
- 对模型确实需要读取的 tensor 值，通过既有 `input_values` 提供，并与相应 recipe 明确核对。不能将所有 runtime 数据默认灌给模型；无需具体值即可分析的 case 保持原语义。
- 对真正存在的显式 scalar ABI，中央 case 记录 `runtime_scalars`，按原 PrimFunc 的非自动输出参数顺序构造实际实参；可从 tensor shape 推得的动态形状仍依照 TileLang 原适配器处理，不能重复传参。先审计 TileLang 原适配器的 scalar 参数合同，再实现共用组装与合同测试。既有五例调用实参必须原样不变。
- 少量原 factory 需要 NamedTuple/dataclass spec（如 AvgPoolWindow、GroupedGemmSpec）。采用显式、受限的源码类型构造描述，保留原 path/symbol 和字段，只构造原记录类型；不执行任意 Kernel/Op 构造函数，不做 eval。
- 需要实例闭包的 source shim 单列原方法、原 class 与初始化字段，逐类核实只读取这些字段。不得调用父类抽象 op_func，也不得用新公式替代缺失原方法。支持范围之外先明确记录，不悄悄回退。

### 已审阅的原类型、返回值和参数合同

- 原 Enum 使用 `{"enum": {"path": "...", "symbol": "原 Enum 类", "member": "成员名"}}`。解析必须得到冻结源码中的原 Enum 类和成员，保留对象身份；不以字符串或数字替代，不执行表达式。
- 原 factory 返回多个 JIT 时，`builder.result_path` 只允许非负整数构成的 tuple/list 索引路径，每层检查类型和范围，最终仍须取得原 `get_tir` 入口。不根据名称猜返回位置，不执行 Op.forward。
- 广播 factory 需要的 `plan_name` 由原 `BroadcastPlan` 记录构造并调用原 `register_broadcast_plan` 得到。只接受冻结源码中的原类型，返回 key 原样传入原 factory；拒绝显式参数预占 `plan_name`，也拒绝 `op_parameter` 使用同一名称。不复制广播索引计算，不新增任意注册机制。原操作函数与广播计划分别保存来源。
- 已核对 TileLang 0.1.12 `jit/adapter/tvm_ffi.py` 的参数组装：只有实际出现在 `PrimFunc.params` 中的 scalar 才从 `runtime_scalars` 插入相应位置；buffer shape 中不在 params 的自由变量由原适配器推导，不增加实参。NCU 和 CUPTI 共同使用这一组装规则，保留原 `out_idx`。

### 原地修改输入的生命周期

对于源码明确会修改输入的 case，登记 `requires_reset_before_each_launch=true`、`mutated_inputs` 和相应源码证据。这里的“输入”不包括 JIT 自动生成的输出。

1. 从固定配方生成一组原始 buffer，重置模式下这组 buffer 不传给 kernel，始终保持不变。
2. NCU 每轮预热从原始组复制全部显式 buffer；预热后再独立复制一组给正式采集。所有复制和同步均在 `cudaProfilerStart` 之前完成，不计入目标 kernel 的测量。
3. `probe`、实际 driver 和 receipt 都记录并核对 `input_reset_policy`；此类 case 只允许 application replay，每个 pass 重新运行 driver。拒绝 kernel replay，不猜测它能恢复哪些状态。
4. CUPTI 已为每次预热和每次采集准备独立输入副本，继续沿用，不重复增加复制层或执行次数。实际 scalar 保持显式值，不作为 tensor 克隆。
5. 独立 clone 不能保留跨 buffer 的别名关系；当前重置模式与 `alias_of` 同时出现时明确拒绝。不得靠破坏别名让测例运行成功。

### 覆盖统计的边界

manifest 的某个 Op/kernel 关联有 case，只说明至少一个有来源证据的选定 leaf 已登记；不等于该包装类的所有内部 leaf、全部配置分支或整个 Op 已测试。包装类必须沿实际调用链建立关联，不能因为它和某个 factory 位于相同文件就关联。

例如 GatedDeltaNet Production 的固定非分区场景应按真实调用链分别登记 cumsum、所需 blocksolve 配置、chunk-offset 准备和 fused 主体；只覆盖其中一个不能宣称整个 Production 已完成。未选中的分区路径另列场景缺口，相同 leaf 的多 Op 关联可以去重采集，但保留每条关联的证据。

`declaration_exclusions` 仅用于有源码证据、不能独立构成 kernel 的声明：`abstract_abc` 表示显式/继承的抽象方法；`incomplete_protocol_base` 表示缺少必须由子类提供的操作方法或 callable 绑定。不按类名判断，也不把真实 source/编译失败放入此表。每条记录保存冻结路径、符号、分类、理由与证据；拒绝重复、与已有 case 同时出现、或不属于 Kernel 声明的条目。

这些声明仍保留在 inventory 中，状态为 `not_independent_kernel`，单独统计而非静默删除。首批有据分类为 5 个抽象声明和 18 个不完整协议基类；不是 23 个模型不支持的 kernel，也不表示其具体子类被排除。

## 验证及执行顺序

先按组登记、验证 source 构建和参数/ABI，统一审阅 fixture 能力与完整台账后冻结新版，再增量运行新增测例。已完成的相同来源/配置不重复采集；版本、参数或输入不同则不能借用旧结果。

CPU 验证包括 fixture 参数、record 类型构造、scalar/buffer 位置、输出缓冲、整数范围和输入值对应。真实 source 验证隐藏 GPU；不为扫描调用 Op.forward 或 nvcc。

本次共用合同补充定向测试：原 Enum 身份及错误类型、返回值索引类型/越界、显式 scalar 与 buffer 的顺序、原地累计写入时各轮预热和正式采集初值一致。静态审阅和这些测试不替代新增 case 的真实 `get_tir`/模型验证，也不宣称 GPU 编译或精度已通过。

43 例 runtime 批次继续使用冻结 `48e4092`，不受本地补表影响。GPU 始终串行，忙或权限变化即停止并报告；原始证据保留。完成后汇总每一关联的 case、结果或有据可查的排除原因，独立审阅；不以一部分 case 成功冒称全仓完成。
