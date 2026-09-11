# 多 CTA 组合与表达式复用实验

2026-09-11。分支 `experiment/cta-dependency-composition`，基线 `2357b769`。
与 refactor 冻结工作分开；不修改主工作目录、扫描基线或官方 TileSight。

独立审阅：[表达式审查记录](validation/cta-expression-reuse-independent-review-20260911-cn.md)。修复索引求值副作用遗漏后，表达式投影无未解决的实现阻断。
后续正式多 CTA 接线已实施，限定验证与当前审查状态见[正式接线结果](validation/cta-residency-formal-wiring-20260911-cn.md)。以下原实验和设计讨论保留历史时点；其中“尚未正式接线”描述的是当时状态，不覆盖后续结果。

## 已讨论的多 CTA 解法（记录，尚不修改正式路径）

- 从 Python/TIR 的 block threads、shared buffers 和硬件容量统一计算源层驻留上限，不按 kernel 类别选择策略。
- shared 容量计算应包含每 CTA 1 KiB 固定驱动保留量，并记录 carveout / staged allocation 假设；不使用寄存器或编译产物作为模型输入。
- `resource_bound` 可以接收超过 4 的驻留数，直接传源层结果。
- 构造具体跨 CTA 调度的官方接口当前最多支持 4；若使用它，记录物理容量估计与建模数量两个值，后者可取 `min(容量估计, 4)`。它另有结构适用条件，不能只改一个参数就声称已构造流水。
- 不把 4 当硬件上限，也不把资源下界当已证明可达的调度。
- Sum 的 NCU 资源上限为 6；先前 7 遗漏了每 CTA 固定 shared 保留量。
- 保持官方成本和 0.9 利用率，已保存的 `resource_bound` / 4 CTA 试算：8192×8192 为 36.621410 µs（CUPTI 34.304，+6.76%），16384×8192 为 72.098400 µs（CUPTI 65.183，+10.61%）。与之前 7 CTA 试算相同，不证明真实 4→6 没有收益。

## 本轮 GELU 实验

冻结案例 `c43200fbd66476b3`，BF16，67108864 元素，128 threads、每线程 16 元素。原模型 301.039553 µs，三轮 CUPTI 汇总 84.623 µs。

先独立改变计算工作量投影，保持源事实树、phase 拓扑、TileSight 官方成本、访存系数不变；多 CTA 仅在独立诊断脚本内做对照，不直接修改生产调度。

### 通用规则

1. 在单个 semantic operation 的表达式求值范围内建立派生共享计算图。原 occurrence 和 expression ID 全部保留。
2. 使用 opcode、dtype、字面量、词法 axis / definition 身份、buffer 身份与结构化索引等组成键；不使用打印文本相等或 kernel 名称。
3. 只合并可证明相同输入上的纯操作；不做浮点重结合、交换律变换、跨 operation 提升。
4. 首轮仅允许普通 local.fragment 输入读取在同一无副作用表达式中共享；global/shared 读取、unknown、atomic、RNG、独立 call owner 保留边界。定义引用不重新计费。
5. workload 保存原 expression → representative 映射以及理想纯表达式复用假设。访存计数不随计算合并而修改。

### 验证

- 单元测试：重复纯计算可共享；dtype、常量、索引、buffer、axis/definition 版本不同不得合并；未知或有副作用调用不复用；不跨 operation。
- 冻结真实 GELU TIR 经正式 source profile 入口重算，记录原/新 workload、TileSight timing、完整 latency；与原 CUPTI 比较，不重新定标。
- 额外只读试算 1/4/6 CTA，明确是 resource bound，不是构造具体执行。
- 对冻结 GEMM、Attention/GQA、elementwise/reduction 代表 TIR 做前后对比；拓扑必须不变，计算量若改变必须能追溯到复用映射。未完成的验证如实列出，不扩大为全仓回归结论。

不承诺对齐 GELU 数值；剩余差异先记录，不引入案例系数。

## 实验结果

已在本实验分支实现 `compute_expression_graph.py`，由 `_expression_histogram` 使用其派生代表节点计数。
原始 `SemanticValueIndex.owned_compute_nodes` 的所有权逻辑未改；原始 semantic tree、访问计数、phase 与依赖未改。
canonical semantic buffer scope 使用 `fragment`（对应 TIR 的 `local.fragment`）。

### 重放与输入一致性

TVM 打印出的 TileLang tile-op 脚本不能直接使用默认 `from_source` 读回（`T.copy` / `T.region` 命名空间不兼容）。
实验未修改解析器绕过此问题，而是调用冻结 TileOps 7435f741 的官方 `_make_unary_regcopy` / `get_tir` 重建。
脚本严格比较重建的 `primfunc.script()` 与原扫描保存的 TIR 文本；不一致立即拒绝。
关闭表达式复用后，正式 `profile_source_primfunc` 精确复现原 301.0395525293619 µs。
未运行 nvcc、CUDA kernel 或新 CUPTI；183 使用原 TileLang 环境，`CUDA_VISIBLE_DEVICES=''`。

| 计算工作量方式 | TileSight 驻留配置 | 预测 µs | 相对原 CUPTI 84.623 µs |
|---|---|---:|---:|
| 原 occurrence 计数 | 原路径 1 CTA | 301.039553 | +255.74% |
| 原 occurrence 计数 | resource_bound / 4 CTA | 230.094232 | +171.91% |
| 纯子表达式复用 | 原路径 1 CTA | 122.637101 | +44.92% |
| 纯子表达式复用 | resource_bound / 4 CTA | 71.437839 | −15.58% |
| 纯子表达式复用 | resource_bound / 6 CTA | 71.231390 | −15.83% |

这里的 4/6 是敏感性试算参数，不是对 GELU 实际驻留数的测量；Sum 的 NCU 6 CTA 不能当作 GELU 的事实。
只有表达式复用接入实验分支的 workload 投影；驻留覆盖仍只存在于诊断进程，生产多 CTA 路径尚未改变。

### 变化可以逐项解释

每个逻辑输出元素的原计算量 152 次变为 34 次：

| 操作 | 原次数 | 共享后次数 |
|---|---:|---:|
| cast | 23 | 2 |
| mul | 64 | 16 |
| max | 22 | 2 |
| min | 22 | 2 |
| sub | 10 | 1 |
| add | 11 | 11 |

计算 phase 的官方 CUDA service 从 922.924346 ns/CTA 降为 206.448636 ns/CTA。
Load / Store 各自仍为 143.034921 ns/CTA，DDR/L2/L1.5 service 不变。
三个 phase 仍为 load → compute → store。282 个 owned expression occurrence 映射到 53 个代表节点，
其中包含字面量/读取等不计 CUDA 操作的节点，不能把 53 当计算次数。

### 验证与限制

- 183 目标合同测试：75 passed，7 skipped（可选环境/fixture 条件），无 GPU 编译。
- 本地新增表达式图测试 17 项全通过：纯计算、常量、dtype、操作数顺序、axis、definition 版本、buffer/index、private vs global/shared 读取、unknown/atomic、跨 operation 边界。
- 真实 Python 示例 GEMM 8192³、softcap Attention 8192、elementwise+reduction 前后 profile complete，DAG、phase timings 和完整 latency 完全一致。该回归只比较表达式复用前后，不与之前其他 GEMM/Attention 配置的 CUPTI 混用。
- 原扫描 ReLU `68c498f3aa727601` 的同 TIR 新结果为 75.012902 µs，与冻结预测完全一致。
- GQADenseWsKernel B=1/H=16/Hkv=4/D=64/S=8192 的完整 before/after 回归通过：均为 339.491146 µs，DAG 与 phase Timing 完全一致。编译方法在回归进程中被显式替换为抛错函数，证明未走 kernel 编译。

真实示例前后相等的数值：GEMM 2615.295347 µs、softcap Attention 1176.696156 µs、elementwise+reduction 2.941681 µs、GQA 339.491146 µs。
这些是指定示例与配置下的回归值，不用于替换其他测例的历史性能验证。

仍不能宣称 GELU 已达到 10%：组合后仍低估约 15.6%，且 resource_bound 不构造真实流水。
后续可单独比较官方可构造调度的适用性与有限 CTA 边界；不能以该 CUPTI 结果反推复用折扣或调整官方吞吐来“做准”。
跨 operation 复用、global/shared 读值共享、浮点重结合/FMA 推导及复杂别名不属于本次实现。

证据目录：`artifacts/expression-reuse-20260911/`。远端独立目录
`/home/ang.gao/cta-expression-probe-20260911-H8ofg6/`。
重放入口 `tools/probe_expression_reuse.py`，真实示例回归入口 `tools/check_expression_reuse_regression.py`。
归档副本：`docs/manifests/expression-reuse-experiment-20260911.tar.gz`，包含五项 GELU 对照、ReLU 重放、四个真实示例前后结果和测试日志。
不修改主工作目录、refactor 冻结基线、官方 TileSight、全仓扫描产物。未 commit/push。

## 系统化落点（2026-09-11 用户确认方向后补充）

这不是一个“GELU 修正项”，而是两个独立问题：计算工作是否重复统计，以及单 CTA 工作如何组成整个 grid 的时间。
两者不得共用一个经验系数，也不能通过选择 kernel 名称触发。

| 环节 | 消费什么 | 负责什么 | 输出及消费者 |
|---|---|---|---|
| 原始事实树与变量索引 | Python/TIR，显式参数 | 保留操作、值身份、读写、词法范围、控制和依赖 | 原事实仍供依赖图、访存分析与审计使用 |
| 派生计算表达式图 | 一个操作的 owned roots、值定义/axis 身份、已知纯度、fragment 读地址 | 合并同一求值范围内可证明等价的纯计算；不改源树 | occurrence→representative、复用政策与假设；交给 workload 统计 |
| workload 与官方成本 | 去重后的计算次数、未更改的访存事实、执行次数 | 使用同一官方 H200 定标与资源归属计算 phase Timing | CTA 内的依赖/流水分析；不在这里除以驻留 CTA 数 |
| 源层驻留估计 | threads、shared 声明及其容量假设、官方设备容量与固定保留量 | 给出容量估计和各项限制来源，不声称等于真实寄存器约束下的 occupancy | 所有正式 grid 组合入口共享同一份 residency context |
| TileSight 多 CTA/grid 组合 | 单 CTA 依赖或完成时间、各资源 service、grid、residency context | 由官方接口处理驻留组、full wave 和 tail | 完整 kernel-body 时间、组合方法与限制 |

### 需要统一的接口信息，而不是新增并行模型

表达式复用的格式集中在 `ComputeExpressionGraph`，通过以下 workload attrs 暴露：

- `tl.work.expression_reuse_policy`：规则版本；
- `tl.work.expression_reuse_map`：原表达式到代表节点的映射；
- `tl.work.expression_reuse_assumption`：理想纯计算复用假设；
- `tl.work.expression_signature` / `operation_histogram`：真正送入成本计算的工作量。

纯度判定只认结构化 TIR 算术节点和已有 call semantic registry；未登记调用不能因为名字像数学函数就被当作纯计算。
后续扩展应维护这个公共判定位置，不在各个 oracle 中重复去重。

多 CTA 正式接线需要统一保存：

```text
source_capacity_ctas_per_sm   源层容量估计（不是 NCU 实测）
modeled_ctas_per_sm           本次实际提交给 TileSight 的建模数量
capacity_limits              threads / warps / shared / blocks 的限制
shared_allocation_assumptions 声明量、staging、carveout、固定保留量
analysis_method              resource_bound 或适用的 constructive 方法
resource_scope               service 是 per CTA/per SM，以及共享资源范围
tail_context_policy          尾波如何消费官方资源 service
```

这些字段的正式归属应复用现有 source residency/grid evidence 合同，不另建一套独立 cost 路由。
当前 `source_launch_residency` 在周期路径可用，有限区域路径仍存在固定 1 CTA 的选项；下一次接线应统一消费者，而不是只改 Sum 的调用。

### 不能混淆的边界

1. 提高驻留数不会减少整个 kernel 的 CUDA/DDR 工作总量；同一资源的 service 仍由官方组合累加。
2. `resource_bound` 不受 4 CTA 上限约束，不应无条件截断；constructive 的 4 是分析规模限制，还需要满足其结构和资源作用域合同。
3. 若 constructive 只模拟 4 而容量估计更高，应明确这是简化的建模数量，不能顺手重写真实 grid 或声称剩余 CTA 没收益。
4. 不把单 CTA completion 全除以 CTA 数，也不把已按整机吞吐分摊的 service 再重复乘/除 SM 数。
5. 现有 tail 采用名义 per-SM service 的近似须继续披露；不能把更接近 CUPTI 当作 tail 合同已经正确的证明。
6. 声明 shared 之和及最大 carveout 是源层假设。缺少 lowering reuse/staging 或寄存器信息时，不将其宣称为精确实际 occupancy。

### 后续顺序与验收

1. 独立审阅本实验的表达式复用实现、证据及上述多 CTA 方案；实际错误修复，扩展能力记为 open question，避免无限加固。
2. 表达式复用保留一个公共入口与解释记录，完成针对发现问题的测试，不再重放整仓 CUPTI。
3. 多 CTA 正式接线另作明确变更：复用统一源层 residency context 接入有限区域与已有周期/grid 路径，移除固定 1 CTA 的错误假设。先验证单/多 CTA workload/service 守恒，再重算 Sum/GELU/ReLU 与已有 GEMM/Attention/GQA；不改官方容量或利用率来保数值。
4. 正式接线前不得把本轮诊断 monkeypatch 当作产品已实现；当前实验记录只批准方向，不等于全仓精度验收。
5. 与 refactor 分支分开推进。后续迁移的是公共职责与接口，不把临时重放工具注入生产模块，不擅自更改其冻结回归基线。

### Open questions

- 资源下界与构造式 CTA 调度的差距；GELU 仍低估 15.6%，不在这一步强制对齐。
- 源层 shared staging/lifetime 的更精确估计与 per-wave 带宽上下文；先披露现有近似。
- 跨 operation 的表达式复用、复杂别名和 global/shared 值复用；不属于本轮正确性前提。
- NCU 用于独立验证，不将其寄存器/实际驻留结果偷偷填入 source-only 模型。

## 独立审阅后的修订与复验

独立审阅确实找到一个实现边界问题：`BufferLoad` 的索引/谓词存在 access fact 中，不在普通 operand children 中。
如果 `F[effectful_index]` 的地址求值有未知调用或 atomic，旧纯度检查可能未看到这个副作用，错误地复用同一操作内其他 fragment 读取。

修订仅扩大**纯度检查的求值闭包**：访问表达式 children，同时递归访问 load 的 index/predicate expression。
不将这些地址表达式加入 owned compute 计数，不改变原始依赖/变量索引合同，不开展额外的别名推断。
新增 6 类反例：index/predicate/indirect_index × opaque/atomic。

修后本地表达式/变量测试 36 passed、9 skipped；183 原定向测试加新反例为 **81 passed、7 skipped**。
仅重放受影响的 GELU 小范围对照，原计数/1 CTA 仍 301.039553 µs，复用/4 CTA 仍 71.437839 µs；未重复全仓扫描或昂贵 GQA 调度。
此前 4 个真实示例的 before/after 结果保留原归档；新增反例修订的复驗范围以上述项目为准。

证据同时改进：新增 `workload` 保存实际 `SourceWorkProjection`（含执行域、计数、复用映射），不再只依赖顶层 expression graph 重建计数。
新诊断记录 `diagnostic_context` 明确 override 后的 `native_calls` 才是实际提交选项；嵌套 profile 中原“one resident CTA”描述来自旧组装路径，不能直接作为正式报告展示。
正式多 CTA 接线时必须一起替换这些硬编码描述；本轮不修改生产报告路径掩盖诊断局限。

追加证据：`docs/manifests/expression-reuse-review-r2-20260911.tar.gz`。
保留第一轮归档不覆盖，便于分别审计原实验和修订。
