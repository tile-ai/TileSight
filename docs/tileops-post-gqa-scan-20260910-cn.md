# GQA之后的TileOps全仓复测

## 最新状态：模型清单已完成，CUPTI 测量进行中

2026-09-11，`full-model-v3` 正常退出，695/695 个选定测例均有记录。
`source_unchanged.json` 确认 adapter、tools、TileOps kernel 源码、TileOps 测试源码四组摘要均未改变。

| 模型扫描状态 | 测例数 |
|---|---:|
| 输出 latency | 292 |
| 入口不可用或不止一个 | 350 |
| 已取得入口，但源图不完整（扫描标签 `semantic_incomplete`） | 26 |
| 模型调用异常 | 4 |
| 未触达目标 kernel | 23 |
| 合计 | 695 |

实际触达 158 种 kernel class，其中 77 种至少有一个测例输出 latency。
这不等于全仓 238 个静态 class 候选全部得到覆盖；未构造出大参数测例、未触达、不同配置结果不一致者仍须在最终覆盖表中保留。
350 个入口问题中，344 个为 `opaque`（342 个 `TILEOPS_ENTRY_SURFACE_OPAQUE`，2 个动态 factory 未物化），6 个为 `multi_separable`。
4 个模型异常均为 GEMV 的空资源 service 列表问题；23 个未触达记录中包含 1 个测试准备超时，不能全部归为模型失败。
注意：扫描器的 `semantic_incomplete` 标签并不精确等于操作语义提取失败。逐条检查 `source_dag.blocking_reasons` 后，
其中 24 例为 `semantic_facts_partial`，2 例为 `unresolved_dependency_order`；原始标签保留，报告需要增加更具体的失败层级。

原始模型证据归档：`artifacts/tileops-post-gqa-20260910/full-model-v3.tar.gz`，
SHA256：`2b8cff3b2f4d2b6e8bd3e2f05af290a0fba00099b8747c3d5583d0f49ef78cdb`。
解包后的原始记录、TIR、profile 和日志保存在同目录下的 `full-model-v3/`。

CUPTI 批次为远端同根目录 `full-cupti-v3`，候选为 322 个已保存 PrimFunc 且扫描进程正常返回的测例，
包括 292 个有预测时间的测例和 30 个语义/模型异常测例；后者允许记录真实时间，但不生成虚构的预测误差。
计划每例 3 个 session，复用 `final-entry-cupti` 中 Add 的 session 1，因此本批显式计划 965 个 session。
设置/派发/编译等确定性失败不会反复测三遍。计划文件为 `full-cupti-session-plan.json`。
启动前已确认 GPU 1 空闲、UUID 一致、SM 1500MHz / memory 3201MHz；每轮仍单独检查。
这不表示 322 例已经成功测得时间，更不表示整体误差分析已完成。

2026-09-11 第一段 `full-cupti-v3` 在完成 110 个 session 后退出（进程 exit 1）。
下一轮开测前查询返回 `GPU-3a3112ff-837c-3b87-38d1-cb203d656589, 1500, 3199, 0`，
因此按冻结条件拒绝开始采样，而非把该次频率不符的结果算作有效测量。随后只读查询恢复为 SM 1500 / memory 3201 MHz、GPU 空闲。
原目录和全部结果保留；本地终止时进度快照为 `cupti-v3-terminal-progress.json`。

未修改代码、未放宽频率条件、未重复已完成 session。通过已有显式续跑接口，
`full-cupti-session-plan-cont1.json` 只选择剩余 286 个测例的 855 个 session，
从 `d824317278441577` 的 session 3 开始，写入新目录 `full-cupti-v3-cont1`。
已核对新计划与原 110 条结果不存在 case/session 重叠。最终汇总须合并两个目录以及此前 Add 的单轮配对证据，
不能只读取最后一个目录，也不能删除第一次批次的退出记录。

## 扫描中的问题记录（2026-09-11，非最终汇总）

以下仅记录已经出现的证据；本轮扫描的冻结代码不变，最终频次和解决方案待全量结果汇总。

### 26 个源图不完整测例的分组

| Kernel / 配置组 | 测例数 | 已有证据与后续核对方向 |
|---|---:|---|
| Div | 2 | TIR 包含 `call_extern("float32", "__fdividef", ...)`；需要决定是否为这个明确的外部调用注册语义，不能开放所有 extern |
| Maximum / Minimum | 10 | TIR 使用 `max_nan/min_nan`，当前调用表未登记；需要保留其 NaN 语义，不能按名字直接等同普通 max/min |
| Pow | 4 | TIR 已展开为嵌套条件与 `copysign`、`round`、`fmod` 等表达式；先补齐实际调用语义，再检查合法分支工作量，不能只当成一个 pow |
| Log1p / 部分 Log | 6 | FP16/BF16 TIR 使用 `__log`，FP32 Log1p 使用 `log1p`，与已有 `log` 表项不同 |
| GatedDeltaNetDecodeRawCudaFlaStyle | 2 | TIR 包含 `shfl_down_sync/shfl_sync`，当前仅有 XOR shuffle 表项；需核对跨 lane 值依赖和参与域，而非读取生成 CUDA |
| BmmFp8 | 1 | 实际阻塞为 `unresolved_dependency_order`，latency 原因包含 `async_projection_pending` 和 `nonuniform_cta_pipeline_branch:control:0002`；不是仅扩充调用表就能解决 |
| FusedTopK（一个配置） | 1 | 实际阻塞为 `unresolved_dependency_order`；其他配置已有 latency。需审计该配置的源图依赖，不能按 kernel 类统一宣称支持或失败 |

上表的调用特征来自保存的 TIR，与当前调用注册表静态比对；除明确的 blocking reason 外，完整因果链仍需后续检查。
候选修改分为调用语义扩充、操作参与域/工作量解释、依赖及异步流水三部分，统一设计后再实施；不在当前 CUPTI 批次中改模型。

### 入口层的候选解决方向（尚未批准实施）

当前模型扫描在第一个 TileOps `Kernel.__call__` 边界停下，然后由 provider 查看成员与 `forward` 源码。
因此存在辅助函数、动态 factory 或多个内部 JIT 入口时，350 个失败记录并不能证明目标 TIR 无法建模。
现有 CUPTI 插件已经在 TileOps 调用范围内观察 `tilelang.jit.JITKernel.__call__`，用于核对真实 JIT 的 PrimFunc 身份；
它目前只记录身份，不是通用的叶 kernel 捕获器。

后续可评估把测试桥接器的选取点放到这个实际 JIT 调用边界，记录该 JIT 的源层 PrimFunc、实际参数与所属 TileOps 调用，
从而避免仅凭 `kernel.kernel` 成员或静态 `forward` 调用计数决定实际入口。
这属于测试入口恢复，不改变正式模型的 Python/TIR 信息边界，也不读取生成 CUDA 或二进制来补模型事实。
必须保留 Torch 准备操作与 TileLang JIT 的边界，并处理别名、输入输出参数及同一叶 kernel 多次调用的身份。
多 JIT 情况仍需显式记录或选择具体叶 kernel；不能把整个 Op 的时间充当单个 kernel 时间，也不能悄悄只选第一个并宣称全覆盖。
是否进入下一轮以及具体接口，待本轮 CUPTI 与完整覆盖报告汇总后统一审阅。

### 首个已完成三轮有效比较的 ELU 例子（不是全仓误差结论）

`327507486088d7c4`：FP16、67108864 元素，TIR 为 32768 CTA、256 threads/CTA，无 shared-memory 分配。
三轮 CUPTI 中位数为 78.736、78.9115、78.800 微秒，三轮均满足原定身份、频率、断言和组内波动检查，
组间中位数波动 0.223%。合并实测中位数 78.800 微秒，模型 89.503256 微秒，带符号误差 **+13.583%**。
早期采样快照 `artifacts/tileops-post-gqa-20260910/cupti-progress-initial.json` 保留了这三轮记录；最终仍使用完整批次证据。

保存的模型输入可以直接复算：

| 部分 | 单 CTA 的模型时间（ns） | 249 个 wave 的贡献（微秒） |
|---|---:|---:|
| Load | 143.034921 | 35.615695 |
| 计算 | 73.380988 | 18.271866 |
| Store | 143.034921 | 35.615695 |
| 串行合计 | 359.450829 | 89.503256 |

计算 phase 的 CUDA/SFU service 分别为 40.086739 / 73.380988 ns，phase 内取较大值；上表未把两种资源再次串行相加。
`periodic_best_order` 明确记录 `source_program_order_serial`、`one resident CTA per H200 SM`。
对应 `native.py` 的递归有限区域路径向官方 `NativeModelOptions` 固定传入 `resident_ctas_per_sm=1, multi_cta_policy="reject"`。
另一方面，已获周期流水证明的路径通过 `source_pipeline_grid.py::source_launch_residency` 从源层 threads/shared 估算并发 CTA 数，
然后使用官方 `resource_bound`。这说明不同后端组装路径尚未采用统一的源层并发策略；不是 TIR 缺少 threads 信息。

后续应先核对通用有限 CTA 的资源服务、程序内依赖与 CTA 之间的并发组合是否可以共用官方接口。
不能直接删掉计算时间、修改带宽利用率来对齐实测，也不能把多个 CTA 的资源下界宣称为已证明可实现的物理流水。
此处证明了当前路径采用串行/单 CTA 假设；尚未证明统一策略后会修正多少误差，更没有实施数值调整。

### GELU 的重复表达式工作量问题（记录，不修改模型）

`c43200fbd66476b3`：BF16、67108864 元素，模型 301.039553 微秒；三轮 CUPTI 中位数为
84.575、84.623、84.655 微秒，均通过原定有效性检查，组间波动 0.095%，合并误差 **+255.742%**。
三轮原始记录保存在早期快照 `cupti-progress-gelu.json` 中，最终仍并入完整批次证据。

模型的 CUDA 计算 phase 为 922.924346 ns/CTA，249 waves 贡献 229.808162 微秒；load/store 另贡献 71.231390 微秒。
因此，仅去掉计算与访存的串行相加也不足以解释当前差距：按现有工作量计算的 CUDA 资源需求本身已明显高于实测完整时间。

保存的 TIR 将近似 erf 的多项式展开在一个表达式中，多次出现相同的限幅、缩放及平方子表达式。
静态检查到 `semantic_extractor._expression` 每次递归创建新的 expression ID；
`SemanticValueIndex.owned_compute_nodes` 与 `_expression_histogram` 按 expression ID 去重，未执行等价子表达式合并。
因此，现有“按 ID 只计一次”不能消除不同 ID 表示的同一纯计算。源层共同子表达式是明确的后续排查对象，
但尚未检查编译产物，也不据此宣称已证明 nvcc 实际采用了哪种优化或能修正全部误差。

候选方案：保留完整事实树及原始 occurrence，在派生工作量图中按明确的作用域、值定义版本和副作用规则合并可证明等价的纯表达式，
再统计工作量，记录原始节点到共享计算节点的对应关系及理想优化假设。
不能按打印文本全局去重，不能跨写入/atomic/RNG/不明调用合并，也不能把所有 GELU 替换成一个手写 erf 成本。
这项工作与有限 grid 并发策略分开评估，仍然只消费官方 TileSight cost，不拟合该测例的 CUPTI 数值。

### PReLU 的可证明广播地址与访存成本

`cb5c071950856481`：FP16、67108864 元素、64 个权重、256 threads/CTA，
三轮有效 CUPTI 中位数为 64.992、64.6395、64.6395 微秒，合并中位数 64.6395 微秒；
模型 112.293028 微秒，误差 **+73.722%**。原始快照为 `cupti-progress-prelu-relu.json`。

源层归约后的脚本已经把权重地址写成 `weight[bx // 512]`，不依赖 CTA 内的 `i/j`。
因此可以直接证明：每个 CTA 的 2048 个逻辑元素读取同一个 FP16 权重，整个输入只涉及 64 个权重（128 字节）。
这里区分逻辑读取次数、唯一地址覆盖与实际层级流量；128 字节不是整次运行必然只发生 128 字节物理传输的断言。

保存的九条 phase Timing 中，输入读取、权重读取、输出写入均提交了相同的 DDR service：143.034921 ns/CTA；
另有 CUDA 计算 21.871255 ns/CTA。三次访存和计算串行组合为 450.976016 ns/CTA，249 waves 得到上述预测。
权重读取的源 phase ID 为 `phase:3102382954b9eaf33e15`，输入/输出分别为
`phase:69df0a953074cc077c19`、`phase:393932f526906b7e05f6`。

下一轮需要沿“已化简地址 → 访问域/唯一地址 → 官方访存分析输入 → 提交 Timing”检查广播信息在哪里丢失。
这不需要按 PReLU 分类，也不是用户已排除的 Engram 动态地址序列模拟问题。
候选方案应保留逻辑工作量，同时把可证明的广播/复用事实传给官方内存模型；不能把逻辑读取次数直接当作 DDR 字节数，
也不能不经模型就把权重成本清零。当前仅记录证据，不重算或替换正式结果。

### 同一 ReLU、同一输入规模，不同源程序结构的差异

三个测例均为 FP16、67108864 元素，均完成三轮有效 CUPTI；记录见 `cupti-progress-relu-strategies.json`。
下表以三轮中位数的中位数比较，不把某个类的一种实现结果推广到所有配置。

| case ID / 实现 | TIR 中的 CTA 数 × 每 CTA 元素数 | 模型（微秒） | CUPTI（微秒） | 误差 |
|---|---:|---:|---:|---:|
| `68c498f3aa727601` / register_copy | 65536 × 1024 | 75.012902 | 64.9595 | +15.476% |
| `a5bcbd189081e616` / direct | 262144 × 256 | 71.016838 | 218.4620 | -67.492% |
| `91a8d7e4febc4f37` / explicit_parallel | 65536 × 1024 | 71.088356 | 72.8320 | -2.394% |

direct 的三轮实测为 218.4620 / 218.4305 / 218.4785 微秒；explicit_parallel 为 72.8795 / 72.8320 / 72.7515 微秒。
区别可直接在保存的 TIR 中看到：direct 的 `T.Parallel(256)` 每线程一个逻辑元素；explicit_parallel 为
`T.Parallel(128, 8)`，每个 CTA 1024 元素。direct 的配置字典仍包含 `num_per_thread=8`，
但上游 `_base.py::_build_kernel` 的 direct 分支并不把此参数交给构造器，因此应以实际 TIR 域为准，不能从配置名机械推算 tile 大小。

两种直接访问实现的模型接近同一吞吐下界，但真实时间相差约三倍。direct 的提交 Timing 为
DDR 35.758730 ns/CTA、CUDA 1.974118 ns/CTA，模型由前者主导；目前没有与 CTA 数相应的额外调度成本。
这是“输入规模很大”不等于“每 CTA 工作量足够大以达到带宽上界”的反例。
源层证据足以列出 CTA 数和每 CTA 工作量差异，但尚不能据此唯一确定真实差距来自 CTA 调度、访存发射还是其他实现限制。
后续应评估官方 TileSight 已有的粒度/并发约束能否表达此差异；若不能，在当前禁止新 cost model 的范围内应明确报告能力边界，
而不是按 direct 名称加修正系数、把类统一排除，或把本次实测值反灌入预测。

### 其他输出失败的原始证据

- **GEMV 的 Phase Timing 组装异常**：截至第 322 条记录，四个 `GemvKernel` 测例已经取得单一入口与 PrimFunc，但没有 latency。代表记录 `af194bdeb1c597b8` 的调用链为 `profile_source_primfunc → schedule_source_dag → bind_source_operation_costs → _phase_timing`，在 `operation_costs.py` 的 `max(item.service_time_s for item in services)` 抛出 `ValueError: max() iterable argument is empty`。现有代码只保留正数 service，然后未经空集合判断构造 Timing。需要进一步核对为何该 phase 的所有 service 均被滤掉，再统一定义零成本、无计算资源和缺失成本的不同处理；不能直接把所有异常置零，也不能归咎于入口或 TileSight 调度失败。
- **最终 Markdown 汇总的空 kernel 字段风险**：现有 `summarize_large_tileops_scan.py` 使用 `o.get('kernel_class', row['case_id']).split('.')`，但 `kernel_not_reached` 记录允许显式 `kernel_class: null`，默认值不会生效。JSON/CSV 写出早于此处；应保留全部失败记录，并在报告输出时明确显示未捕获 kernel。此项属于结果呈现工具，不是模型修复；先登记，不修改冻结工具。

### GEMV 后续排查线索（静态推断，尚未复算确认）

`af194bdeb1c597b8.tir.txt` 包含 `threadIdx.x=256`，以及 `for mi in range(1)` 内的 `tvm_thread_allreduce(..., tk)`。
当前 `lowering/work.py::_reduction` 仅在已有 domain shape 为空时，才从该 intrinsic 的线程参数读取参与归约的轴。
若外层长度为 1 的循环被当成非空 domain，就可能遮蔽真正的 256 线程归约范围，把归约量降为零。
这条静态线索需要在全仓扫描结束后用实际 Work 记录核实；不能据此断言四例都由此引起。
候选系统修复应区分操作的执行次数、intrinsic 的参与域和结果形状，并独立处理合法零工作量的 Timing；不按 GEMV 名称加例外。

### 放大测例的输入准备成本

23 条 `kernel_not_reached` 记录的进程结果为：17 条测试正常通过但未进入目标边界、5 条测试失败、1 条准备超时。
这不是 23 个模型不支持的 kernel。

- 17 条正常通过包括：GQA autotune 配置检查 1 条、Argreduce 调参签名检查 2 条、广播维度合并检查 1 条、
  Dropout 的 p=0/p=1/training=False 分支 6 条、FP8 e5m2 的预期异常测试 1 条、InstanceNorm running-stats 的纯 Torch 路径 3 条、
  Pool 输出形状检查 3 条。源码及测试结果表明这些记录没有提供实际 TileLang kernel 执行；保留记录，但不能与模型失败混为一谈。
- 5 条失败：Argreduce 两例放大 n 后实际策略变为 CTA，测试仍断言旧的 warp/output 策略；
  GatedDeltaNet 的配置分派测试放大 seq_len 后仍断言旧配置；FP8 Lightning Indexer 的上下文并行查询范围超出 KV 长度；
  MeanPooling 把序列轴放大到 8192，但 offsets 仍只覆盖 0..1000。
  这五项的失败栈均发生在捕获目标 kernel 之前，日志完整保留。
- 1 条超时是下面的 NanToNum 边界输入准备。

候选修正是区分真正执行 kernel 的正向测例、配置/形状单元测试、预期异常测试和非 TileLang 分支；
规模放大必须同步更新相关输入关系或提供显式合法配方，不能只改一个 shape 参数，也不能改断言让错误配方通过。
本轮未删除记录、未修改冻结测试；后续覆盖表应同时展示原始扫描清单和经来源核实的测例用途。

第 596 个测例 `f328a1f068b5bd7f` 为 `test_special_elementwise.py::test_nan_to_num_edge[4096-dtype0]`，
本轮将 `n_total` 放大到 67108864。固定 TileOps 测试的第 464–471 行使用 Python `range(0, n_total, 4)` 循环，
逐元素写入 GPU 张量的 NaN、正负 Inf 和 1.0；目标 Op 调用在此循环之后。
观察到子进程长时间运行，与这项输入准备方式一致；最终是否超时以扫描结果为准。
此类记录应列为测试准备/规模放大问题，不应冒充模型失败或目标 kernel 的 CUPTI latency。
后续可提供等价的批量张量构造，保留相同数值模式、dtype 和测试断言；本轮不修改已冻结的测试代码。

## 历史记录：正式批跑启动时的入口验证

独立实现复审已通过，见 [代码审阅](validation/tileops-post-gqa-entry-compatibility-code-review-20260910-cn.md)。
冻结清单 `large-inventory-v3.json` 含695个大参数测例；静态kernel类候选仍为238，不混用这两个分母。

最终H200入口验证（同一份冻结源码，不使用早期preflight结果）：

| 测例 | 结果 |
|---|---|
| Add，67108864元素、FP16 | complete，108.142994 µs，v3输入身份 |
| GQA，8192×8192、Hq=16/Hkv=4、D=128、FP16、非causal | complete，817.974222 µs，显式两个长度均8192 |
| 新版GemmKernel，8192³、默认coop2配置 | 真实实例已捕获，明确`forward_rebuilds_entry`；candidate/TIR/latency均无，不冒充模型成功 |

三例均通过源码不变检查。Add的CUPTI配对预验：同一PrimFunc/工作量身份、单kernel活动、测试断言通过，
1500MHz SM/3201MHz memory锁频成立，单session中位93.855500 µs，组内波动2.557%，模型高估15.223%。
这仅是一轮配对预验，不是三session最终误差；原始活动和失败前测例均保留。

正式远端目录：`/home/ang.gao/tileops-post-gqa-20260910-d2q8nM/`；
执行源码：`adapter-scan-v3`；模型批跑：`full-model-v3`；三例证据：`final-entry-model`；配对证据：`final-entry-cupti`。
模型批跑复用`final-entry-model`三例，不重复验证；本轮扫描期间冻结src/tools/tests，不修改semantic/work/cost。
所有测例按kernel边界捕获；无入口、建模失败、没有大参数配方的kernel均保留在覆盖表。

实际导入TileLang0.1.12（dev-root路径另存）、Torch2.10.0+cu129、Nsight Systems2025.6.3。
adapter通过本地归档中转，远端不是伪造git checkout；版本依据为基线819369d加逐文件源码摘要。
全仓测量和误差原因汇总尚未完成，不能把695个候选或通过的三例写成全仓验收通过。

### 扫描期间保留的入口能力边界

V2的`forward`检查复用现有AST直接调用计数，只能确认指定成员调用在源码中出现，
不是任意Python控制流的完整执行路径证明。含辅助函数、动态factory或多个成员的入口可能被拒绝；
也不能据此宣称所有条件分支选择均已被证明。真实CUPTI配对仍必须通过实际JIT PrimFunc摘要检查。
全仓结果应分开报告“模型返回latency”与“已与实际执行kernel核对且测量有效”，不能用前者替代后者。
更完整的入口选择/捕获方案留待本次全量结果之后统一设计，不在批跑中继续增加特例或改模型。

全量结束后的规模核对还必须区分Op测试参数和真实被捕获kernel的参数。清单中的8K证据来自测试配方，
不能自动证明一个多kernel Op内部被捕获的预处理kernel也满足同样的规模定义。
依据实际调用张量形状、步长、dtype和已求出的work量核对；不足8K或规模证据不足的测量单列，
不混进“8K以上kernel”的误差总体，也不删除原始扫描记录。仅有很短的预测时间不构成排除理由。

## 当前执行进度（2026-09-10，入口预验中）

- 新版入口兼容设计已通过独立审阅，代码审阅正在进行。
- V1/V2 入口描述分离，扫描器使用实际导入 checkout 的版本；模型和 CUPTI 不再把旧支持常量当作实际版本。
- 入口与扫描工具相关测试 50 项通过。一个依赖历史 manifest 的 R1 测试因存档文件摘要不一致单列，不修改存档使其通过。
- 从完整 collection 选出 694 个大参数测例，涉及 289 个测试函数入口；未经过动态捕获，不能称为 694 个 kernel。静态 238 类候选仍作为覆盖清单。
- H200 入口预验：Add 已输出 108.143 µs；新版 GEMM 捕获到实例，但发现 `forward` 动态选择的实现可能与 `kernel.kernel` 不同，该模型结果暂时无效，不与 CUPTI 比较。
- 官方新版 GQA Op 要求 head dimension 128，且原始测试长度是函数内部常量 160/270。新增 tools 中的显式 8192 测试，使用合法 D=128；先前直接调用 Kernel 的 D=64 数据不被覆盖。
- 入口错配属于扫描桥接问题，不作为改动 semantic/work/cost 的理由。尚未开启全仓动态批跑，不宣称全仓误差分布已经更新。

### 真实入口预验后的设计校正

独立审阅确认以下变化只影响 TileOps 测试入口，不改变模型分析逻辑：

1. V2 不复用 V1 的 `real_seqlen_kv < num_split * block_N` 选择器。新版实际选择流程不同，多入口未证明时仍报告不可分离或未知。
2. 新版 `GemmKernel.forward()` 在执行时重建 factory；V2 在发现实例成员之前明确拒绝该入口，记录 `forward_rebuilds_entry`。不会读取默认 `kernel.kernel` 冒充实际执行函数。GEMM 的入口验收因此改为“捕获正确实例、返回明确不支持、无 candidate/TIR/latency”；这是纠正此前关于入口不变的假设，未修改模型预期值。
3. GQA 和 Add 仍要求单一真实入口，并得到模型结果。新版合法 GQA Op（8192、D=128）的预验结果为 817.974 µs；Add 为 108.143 µs。都还没有本轮可发布的 CUPTI 配对数据。
4. 测试文件使用受信目录类型、相对路径和 SHA256 记录；运行时在当前 checkout 中解析并检查摘要，不直接执行 inventory 中任意绝对路径。旧记录的绝对路径只在当前受信目录内兼容，不猜测跨目录映射。
5. CUPTI 复核模型冻结时的 TileOps、测试、adapter 和 tools 内容，不能把不同源码的测量放进同一误差统计。

截至本次校正，相关测试 52 项通过，历史 manifest 不一致测试仍单列。全仓扫描启动之前还需完成独立代码复审和一组真实 CUPTI 身份配对。拒绝的动态入口纳入本轮全仓待解决清单，不以无限扩充前置入口解释器阻挡其他 kernel 的扫描。

### 复审补充的统一约束

- V2 的单成员和 `_compiled_fn` 入口也检查 `forward` 是否直接调用该成员；无法建立关系时记录未知，不仅对 GEMM 加拒绝条目。此检查仍是有限的入口关系检查，不是 Python 执行解释器，不承诺解析所有辅助函数。
- collection 保存完整 TileOps revision 和测试源文件摘要集合；selector 与运行器分别核对，不能用 CLI 标签把旧 collection 改称新版本。
- 测试标识规范为 `tests/<相对路径>::函数[参数]` 或 `tools/fixtures/<相对路径>::函数[参数]`。pytest 原始 nodeid 单独留存，临时解包目录名不参与配对。
- 新扫描使用 workload identity v3，把 `model_input_values` 纳入摘要；旧的无此字段调用保持 v2。CUPTI 保存并核对同一显式输入配方，实际 tensor shape 仍由运行参数身份独立核对；不把配方复核宣称为自动读取 tensor 内容。
- CUPTI 在启动前还核对 progress observation 和对应 case JSON，防止进度表中的预测值和另一份测量输入串线。

以上修正后，入口/扫描相关测试 55 项通过，原 CUPTI validation 测试 38 项通过。仍在独立复审，未宣布全仓批跑验收通过。

范围：按kernel，不按Op计时；只构造8K及以上、语义有效的测例。先扫描、记录，统一分析后再修改。
本轮不使用CUDA/nvcc产物作为模型输入；runtime CUPTI依旧用于独立对照。

## 顺序

1. 固定修复后的adapter源文件摘要、TileOps、TileLang、TileSight和H200测量条件。
2. 复用tools中的静态kernel清单、pytest参数收集、Kernel调用边界捕获及叶kernel桥接。
   测例参数、真实分派kernel、TIR摘要、所属Op、显式输入值全部保存。
3. 全仓模型扫描。逐kernel区分入口失败、语义、数量求值、图、成本绑定及最终latency失败。
   静态发现不等于运行覆盖；没构造出测例的kernel也留在分母中。
4. 对可配对的单kernel调用采集CUPTI kernel Activity。旧实测只有源码/config/输入/环境身份均可核对才复用。
   不用CUDA event，不把torch准备操作算作TileOps kernel，不把多kernel Op总时间当kernel时间。
5. 输出总表及成功率、误差分布。10%为逐项调查门槛，不是通过拟合强制实现的精度承诺。
6. 按共同原因提出修改方案并独立审阅；修改后复测和复审。Engram地址序列cache演化等已排除项单列。

结果表至少包含：kernel、所属Op、文件/函数/版本、参数/dtype/配置、规模定义和数值、输入表、
模型状态、II、kernel latency、CUPTI各session样本与汇总、带方向/绝对误差、失败位置、原因证据和候选修改。
模型II不得填入实测II列。

## 准备阶段发现

固定TileOps `7435f7411ec797075a9f08c3b6d08f41feb01071`，与本轮新GQA相同；
干净本地副本 `../TileOPs-model-scan-7435f741-20260910`，静态发现238个kernel class。
原始清单：`artifacts/tileops-post-gqa-20260910/kernel-inventory.json`。
238是静态class候选数，不是238个可运行kernel、也不是238个已完成latency。

**入口基础设施有版本差异，必须先处理，不能伪造版本继续测。**
现有 `_tileops/entry_provider.py` 只接受 `95ba6cae`，
`tools/large_tileops_scan_worker.py` 向provider传的是该常量而非被扫描checkout的真实revision。
直接拿该工具跑7435会把旧版本契约误用于新版本。此次预检发现后没有启动这条错误的动态路径。

下一步先形成小范围桥接兼容方案并审阅：

- 真实revision来自扫描冻结信息，不能由provider支持常量替代。
- 对照两版Kernel构建/调用接口及现有fixture，确认哪些通用入口仍满足合同、哪些需要新版本入口描述。
- 单独验证新GQA、GEMM和一个普通pointwise的入口身份与TIR一致性。
- 只允许入口/测试基础设施兼容修改；不借此改变semantic/work/cost，也不按kernel类别修改模型。
- 未支持的入口诚实记录。兼容通过后才启动全仓latency，不把版本错配导致的全体失败包装成模型失败。

已准备本地git bundle供183中转；尚未宣称动态全仓扫描或本轮全仓CUPTI已完成。

## 已完成的只读准备

- 本机bundle中转后，183的新目录 `/home/ang.gao/tileops-post-gqa-20260910-d2q8nM/TileOPs`
  为真实git checkout，HEAD=7435f741；没有把归档目录伪装成另一个revision。
- 官方tests collect-only：4387条，127个文件，1514个测试函数入口，0个收集错误。
- 使用现有 `size_evidence` 只读判定，未经放大就满足8K条件的参数化条目409个，涉及117个测试函数。
  这不是kernel覆盖数；后续仍须按真实分派归类及补充缺少大参数的测试。
- `collection.json` 和 `kernel-test-calls.json` 已保存在同一artifacts目录；没有执行模型/计时批跑。

选例工具还需要一个明确的collection-wide入口：现有selector以历史已观察的test ID为白名单，
直接复用会遗漏新版测试。新入口应从本轮collection选择8K参数，历史dispatch只作提示，
不能把静态候选伪造为observed。扫描期间的显式 `input_values` 应来自测例清单并传给已有profile接口，
不能将wrapper参数位置冒充TIR ABI；例如动态新GQA已有验证过的seq_len输入表。

## 兼容修改的最小验收范围（待独立审阅冻结）

| 步骤 | 仅处理的内容 | 验证 |
|---|---|---|
|入口版本|扫描冻结值、实际checkout及provider合同一致；旧版本路径保留|错误版本拒绝；新旧版本各有身份测试；不能用支持常量冒充实际版本|
|新版本入口|只复用两版已核对一致的构建/调用规则；变化部分有独立版本记录|GQA、GEMM、pointwise三例各捕获唯一真实kernel及TIR；未验证动态入口记录不支持|
|测试选择|允许从新collection全集选择大参数，历史观测只作提示|新增测试在无历史ID时仍可选；没有规模证据者不得自动称为8K|
|显式输入|清单input_values原样传到现有profile接口，保存到模型及测量关联身份|GQA动态长度可提供；未提供且不能推断时保留原错误，不猜shape|
|CUPTI关联|runtime与model使用同一checkout、实际kernel、输入和配置|先做一例新版本配对；旧版本/配置/TIR错配必须拒绝|
|批跑|使用以上通过的入口；先模型扫描，再测量|源代码冻结，所有失败/未覆盖记录；不在扫描过程中修改semantic/work/cost|

不要把上述入口兼容扩成全库动态factory解释器。需要额外语义或配置推导的kernel先记缺口，
后续依照全仓结果统一修复。本阶段不为了“全绿”修改模型预计时间、旧case预期或CUPTI样本。
