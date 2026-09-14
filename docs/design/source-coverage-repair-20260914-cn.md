# 全仓剩余语义与成本入口修复计划

状态：Stage A 已实施、审阅通过，并随历史清理整合到 `039d86a`。Stage B 数学部分已实施，22项完整输出恢复、115项定向测试通过；shuffle部分与Stage C依赖修复尚未实施。原始计划基线 `5fe53208f260e3da1734a34519745f552832474b`；当前数学功能分支 `fix/source-coverage-math-20260914`。

本工作与历史路径清理分开；后者在独立 clone 完成并审阅后，以独立提交整合功能修复，不覆盖目录。

## 1. 范围与证据

101 冻结批次的 26 个 semantic_incomplete 测例中：22 个基础数学调用、2 个 shuffle 调用、2 个依赖顺序未定。另有 4 个 GemvKernel 测例在 Work→Timing 阶段抛出同一个空 max 异常。数量是测例数，不是 kernel 类数。

正式分析仍只使用 Python/高层 TIR 与 TileSight 官方能力数据，不读取编译后产物，不新增定标，不按 kernel 名称路由，不拟合 CUPTI。原始扫描数据保持不变。

## 2. 依次实施的三组工作

### A：跨线程归约与零计算成本

实际重建的 GEMV TIR 与冻结记录一致。`tvm_thread_allreduce(1, value, True, result, tk)` 沿 `threadIdx.x` 的 256 个参与者归约；当前逻辑域 `(1,)` 被误当作归约域，combine_count=0。官方绑定据此返回零 service，Timing 将零 service 过滤后对空列表求 max。

设计：

1. 区分操作的外层执行次数、collective 参与范围、输出值数量。跨线程归约的参与范围必须由 intrinsic 的线程轴参数解析，不能由一般操作 domain 或目标 buffer 长度替代。
2. 用现有 semantic value index 沿定义引用解析参数至作用域内的线程 axis ID；不得按 tk/tx 等变量名称推断，不得在失败时选择所有线程轴或第一个线程轴。
3. 将参与轴 ID 记入现有 `tl.work.intrinsic_execution_axis_ids`。归约内部参与者只计一次，独立线程组/外层循环通过现有 multiplicity 计数，lifted loop 由后端展开，不重复乘。
4. 第一轮保证单结果、可确定参与轴、确定参与条件的归约。intrinsic 参数数目由其合同解释；不把多结果格式的 arg4 误认作线程轴。不明确的形式报有原因的不完整，不能猜轴。归约类型也必须核对源层 reducer 的现有保留方式；不能将未知 reducer 新增为 sum。
5. 同步修正 Work 与官方 ReduceOp 的 domain、combine_count、repetitions，保持可追溯。实现时核查现有 thread-allreduce 保留的 reducer 和 predicate 信息，缺失时在语义边界补齐最小事实，不从 CUDA 补取。
6. 合法的零计算量使用明确的零 Timing/空计算资源表示，保留 Phase 身份、依赖、同步和独立 memory service。`unsupported`、未知或错误数据不得转成零。不能仅用 `max(default=0)` 掩盖归约问题。

审阅后的实现补充：`reduce_scope` 的标准单值 Add/Max/Min 以操作数身份识别，保存 reducer 与来源 annotation ID；未知不默认 sum。高层 Simplify 会将 extent=1 的线程坐标折叠为常量0，此时该参与坐标只有一个值，不占用任何变化的线程轴，独立线程组和外层循环仍计次数。零 Timing 前验证官方 service 全部有限、非负且绑定存在。见[独立设计审阅](source-coverage-stage-a-review-20260914-cn.md)。

验收：

- 重放四个冻结 GEMV 的原 builder/get_tir，身份和配置匹配，正式入口得到有限时间；核对 256-lane sum 为每独立组 255 次 combine，而不是 0 或再乘 256。
- 最小 TIR 测试：1/32/256 参与者、外层 extent=1/多轮循环、独立 threadIdx.y 分组、轴变量重命名及定义引用。未知轴/不支持参数形式不得悄悄估计；非 sum reducer 不得误标为 sum。
- Timing 合同覆盖全零计算、零计算+访存、正常计算、unsupported 不变零；实际官方绑定与证据一致。
- 复用已有 GEMM/GQA/Sum/GELU/BMM/PReLU/Lerp 的冻结代表输入，比较结构和时间；受影响的真实 collective 变化必须逐项解释，不以旧错误值为正确性标准。
- 相关 CPU/真实 TIR 合同与独立代码审阅通过后才进入下一组。不重跑全仓 CUPTI。

### B：基础调用与 shuffle

数学部分的[独立细化方案](source-coverage-math-20260914-cn.md)、[设计审阅](source-coverage-math-review-20260914-cn.md)和[实现验证](../validation/source-coverage-math-20260914-cn.md)已形成。22/22个原始数学调用测例恢复完整预测。shuffle需要跨lane取值关系，不在数学纯值规则中一并放行。

清单：`__fdividef`（2）、`max_nan/min_nan`（10）、`copysign/round/fmod`（4）、`__log/log1p`（6）、`tl.shfl_down_sync/tl.shfl_sync`（2）。括号为受影响测例数。

在集中语义表维护调用 identity、纯值/跨 lane 效果、结果类型与 workload 解释；同时核查官方支持的 operation/throughput 映射。NaN、舍入和 shuffle 的 lane 关系不能靠简单改名丢失。只支持已明确语义的 extern 数学调用，任意 call_extern 保持 opaque。

先审阅细化映射再实施。验收必须覆盖真实 builder→semantic→Work→官方成本→完整时间；不得仅改 coverage flag。官方成本不支持的调用单列，不伪称已完成、不自行标定或拍成本。

### C：两个依赖顺序问题

BmmFp8Kernel 已有 91 phases/51 dependencies；未定关系涉及输出 c、局部工作坐标 bs/ms/ns_/swz_m/swz_n。FusedTopKKernel 已有 40 phases/61 dependencies；未定关系涉及 my_scores/my_biased 的条件读写。

先逐条解释 hazard 对，核对线程作用域、本地存储实例、互斥分支、循环代次及不重合输出切片。形成独立细化设计再审阅；禁止直接删全部 unresolved 检查、按 kernel 名称豁免或强加顺序。

验收是这两项得到有来源的依赖关系并接入正式 TileSight 时间分析，同时保留真实无序/未知冲突的反例。若后续暴露独立成本缺口，明确分层记录，不将语义成功等同于已有完整时间。

## 3. 工作纪律

- 每组一次设计审阅、一次完成后代码审阅；复用公共回归证据，避免重复扫描。
- 新工具和临时诊断不成为产品入口。冻结失败记录保留；不将当前状态回填到历史批次。
- 功能修复提交与重构提交独立。旧路径清理的测试/发布合同由重构 session 自己验收。
- 完成后更新实现记录，分别报告解析完成、官方成本完成、完整时间成功，不承诺此轮全部误差达标。
