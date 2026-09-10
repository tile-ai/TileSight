# TileOps 大参数扫描：桥接整理与执行计划

状态：工具整理和独立审阅已通过，本轮 217 个大参数测例已尝试并完成问题汇总；
[最终报告](validation/tileops-large-only-final-report-20260910-cn.md)。下文保留原计划及中间状态，
不代表全部 kernel 成功计时；覆盖与失败以最终报告为准。

## 目标与边界

沿用已有 Op→kernel 捕获设施，而不是重新建立一套捕获器。全部扫描、参数构造、
计时与汇总工具放在 `tools/`。当前模型入口是 `profile_source_primfunc`，
模型仅消费 Python/TIR 和官方 TileSight cost；不修改模型、TileLang 或 TileOps 实现。

## 顺序和验证

1. 整理工具：迁移这轮误放在 `experiments/drivers/` 的扫描工具，修正根目录和引用；
   模型侧复用 `tileops_scan_pytest_plugin` 的 Op 归属和实际 kernel 捕获；
   运行时复用 `tileops_cupti_pytest_plugin` 的 kernel 重放与单 JIT launch 核查。
   把当前 source model 的字段转换与旧模型结果合同分离，不要求旧 calibration manifest。
2. 工具验证：CPU 验证参数绑定、身份一致性、结果状态和完整清单；H200 只做少量桥接验证，
   确认 Op 的 Torch 准备不进入目标 kernel 的 CUPTI 时间。独立 session 审阅，通过后才进入第 3 步。
3. 全仓清单：以固定 TileOps revision 的全部 kernel 为分母，逐个关联可执行测例。
   旧代表性测试清单只是入口线索，不等于全仓覆盖；无测例、extern、多 launch 等明确列示。
4. 扫描：仅执行至少 8K 的测例，使用锁频 H200、CUPTI kernel Activity。
   记录数值正确性、频率与稳定性；模型失败也留在结果中，不用通过项替换失败项。
5. 分析：逐项调查超过 10% 的有效误差，区分输入、结构、work、cost、调度及测量条件。
   不以调参方式强行通过，不强求消除已讨论的约 12% 差异；形成后续修改建议，不直接实施。

## 必须交付的测例记录

当前已生成 [完整 kernel 清单与首轮测例](manifests/tileops-large-only-reviewed-cases-20260909.json)：
226 个仓库 kernel 类全部有条目；106 个首轮测例、127 个备选构造。
其中 108 个类有历史分派线索对应首轮测例，仍须根据实际执行重新核对；
118 个类暂缺首轮大参数构造，不能计作已覆盖。正在另补归一化、RoPE、序列/分块等测例。

每个测例具有稳定 case ID，并至少保存：

- TileOps revision、测试/构造函数路径、原始 pytest node ID；所属 Op、构建角色、实际 kernel 类。
- 原始参数、显式覆盖参数、最终参数；完整输入 shape、dtype、stride、标量参数、kernel 配置。
- 输入生成函数及其源码身份、随机种子、数值范围；特殊索引、长度数组等输入的生成规则。
- 8K 判定使用的维度和数值。不能把 batch 的 `n` 当作归约宽度；不同 kernel 的实验规模含义明确记录。
- 模型源码与依赖版本、PrimFunc 身份、模型输出及诊断；实际 runtime specialization 与其核对结果。
- 可复现命令、Python 环境、GPU UUID、频率、warmup、输入复用/clone/L2 刷新策略。
- 每次 CUPTI activity、session 统计、正确性结果、稳定性、预测时间和误差；原始日志和报告路径及校验值。
- 未构造、未触达、编译失败、语义/成本不完整、多 launch、正确性失败、测量无效等状态和原因。

保存的是完整的可复现测例清单，不只是汇总 CSV 中的一组 shape。无需普遍保存数 GB 的输入张量；
无法由种子与生成器复现的特殊输入须单独保存，或明确标记复现条件不完整。

## 已有证据的处理

本轮直接继承上一轮纯 Python/TIR 全仓结果：
[172 个已得到 latency、19 个入口不可用](manifests/tileops-source-only-latency-stage6-summary.json)。
这些结果使用官方 TileSight H200 cost，未执行目标 kernel，也不是 CUPTI 计时。
新清单与汇总表按实际 kernel 类关联 `historical_source_only`，保存原测试入口和原状态。
“没有选出大参数测例”不等于“没有历史入口”，更不等于 adapter 不支持。
扩容后重新生成的图和预测值、CUPTI 结果另列，不用历史数字代替。

[扩展测例清单](manifests/tileops-large-only-extended-cases-20260909.json)保留已运行的首批 case ID，
新增 FFT、GEMV、归一化、序列分块等大参数构造；仅执行新增项，不重新运行首批。
GEMV 记录两个非单位矩阵轴，FFT 记录变换长度，grouped GEMM 记录总行数和 N/K，
不把这些测例的尺寸强行解释成普通矩阵乘的 M/N/K。

前一轮首批 52 个模型测例和扩展清单执行中的结果保留，标为整理前的探索记录。
新脚本的后台任务已经停止，未进入其计划的 CUPTI 全批执行。
这些记录不得冒充桥接整理后的正式全仓验收；是否复用以测例、实际模型源码和调用合同一致性为依据。
不删除历史原始结果，不额外做重复扫描以凑验证次数。
