# 工作量对账统一方案

日期：2026-09-20。状态：用户批准的旧接口退出、新账本统一已完成；独立设计与代码审阅通过，完整产品测试、隔离安装及四个代表示例通过。尚未提交或推送。结果、跳过说明及耗时见[实施验证记录](../validation/work-accounting-unification-20260920-cn.md)。

## 1. 制定方案时的现状与测试结论

本节保留实施前的盘点；实施后的完整测试已通过，详见本文开头链接的验证记录。

最近完整依赖环境的全套记录 `contracts-candidate-final.xml` 有十三条失败。Stage C 已将对应十个函数全部迁移到当前正式路径并分批复测通过，但当前工作树还没有一次新的全套结果。因此只能说“已知十三条失败已解决”，不能说“当前全量已通过”。本地较早的零失败批次有 212 个依赖 skip，也不能替代完整环境验收。

这里的“全量”指产品测试范围，不指 TileOps 全仓所有 kernel 均已支持。测试范围应明确为 `tests/` 及 runtime 已登记测试；不能把 `tools` 中供采集用的 kernel/上游测例当成产品单元测试自动发现。

旧辅助接口在原 persistent 输入上仍报告十项次数不一致，详见 [调用盘点](../validation/contextual-stage-c-work-and-legacy-helper-20260920-cn.md)。这些错误不是当前正式路径的十条失败，也没有因测试迁移而被修复。

## 2. 根因

`TileLangSemanticInterpreter._with_execution_count` 可以把单次 Work 之外的执行次数计入返回值，同时记录 `tl.work.execution_factors` 与 `tl.work.execution_multiplier`。

旧 `build_work_multiplicity` 只从操作 domain 的轴/形状登记因子；旧 `validate_work_multiplicity` 也只按这些因子核对 Work。例如：

```text
单次 tile 计算量 2MNK，外层循环执行 4 次
解释器输出：4 × 2MNK
旧账本只登记 M、N、K
旧校验预期：2MNK
→ 对账失败
```

这是范围不一致，不表示模型应乘一个补偿系数，也不表示对账报错应该被忽略。上下文相关循环更不能用全局最大次数代替每个 CTA 的实际发生次数。

## 3. 方案选择

| 方案 | 代价与边界 |
| --- | --- |
| 修补旧账本 | 需纳入执行因子、条件参与线程、零次数、被外部持有的轴等，并长期维护第二份与正式路径不同的合同。只补乘数无法覆盖这些情况。 |
| 统一到正式路径并退出旧账本（建议） | 正式 source 已有单次 Work、次数归属、逐 CTA 计数和选中 CTA 实例。迁移旧测试的有效监测责任后，退出旧 builder/validator；不增加一套循环求解器。公开导出删除是显式兼容性变更，需先确认。 |

建议第二项。不把所有旧类一起删除：正式路径仍使用的 `TileLangSemanticInterpreter`、`prove_branches`、通用数据类型和其他仍有消费者的结构分析必须保留。

## 4. 统一对账规则

不是要求所有层保存同一个总数，而是要求每个数明确说明范围、并能组合复算。

| 范围 | 使用现有信息 | 检查内容 |
| --- | --- | --- |
| 单个操作的 Work | 语义操作、计算域、表达式统计、访问投影、现有执行因子 | 计算量及逻辑读写量各自可复算；已由 Work 计入的次数不得再在外层重复乘。保留普通路径在 Work 内折叠次数的合法方式，不强迫全部 kernel 改成有限展开。 |
| 循环/空间轴的次数归属 | 正式 `build_source_work_domain_ownership` 与 `build_source_multiplicity_ledger` | 同一作用域内每个乘数只有一个使用位置；grid、线程映射、tile 内元素域与时间循环不同。两份正式结果必须一致，不能另起旧账本来解释。 |
| 某个 CTA 的总工作量 | `SourceCTAWorkCensus` 中真实坐标和 phase 发生次数 | 当前上下文路径所有时间轴外置，CTA 总量为单次 phase Work × 此 CTA 实际发生次数的求和；零次、不活跃分支、break 后操作计零，不用最大迭代数替代实际次数。 |
| 选中 CTA 的 DAG | 同一 CTA 的 workload-owner 实例与 census 行 | 每个 phase 实际 owner 次数等于该行计数；控制节点不增加工作量，多操作组成一个 phase 时不能重复乘整份 phase Work。 |
| kernel 范围 | launch、全 CTA 轻量统计、正式 grid 组合 | 全域工作量可求和；最大计算量 CTA 的预测时间不等于全域工作量总和，更不伪造全部 CTA 的 latency。不能把 grid 次数同时乘入 Work 和 kernel 组合。 |

计算量、逻辑访存量与 cache 推算后的实际层级流量分别对账，不能互相代替。此方案不改成本、cache、驻留策略、CTA 选择或 TileSight 调度。

## 5. 实施边界与顺序（已批准）

1. 冻结当前代码与测试清单，明确要保留的旧监测责任：domain 改动、loop 次数、grid、线程映射、重复/缺失 owner、错误轴身份、零次、状态及条件退出。设计独立审阅通过后才改实现。
2. 在正式 Work 对账位置集中检查上述归属和数值关系，优先复用当前合同和校验器；不扩增一套大而全的账本框架。若现有结构不能表示某项必要证据，再提出最小字段变更与编解码规则。测试使用独立手算，不能仅比较同一函数生成的两份结果。
3. 迁移剩余旧账本测试和调用者，逐项记录替代覆盖；批准公开接口退出后，删除旧 `build_work_multiplicity` / `validate_work_multiplicity` 及相关导出、仅为其服务的代码。不能建立忽略参数或静默改变含义的同名 wrapper。若确认仍有外部用户，应另定兼容期，本次不擅自删除。
4. 验证当前 kernel 预测不变，进行一次完整依赖环境产品全套测试、隔离 wheel 安装及必要正式入口验证；已有同版本昂贵入口结果可按明确源码身份复用，不重复扫全仓。独立审阅实现、测试责任迁移和退出清单后，再申请提交。

## 6. 验收重点

- 单次计算/访问量手算，以及执行次数 0、1、多次；含嵌套、动态上界、break 和不均匀 CTA。
- 修改已计入的乘数、外置次数、owner、domain 或 grid，必须能检出错误；新增合法外部循环应反映正确总量，而不是一律拒绝。
- 原旧账本 GEMM 等反例的监测职责全部迁入正式路径，不能仅删除失败测试。
- persistent 的十项旧错误通过退出其错误合同消除，不宣称旧算法被修好；正式计算量仍与已冻结手算一致。
- GEMM、Attention/GQA、Sum、GELU 的 phase 工作量、依赖、Timing 和最终预测不因清理而变化。未知工作量仍显式报错，不填零。
- 产品全套零 failure/error；依赖 skip 列明且相关必需项在完整环境补齐。TileOps 全仓支持率另行统计。

## 7. 公开接口退出已批准

用户已明确批准退出 `build_work_multiplicity`、`validate_work_multiplicity`。删除它们在两个 lowering 包入口及模块 `__all__` 中的导出，不保留同名静默 wrapper。其他仍在使用的 Work 解释器、旧结构测试接口不在删除范围。发布说明记录旧调用者应接正式 source Work 入口，不声称旧签名可直接替换。

## 8. 实施接口细化

统一逻辑放在 `model/work/accounting.py`，合同继续使用 `contracts/work` 的 `WorkDomainOwnership` / `MultiplicityLedger` 和 `contracts/source/work.py` 的 `SourceWorkProjection`；不新增第二种账本 JSON。

- 一个内部轴归属决策函数统一 block/thread、外置时间轴、finite、periodic、predicate、Work 的选择，现有两个公开 source builder 从同一决策投影。普通 Work 内折叠不变。兼容既有 externally-iterated 的 ownership=`periodic_iteration` / ledger=`persistent_assignment` 标签映射，但选择只计算一次；不能凭旧 `loop.persistent` 标签偷偷改变一侧的归属。重叠 finite/external 请求需显式拒绝，不取两个不同优先级。
- `validate_source_work_accounting(source, projection, *, externally_iterated_axis_ids=(), finite_region_axis_ids=(), lift_periodic_axes=True, parameter_bindings=None)` 返回明确错误列表；正式 `project_source_work` 返回前执行。它检验轴归属与镜像完整性、operation/phase/accounting 唯一覆盖、实际 Work 的执行因子及数量内部一致性、logical-access 读写求和。未知 Work 原状态保留，不把未解析值当零或强制完整。
- 工作量校验不得再以所有 domain 轴乘积机械替代每种操作的工作量。矩阵乘使用解释后的 shape、repetitions；pointwise 使用 typed histogram、logical-elements；reduction 使用 combine/output/finalize；访存用逻辑 footprint 与读写量。执行 factor 不得重复、不得属于外置轴或 block 轴，effective multiplier 要遵守实际参与线程口径，不能把 atomic 的参与线程数退化成整个 thread domain。
- 数值内部自洽不足以通过：操作/domain 归属、axis extent、已知 intrinsic dimensions 必须与同一次绑定后的源事实核对；例如 source.domain 改动后旧 Work 不能继续通过。校验接收同次 `resolved_bindings`、`buffer_shape_overrides` 和 scalar 绑定上下文（或其已准备好的窄 facts），直接复用现有维度解析函数，不重跑解释器、不另写求值器。已知 launch grid 与 block-binding 轴、已知线程数与线程轴映射也须对上；无法求值仍保留原未知状态，不猜数。
- 重用已有 CTA census 的计数和选中实例对账，不重新执行状态求解、建图或官方成本来做账本检查。来源身份仍由现有 source/quantity/work/sync digest 链约束。
- 旧 scalar identity、GEMM domain/loop/grid/mirror/owner 反例迁为正式 source 的小输入测试；S4 仍保留真实 GEMM/reduction/conv/attention 单次公式，删去旧账本调用和仅属于其格式的预期。正式账本无轴时根 identity 记录仍需检测缺失/篡改。

验收顺序：小合同与全部原 S3/S4 → 固定依赖环境 `pytest tests/` 一次全套（含 runtime 登记测试，不发现 tools 上游 fixtures）→ wheel 隔离安装与四个代表 example/本轮 persistent 的预测数值对照 → 独立代码审阅。依赖缺失和环境错误单独说明，不通过 skip、删测试或变更期望数值消除。测试耗时记录到本轮验证文档。
