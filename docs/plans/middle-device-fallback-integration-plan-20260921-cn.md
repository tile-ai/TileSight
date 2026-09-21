# 中间层为主、device 信息可选增强：调整方案

日期：2026-09-21。状态：两个子方案均已实施并取得独立限定 CODE PASS；本轮约定范围的集成验证完成，见[实际验证记录](../validation/middle-device-fallback-integration-validation-20260921-cn.md)。四代表数值未变，但冻结的 37 个失败测例仍未得到 latency；本方案不以删除检查或更换拒绝原因代替成功。

独立审阅：[kernel 级可选 device](optional-device-context-design-review-20260921-cn.md)、[copy 中间层回退](middle-copy-fallback-design-review-20260921-cn.md)。前者选择真实 `device_execution=None` 加中央选择记录的方案 A，不制造伪 device 对象；后者首版限定完整 CTA 的 managed copy 与单选举组 TMA，并检查同代际所有 producer（包括未携带 emit_arrive 的前序 copy）。

## 1. 本次调整的决定

此前将部分“无法证明最终编译实现”的情形直接视作整个模型不可分析。用户本次明确调整：device 层若有可靠、可关联证据则采用；没有则标明未采用该层信息，继续按中间层可用信息分析。

信息来源分为中间层事实、中间层建模假设、可靠 device 证据。模型结果不因此冒充实际执行；来源、回退原因及假设须进入结构化报告。这里的中间层仍是同次 lowering 的 pre-LowerTileOp 快照，不回退至 get_tir 原始树。

本次不改变 TileSight 成本来源、DAG/model_native 入口，不增加逐指令模型、不运行 NCU/CUPTI、不按 kernel 类别特判。

## 2. 两个相互独立的子项

### A. kernel 级 device 执行环境

独立 capture/association 与中间层分析资格。不能唯一关联 host launch、device 函数时，不采用该层线程数/shared 等字段，回到已有中间层估计。不能取第一个 device 函数、拼接不同 kernel 的属性或把多 launch 数量求和当一个 launch。

必须先从中间 IR 的实际结构证明它是现有模型支持的单 launch 范围，不能仅以语义树生成了一个 launch 字段就当作证明。中间层真实多 launch 仍明确 unsupported。lowering 编译失败、快照篡改、编译身份冲突仍拒绝，不属于可选证据缺失。

runtime/joint 的匹配资格与模型可分析性分开：没有唯一真实执行目标时，模型可按中间层输出，但不能生成假 device symbol 或以模型估计通过 runtime 关联校验。已有唯一匹配的四代表维持正式 runtime 合同。

具体实现与边界见 `optional-device-context-plan-20260921-cn.md`。

### B. copy 机制与完成语义

中间层能解释明确的copy请求、barrier身份、commit/wait及参与范围时，按该整套协议建模；不再因没有最终device证明一律拒绝。该结果标为中间层语义假设，而非实际lowering确认。

选择的搬运机制、完成协议及其Timing必须一致；不能分别取不同层的字段拼装。有效device逐copy证据尚未接入时不伪称已经采用它。没有可解释协议、缺少等待/发布、状态版本未覆盖等仍报告具体缺口，不自动补完成边或把所有copy串行化。

原F01共23项：16项只有TMA emit_arrive，5项只有外部管理的async copy，2项兼有。故分别定义到达计数/leader与提交组/等待/发布协议，避免混为一个“允许fallback”布尔开关。

具体实现与边界见 `middle-copy-fallback-plan-20260921-cn.md`。

## 3. 实施和验证顺序

1. 两个具体方案分别独立审阅通过，再分组实施；中央contracts保持单一归属，不在report另建解释规则。
2. 定向单元、负例及JSON往返，确认回退不会接受损坏或冲突证据。
3. 分类重放原F02的14项和F01的23项，保存同一固定case输入及阶段耗时；每项区分device已用/未用、中间层是否可分析、后续新阻断。不能承诺37项全部恢复latency。
4. 合并后四代表（GEMM、GQA、GELU、Sum）跑一次正式模型回归，比较IR、工作量、依赖、驻留来源、Timing、latency及报告差异；未涉及的路径不应回退。
5. runtime/joint使用现有匹配记录及合同测试，验证唯一身份路径不变、身份不足不会误接。补报告JSON/表单/HTML/Perfetto中的来源与假设检查，不重采性能数据。
6. 产品全套和wheel安装在合并末版各跑一次，避免每个小项重复。随后独立代码审阅，发现问题限定修复并复审。

F03/R4及前一组R3已通过的未提交修改保持，不顺手修改FP8状态求值、shared-expert down有效访问范围或MLA数据版本问题。本轮不自动commit/push；发布按用户指示拆分。
