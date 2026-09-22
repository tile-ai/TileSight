# 高级 IR 最小移植：独立设计审阅

日期：2026-09-22。审阅者：主会话 `/root`，不是此子项实施者。
对象：`high-ir-restoration-port-20260922-cn.md`；基线 cc51c9f。

## 结论

**限定 DESIGN PASS**：允许实施计划第1–3步中的快照、源层准备、共同输入抽取、
必要来源/验证小改和定向验证。不是代码通过、公共fallback通过，也不是全仓恢复完成。
同意所列接口、PreparedSourceInputs字段及独立model-only guard迁入。

## 核对依据

- 已读取当前api的完整输入绑定段和Prepared验证实现，抽成input_preparation可以保持
  scalar/shape/显式输入/内部轴禁止绑定语义，且不依赖capture或Prepared。
- 已核对413cf9b及旧HEAD的source_snapshot源码：旧实现确实持有原始live PrimFunc，
  增加JSON摘要不等于隔离；新计划要求独立证据对象及真实Layout/定义/同名轴验证，必要且有界。
- 已读取L0验证与S4进度：240/240为历史恢复结果；S4末轮全量验证未闭合。
  不将这些数字直接移交给新代码，也不移植未完成的S5。
- 高级IR只提供模型事实，不借入middle execution selection；runtime资格由公共合同统一管理。
  高层缺capture可以报告模型结果，不能伪装已关联device或已完成joint。

## 实施检查点

1. 输入抽取前后对中间路径的绑定结果逐项等价；FFI字符串只在产生边界规范化。
2. source snapshot证据对象用于语义遍历，不交编译器；原对象变动不污染snapshot。
3. source_evidence缺失仍走原中间校验，不能靠删除来源字段绕过完整性验证。
4. 仅做源事实校验的helper不import Prepared/API；共享JSON工具下沉后不得反向依赖API。
5. 四例真实CPU测试不得以skip代替；全扫等待公共入口接线，禁止为跑数字新增第二套入口。
6. 确认kernel错误才跳过；源层容量估计缺证不能冒称硬件已证不合法。不新增替代case。

代码完成后仍需另一独立会话审阅。方案之外的覆盖扩张按有界问题另审，
本审阅不提前批准所有未来解析规则。
