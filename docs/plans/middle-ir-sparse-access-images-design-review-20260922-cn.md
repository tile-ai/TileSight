# 同 view 稀疏访问集合：独立设计审阅

日期：2026-09-22；审阅者 `/root`，非此子项实施者。
对象：`middle-ir-sparse-access-images-design-20260922-cn.md`。

## 结论

**限定 DESIGN PASS**，允许按计划的单变化维 shared/dynamic_shared 精确条带范围实施。
不是通用多维稀疏/跨view支持，也不提前承诺两项GEMV完整成功。

## 核对

已读取方案、当前PipelineAccessInstance、access_frontier的入参/分区/读版本聚合、
pipeline_data的单矩形接口及CopyGroups destinations协议。当前空洞不能靠外接矩形安全表示；
一份精确pieces供两个消费者共用、保留原access身份与一个completion token，方向成立。
frontier已经按原position合并writer来源，因此新pieces应保持该身份而非制造新操作。
ordered_async/dense fallback明确拒绝sparse，避免空intervals被误解成rank-0相等访问。

## 实施应保持的边界

- 计划中的整数/域校验之外，复用已有逻辑buffer边界检查：每个piece全宽须在对应view范围内，
  负起点或越界不能作为有效集合；有合法边界predicate时本步不支持过滤则明确拒绝。
- 同一access的条带展开不能改变程序次数、Work或流量；不同serial实例不得预先合并。
- frontier预算按真实piece/cell/membership计费，超限不转到旧dense证明绕过。
- 新字段进入数据证明摘要；旧无pieces行为和rank-0语义保持一致。任何冷解码只恢复数据，不授予live证明资格。
- 缺写入者、未发布、未知guard与真实冲突仍拒绝；新测试同时覆盖空洞不冲突和单piece真实冲突。

上述是计划现有精确集合语义的实施细化，不扩大解释范围。请补充边界正反例，
完成后另交独立代码审阅及原配置真实入口验证。尚未运行新实现或新扫描。
