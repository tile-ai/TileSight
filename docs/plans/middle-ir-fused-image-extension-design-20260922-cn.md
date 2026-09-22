# S2a-2：完整轴拆分矩形的平移与逻辑 fragment

2026-09-22，主会话实施前设计，待独立审阅。

固定原测例的新证据：

- DeltaNet backward carry 的 access:0038 为
  `(0, by, (x//128 + 8128) - kt*64, x%128)`，x 是 8192 元素的 parallel 轴，
  kt 在有限执行实例内已绑定。当前解析只接受 add，不接受已绑定偏移的 sub，
  错退到超过 4096 的枚举，而集合实际为完整 64×128 矩形。
- GDN h recurrence 含逻辑 fragment 的 `x//128,x%128` 写入，x 为8192元素；
  当前数学证明故意仅开放global/shared，fragment错退至枚举预算失败。

范围只扩已有 aligned_divmod_rectangle 的**完整精确矩形**合同：

1. 支持 `proven_pair_component - exact_integer_offset`。不支持
   `constant - component`、乘缩放、转换截断或未知偏移。每个中间整数表达式仍检查溢出。
2. 同一逻辑fragment坐标域允许相同几何证明：没有线程相关索引、轴完整对齐、
   全域谓词为真、其它维固定。这不把fragment跨actor共享，也不恢复物理寄存器布局；
   既有access_frontier/private-domain规则仍原样应用。local/register仍保持旧边界。
3. 原数据合同不变，不引入bounds或多片段，不提高枚举预算，不制造同步边。

验证：独立小域穷举平移、非零start/负offset；倒置减法和溢出拒绝；fragment保持同actor
读写版本，不能跨不同非generic actor提供初始化或删除无序冲突；线程依赖/未知mask拒绝。
固定DeltaNet carry和GDN recurrence原测例正式输出；仍有下游阻断照实记录。
