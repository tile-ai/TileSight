# S2a-2 平移及逻辑 fragment：独立设计审阅

日期：2026-09-22。审阅者：独立 session `/root/identity_test_fixture`。

结论：**限定 DESIGN PASS，可实施；固定 offset 的中间整数范围是本轮代码验收项。** 已完整阅读 [方案](middle-ir-fused-image-extension-design-20260922-cn.md)，核对现有 `access_images.py`、resolver 整数求值及 pipeline_data/private frontier 的消费。

## 批准范围

1. 完整 aligned div/mod 矩形的某分量减去已确定整数，是精确平移，仍可返回原 intervals。只支持 component-offset；不把 constant-component、缩放、未知值或截断转换当作相同规则。
2. 允许 fragment 的无线程相关索引、完整逻辑 parallel 域采用同一几何证明。结果仍按原 buffer 和 actor 域进入版本/冲突检查，不表示 fragment 跨 actor 共享，不推断物理寄存器布局。
3. local/register 原边界、完整轴配对身份、全域 guard、非对齐/稀疏拒绝均保持。不提高枚举预算，不改变 schema、Work 或同步边。

## 必须具体落实的整数范围检查

当前 resolver 对 exact add/sub/mul 使用 Python 整数算术；`query.evaluate(...).exact` 本身不证明固定 dtype 的各中间结果未溢出。因此实现不能只对最终平移后区间调用 integer_range_fits。

例如 int32 offset 由 `1073741824 * 2` 得到，再参与一个能抵消到 int32 范围的最终减法，不能仅因最终结果可表示就通过“无溢出的数学平移”证明。更复杂 offset 中，溢出后再除法可能直接改变最终值。

最小验收方式：复用中央表达式 children 和既有 query，核固定 offset 所需中间整数表达式的范围；未知/无法证明则不进入快路。不要求修改通用 resolver 或新增整数求解框架。已有 component 链的加减结果范围检查也应继续保留。

## 验证

方案中的小域独立穷举、非零 start、负 offset、倒置减法、未知 offset、thread 索引/mask、fragment 同 actor 正例及跨非 generic actor 初始化拒绝足够。增加 offset 内部溢出后抵消的负例，避免只测最终 sub 越界。

片段之间的真实无序访问仍必须拒绝；不能由 exact geometry 生成任何新依赖。两个真实 case 正式入口的下一终态另记，越过几何预算不代表端到端完成。

本次未改产品、未执行真实输入/GPU 测试，未提交或推送；实施后独立代码审阅。
