# S5a：先筛选候选写，再求其条件

主会话，2026-09-22，待独立审阅。

NSA topk 原配置在 values_work 阶段超过360秒。限时只读栈采样显示
`evaluate → _read → region_disabled → evaluate` 长链重复。
当前 _read 在排除当前位置之后的 writer **之前**计算 writer 的分支条件；
后面的“不属于共同循环”的 writer 也在结构排除之前计算条件。
因此原本不可能提供该读取值的写仍递归查询其条件，条件又读取当前状态。

最小方案只重排纯筛选：

1. 直接reaching writer：先检查 buffer/kind/owner/preorder，再求region_disabled。
2. 跨轮writer：先检查共享的循环作用域，再求region_disabled。

候选集合与版本选择规则不变；真正的共同循环future writer仍保留；不能删去跨轮依赖。
不缓存栈依赖结果，不新增推断值，不把超时变成估值，不改变结构或Work。

验证：未来且不同循环的writer分支不得被求值；同循环future writer仍得到loop_carried_state；
此前writer被明确禁用仍跳过；支配/分支/有限状态全部旧回归保持。
NSA topk原参数重新正式验收和记录耗时；若还有真实数据依赖，继续明示，不能宣称通过。
