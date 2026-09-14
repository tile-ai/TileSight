# 独立实现审阅

Reviewer session：ncu_runtime_joint_integration/implementation_review，2026-09-14。
最终结论：通过，无剩余实现阻塞。

已修复并定向复核：

- 普通 cache 的 request_count 不含 finite_region/persistent/actor 外部发生次数时拒绝分配，避免整 kernel 观测又被 native 循环重复乘。
- native 返回实际消费的内部 memory projection；joint 直接保留该对象并核对 digest，不以报告侧不同 Work 重新绑定来冒充实际采用。
- 报告只接受 observation_digest 匹配的联合结果，防止错采集 duration 被当成同源对照。
- A 类容量采用校验完整 source/参数/形状/标量 context；不匹配保留源容量并说明。
- 采集环境未证实可比时保留三个时间并列，not_compared，不计算相对误差；不缩放官方能力。

Reviewer 首次定向验证30 passed/7 skipped，最终两项复核后runtime测试15 passed。
随后真实NCU2026 raw的 ns、hz、空单位request、branches 别名归一化补充了4个定向单元测试；
19项runtime测试通过。最终安装wheel的现场组合验证65 passed、18 subtests passed，无skip。
Reviewer 对该最终单位补充再次定向复核并确认通过，无新增阻塞项。
