# S3b 分区 copy/commit/wait：独立设计审阅

日期：2026-09-22。审阅者：独立 session `/root/identity_test_fixture`。

当前结论：**限定 DESIGN PASS，可实施。** 末节中央表示补充已复审，R1关闭；初审问题保留如下。完整读取 [方案](middle-ir-partitioned-copy-wait-design-20260922-cn.md)，核对 synchronization 的 issue/wait/publication 接线、CopyGroups、WaitPublicationPolicy 及 compiler_wait_publication 查询。

## 已认可的边界

CopyGroups 已按 actor 私有维护，显式 issue/commit/wait 的组序号和 wait(N) 不需要另一套解释器。固定一维、连续、warp 对齐且整组参与的首轮限制合理；不能仅删除 scope 判断就赋予任意分区 shared 可见性。

独立读取本地上游 `thread_storage_sync.cc` 的 ThreadPartialSyncRewriter 与 pass 组合：direct wait 插入 shared sync 后，partial rewrite 按线程域生成带人数的 barrier，并检查人数为32倍数。主会话的固定安装版白名单与源码核查仍是采用依据，不以本地另一 checkout 替代安装身份。

只发布本 actor 已 completed 的 request，不发布 pending/uncommitted；不能借另一个 actor 的 commit、wait 或 publication 完成本组。跨 actor 读写仍交访问版本/同步证明。现有 implicit copy、显式 partial storage_sync、复杂域和 actor 内再次分支的部分成员均不在批准扩展中。

## R1：新 group rule 的具体表示与共存方式

现有 `WaitPublicationPolicy` 只有一个 `rule_id`，构造器只允许 full-CTA 规则，v2 completion protocol/assumptions 也描述该旧规则。方案仅写“新 rule id、记录实际参与域”尚未明确消费者能读取什么。

实施前补一张小的合同表即可，不要求新增复杂框架：

- 新 group rule 的中央字段及标识、是否新 schema，旧 v1/v2 的解码及摘要如何保持。
- 一个 kernel 同时有 generic 与 partition waits 时，候选 policy 如何表示两者；不把旧 full-CTA policy 静默解释成 group 许可。
- 实际采用的 action/edge evidence 与 full/group edge reason 如何区分；参与域可直接引用既有 actor_id、ActorDomain、action.participating_coordinates，无需重复存储。
- 新字段/标识的合法值、实际成员等于完整 actor 域以及 fixed warp domain 在何处校验；policy 候选本身不能代替实际采用检查。篡改规则的负例应明确走哪个 decoder/消费者。

补齐后可快速复审；本次不要求扩大 scope 或增加独立的 barrier 生成器。

## 保留的验收

真实128/256子域、wait(N)仅释放已完成组、旧full-CTA规则回归；未知编译身份/disabled ThreadSync 不得据本规则发布；跨actor无同步读必须拒绝。新记录往返与旧摘要兼容。原两native case通过某层不等于取得latency，四examples回归仍独立完成。

本次只写审阅记录，未修改产品、测试或远端文件。

## R1 复审：中央记录补齐，DESIGN PASS

方案新增 `PARTITION_WAIT_PUBLICATION_RULE=tilelang.thread_sync.direct_wait.warp_aligned_actor.v1`，明确沿用中央 WaitPublicationPolicy 的现有三个字段。无 partition 保留旧 rule；有 partition 时新 rule 的候选可覆盖 generic 与 group，但每个实际 action 独立验域，旧 full-CTA rule 不获得 group 许可。

新 group 采用记录以 actor_id/ActorThreadDomain/参与坐标为域事实，增加 thread-axis evidence，不重复维护域副本。新鲜 semantic 负责 x binding、其余线程轴 extent=1 及固定完整组验证；decoder 校验已有域的连续性/warp对齐、完整参与、同 actor copy 完成至 eligible wait release、rule/编译身份一致。离线 decoder 不冒充重新验证编译器，这是明确的证据信任边界。

full-CTA/group 的边 reason 分开。新 rule 的假设说明参与组可见，旧 v1/v2(full-CTA) 字段、摘要、assumptions 不变；新 v2 的 rule 枚举扩展不改变旧记录含义。policy 只标候选、实际采用写 action/edge，此前混合范围与落地问题已解决。

无需进一步扩展策略框架。实施后按本方案独立代码审阅，特别检查 pending 不发布、跨 actor 不互见和旧记录兼容。
