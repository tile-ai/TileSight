# S3b：固定线程组的显式 copy/commit/wait 与组内可见性

2026-09-22，主会话，待独立审阅。仍不读取CUDA/PTX产物，不更改kernel或成本。

目前 CopyGroups 已按 actor 分别维护，但 issue/wait 限于 actor:generic；因此已证明
128线程consumer的中间IR也被拒绝。不能只删除这两个判断，wait完成与共享可见性需分开。

## 编译器依据与首轮范围

固定安装摘要沿用 wait_publication.py 白名单。官方 ThreadSyncAfterWaitGroupInserter
在 direct SeqStmt/Evaluate(wait) 后补 shared sync；同文件 ThreadPartialSyncRewriter
把固定线程子域内shared sync变为named barrier（人数必须为32倍数）。首轮只认
一维threadIdx.x的连续、warp对齐、长度为32倍数的固定actor域，其余线程轴extent=1。
每次issue/commit/wait必须由该actor全体执行，不包括actor内再次分支的子集。

- CopyGroups仍每actor一份，不合并不同组的commit或wait。issue/commit/wait的组队列
  语义与generic相同，wait限额仍0..7，缺commit、wait未完成、混合隐式commit仍拒绝。
- 引入独立registered rule id，描述“参与线程组publication”，不沿用full_cta标签。
  只有原编译身份、direct wait证据、静态域和显式组合同全部满足才采用。
- 等待只完成该actor已提交的组；采用compiler publication时只向该actor后续操作
  建边，不能据此宣称其它actor已见到数据。跨actor仍需已有barrier及版本顺序证明。
- 不增加假barrier操作/计数，不新增Work，不把零工作量同步收取copy成本。metadata
  中记录rule和实际参与域，旧fullCTA规则和v1/v2原记录解码语义不变。
- 显式partial storage_sync、隐式async_copy与复杂/非连续线程域不在本批扩大范围。

## 测试与验收

真实TIR固定128/256子域，完整commit/wait成功；未wait、留pending、未commit、未知
编译身份、disabled ThreadSync、非warp倍数/非连续域、actor内部分参与均拒绝。
同一共享buffer由两个actor访问但无跨actor同步时数据证明必须拒绝，不能靠本规则互见。
已完成旧fullCTA和TMA/WGMMA负例保留，序列化rule篡改拒绝，新rule往返稳定。

DeltaNet native、GLA native原测例正式prepare/profile，记录latency和墙钟；若推进到
其它证明失败仍不计成功。独立代码审阅与四examples回归。

## 中央记录与混合范围

在 contracts/source/transfer_modeling.py 新增 PARTITION_WAIT_PUBLICATION_RULE：
`tilelang.thread_sync.direct_wait.warp_aligned_actor.v1`。沿用 WaitPublicationPolicy
现有 rule_id/compile_identity_digest/eligible_control_ids，不新增平行策略表。
无partition时继续旧fullCTA rule；存在partition时采用新rule，允许其候选wait在generic
全CTA或满足限定条件的actor执行。同一policy覆盖候选，实际采用仍逐action判定。

v2字段不变，rule枚举增加；旧v1/v2(fullCTA)摘要及assumptions保持原样。新rule的
assumptions明确仅参与组可见。来源、活跃copy和身份校验沿用原合同。

实际采用域复用 SyncAction.participating_coordinates 和对应 ActorThreadDomain，
不重复保存。采用前按semantic thread binding验证仅x维可多线程，其余轴extent=1、
坐标0，x坐标连续且起点/长度warp对齐，参与者恰等于actor全体。generic规则保留。
新group action evidence另外保存 `compiler-publication-thread-axis:<axis-id>`。
组内边使用 `compiler_actor_wait_publication`，fullCTA仍用原reason；不创建跨actor边。

同步记录decoder/validator校验新group边的目标是带该policy且eligible的wait release，
来源是同actor copy完成事件；action参与者与actor domain完全相等，证据axis属于该域，
该axis上坐标连续warp对齐、其它坐标为0，rule/compile identity证据与plan一致。
实际threadIdx.x名称/extent来自新鲜semantic检查，不声称离线decoder重跑了编译器。
伪造/丢失policy或域、将新group边改成跨actor边均拒绝。
