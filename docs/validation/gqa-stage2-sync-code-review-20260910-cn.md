# 第 2 步源级同步实现：独立代码审阅

日期：2026-09-10。独立 session：`review_gqa_stage2_code`。

## 当前结论

**CODE PASS：两项首轮阻断已修复并通过独立定向复审，可进入 Stage3 设计。**

这不是要求提前完成 Stage3 的周期投影或 Stage4 的完整 GQA 时间。当前同步计划应继续明确
`backend_projection_status=pending`。不增加成本模型、Attention 模板或内核编译产物输入。

## 范围与证据

完整阅读 v0.2 同步设计与独立设计审阅，检查新增 `source_synchronization.py`、对应测试和检查工具，
以及 `semantic_callees.py`、`semantic_extractor.py`、`branch_partition.py`、H200 `periodic.py/native.py`
的本步改动。仓库原有大量脏修改，不把 HEAD 全量差异当作 Stage2；Stage1 已通过源码归档为
`artifacts/gqa-dense-ws-20260910/stage1-src-final.tar.gz`。

只检查 Python/TIR 和固定 TileLang 0.1.12 库接口源码；未读取内核生成 CUDA、PTX、SASS 或二进制。
独立核对 `stage2-final-capture/capture.json` 与 `kernel.tir.txt`：TileOps 为
`7435f7411ec797075a9f08c3b6d08f41feb01071`，捕获范围为 `builder.get_tir only`。
TIR SHA-256 记录为 `b7c85cfba657ae579fec78807b59d62c786b46835298cfc9351acc8f64ed2474`，
首例 B=1、Hq=16、Hkv=4、D=64、FP16、8192/8192、noncausal、softcap=0。

本轮独立运行 `tests/test_source_synchronization.py`：10 passed，1.74 秒。
独立 strict-tag decode 及核对 `stage2-sync-v2/synchronization.json`，未将主线完整回归冒充独立重跑。

## 首轮阻断 1（已解决）：通过前置 async 检查后仍可进入串行完整时间

`model_source_native_latency` 新增了当前 source/context digest 与 async phase 覆盖检查，
但该检查之后的 `nested_periodic_regions` 分支仍无条件调用 `_model_serial_official_bound`。
这条分支主动把 periodic 状态改为 unsupported，再使用 source-serial composition；
后续 persistent 的 serial policy 也调用同一入口。前置的“在 periodic loop 内且 phase 覆盖”
不排除存在嵌套有限循环，所以它不能保证后续实际仍消费已批准的周期路径。

这是本次新建 async 门槛的完整性问题。v0.2 只允许已有有效周期投影继续提供服务，
并不允许已通过门槛的异步输入随后改走普通串行完整时间。

最小修正：在唯一 `_model_serial_official_bound` 入口统一拒绝具有显式 async source requirements
的输入，返回 `async_projection_pending`。无需在每个调用分支重复检查，也无需 GQA 名称规则。
定向验证应证明该入口不能为 async 图返回 serial 完整时间，同时冻结的既有 async GEMM 周期路径仍保持。

## 首轮阻断 2（已解决）：新增同步序列化合同未严格校验字段和等待出边

`SourceSynchronizationPlan.from_payload` 使用现有 tagged `_decode`，但新 dataclass 没有字段类型校验；
现有 `_decode` 只验证类型标签及字段集合，不能替代类型检查。
`validate_synchronization_plan` 主要检查事件端点和 generation 的输入 AND 边，
未检查 generation release 到各 waiter release 的必要边。

以现有 `ready_fixture()` 生成的 complete plan 为唯一输入，独立只读诊断复现：

| 对 payload 的单一改动 | 当前解码结果 |
|---|---|
| `semantic_digest=42` | 接受，仍为 complete |
| 删除所有 `reason=barrier_wait_release` 的 constraints | 接受，仍为 complete |

第二种结果意味着两组等待仅剩 wait-entry→release 的自身 lifecycle 边，已失去 ready barrier 完成条件，
但序列化消费者仍收到 complete。这违反本步交给 Stage3 的可消费同步合同。

最小修正：为新记录落实精确字段类型、状态/端点合法值、身份唯一性和引用闭合；
检查每个 generation waiter 对应的 release 确实收到该 generation release 的必要边。
保留正确 payload 的往返与缺少 AND 输入边的原测试，增加上述两项针对性负例。
不要求给整个旧 codec 新增通用框架，也不要求 Stage3 在本步接线。

## 已确认成立的关系

| 合同 | 独立检查结果 |
|---|---|
| barrier 源信息 | SBlock 初始化保存 buffer 身份和槽位计数；TMA completion_barrier 保存 buffer+slot 的同步元数据，没有加入数据访问列表。 |
| 单一原语语义 | 显式 TMA/WGMMA 的 issue 与同步原语协议集中在原语表，普通 copy/gemm 保持 synchronous。 |
| 参与线程 | 复用有界 thread-domain 证明；真实 producer=32、两 consumer 各128；内部线程分支不 uniform 时报告 incomplete。 |
| Q ready | buffer:0008 generation0 包含1次32线程到达、2个TMA completion、2个waiter，输入共同 AND 到 release。 |
| free bootstrap | K/V free 两槽共4个 generation -1；有初始化来源，零到达、零transaction，不伪造 producer。 |
| free 复用 | 后续 generation 按槽位和代数区分；两组128线程贡献共同满足256；缺任一consumer的反例不产生generation release。 |
| named 启动 | named:1 generation0 同时保存 control:0011 和 control:0039 的两组到达，后者是初始单侧通知。 |
| 有限结尾 | named:1 generation64 仅剩 control:0049 的128线程通知；无waiter、无transaction，标记unused_partial且无release。通知未删除。 |
| WGMMA | 每consumer128次提交，即QK/PV各64；wait(1)关联126个较早组完成，wait(0)关联130个其余组完成，两者合计256。 |
| 局部推进 | async提交/单侧arrive后从issue推进，同步操作后从completion推进，wait后从release推进；没有跨actor源码顺序串接。 |
| 有限图 | 6573 events、390 generations、7722 constraints；389 complete generations、1 unused_partial，无未解析项，含环检测。 |
| 下阶段边界 | 绑定semantic/schedule digest，后端状态独立pending；没有把521条旧静态依赖与新事件约束直接合并。 |

独立读取固定库 `gemm_op.py` 与 `wgmma_macro_generator.py`：显式接口 wg_wait=-1，
SS/RS helper 均在 tile 内部循环之后提交一次，只在 wg_wait>=0 时等待。
`copy_op.py` 明确 global→shared TMA 只有发起、由用户管理 barrier。
因此本次按一个显式 WGMMA tile-op 一个异步组解释，有版本化库源码依据。

主线报告小回归119 tests + 2 subtests通过、5 skipped；已读取 `stage2-regression/manifest.json`，
五个冻结 case 均为 complete、periodic_unchanged=true、native_unchanged=true。
最终修订后证据与复审结论见下节。

## 定向复审

修订后的 `_model_serial_official_bound` 在请求 Work 或成本之前检查显式异步要求，
统一返回 unsupported / async_projection_pending；nested 和 persistent 的串行调用者均受此入口约束。
新增测试把 `project_source_work` 替换为立即失败，证明拒绝发生在串行投影之前。
因此首轮阻断1已闭合，无需多个调用分支重复维护判断。

新增同步记录现在递归检查精确字段类型，包含 tuple 叶及 union；
同时检查同步/后端状态、端点和 generation 到每个 waiter release 的必要边。
独立在真实最终 payload 上重试两项负例：数字 semantic_digest 抛出 TypeError，
删除 generation→wait-release 边抛出 ValueError，正确 payload 仍可完整往返。
因此首轮阻断2已闭合。

`finite_expansion_complete` 明确区分完整有限边界和因未知条件/事件上限终止的展开。
unused_partial 仅用于完整展开中无 waiter、无 transaction、无 release 的通知；
不会因另一 barrier 的错误而改变该通知的局部含义，也不会把截断解释成完整尾部。
join 保留参考输入的 iteration coordinates，具体 barrier 代次仍由 generation 独立寻址。
这些修订位于既有合同内，没有扩大为新执行器。

独立最终检查：

- 11 tests passed，1.84 秒；包含 ready AND、两个consumer释放、重复parity、named环、线程分支、有限上限及正式/串行入口拒绝。
- strict decode `stage2-final-work/bundle.json` 与 `stage2-sync-final/synchronization.json`，
  同步计划的 semantic_digest、bound_schedule_digest 均与最终 bound bundle 相等。
- 最终同步计划 JSON roundtrip 完全相等；finite_expansion_complete=true、synchronization_status=complete、
  backend_projection_status=pending，无未解析项；6573 events / 390 generations / 7722 constraints保持。
- 最终 bundle 仍为172 phases / 521 dependencies。
- 独立递归比较 Stage1/Stage2 最终 facts.json 的整个 work 对象：160处差异全部位于 evidence，
  排除 evidence 后逐字段完全相等。新 barrier 表达式改变证据编号和引用集合，未改变工作量。

最终审阅产物 SHA-256：

| 文件 | SHA-256 |
|---|---|
| stage2-final-work/bundle.json | `0bdc771bacdddf3d1e31c24db42b8fe3858c17d9bb1993d0c4652786eec563ae` |
| stage2-sync-final/synchronization.json | `c99364e1521c89b3521e687b2d354a641d0e49525259aa83b32422a1e7f403b1` |

本次只写审阅文档，未修改产品代码。无剩余 Stage2 代码阻断。
Stage3 仍需独立设计与审阅：共同周期轴、代次偏移、有限首尾，以及旧访问依赖到事件实例/端点的 disposition；
本次 CODE PASS 不等于 GQA 完整时间已可用。
