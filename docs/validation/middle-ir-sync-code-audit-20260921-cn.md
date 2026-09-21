# 中间 IR 旧增量：同步、提交组、周期坐标及工具独立代码审阅

日期：2026-09-21。基线：`7cfa9f45d634f98d724848d5fe62c2e66c954077`。

结论：**REQUEST CHANGES：当前增量存在两项 P1 接受边界错误，应先形成接受合同修正方案，经独立审阅后实施，再复审。**
这不是对 compiled supplement 新计划的再次设计审阅；不要求尚未接线的 Stage A/B/C 已经实现。
修正方案可以收窄现有接受范围，不必以完整实现 supplement 为前提。

## 范围和方法

以 [本轮输入 SHA 清单](middle-ir-code-audit-input-20260921.json) 固定的工作区为对象；同时读取基线 diff 和未跟踪新文件，不能只看 `git diff`。
本审阅覆盖：

- `contracts/source/synchronization.py`、`model/graph/synchronization.py` 的 TMA / managed-copy 增量；actor fragment 的独立覆盖审阅由并行报告负责。
- 新文件 `model/graph/copy_groups.py`；`model/graph/periodic_pipeline.py`、`pipeline.py` 和 `model/backends/tilesight/source_pipeline_costs.py` 的增量。
- `model/semantics/extract.py` 的 TMA / managed-copy 路径；`catalog/tma.py`、`async_copy.py`、`control.py`、`surfaces.py` 的相关注册。
- `tests/test_managed_copy_groups.py`、`test_middle_ir_semantics.py` 的 TMA 部分、`test_periodic_slot_streams.py`。
- `tools/scan_middle_ir.py`、`tools/probe_middle_ir_origins.py` 全文件及 `tools/README.md` 增量。

完整读取了 copy-groups 验证记录、sync-evidence-review 和 origin-probe 记录，并独立沿代码检查入口、事件、工作量所有权、访问证明及成本入口。
固定 TileLang 源码依据为仓库旁 `tilelang-v0.1.12-source`，版本 `0.1.12`、记录 commit `2d63708c8ad57196051c4636a1167c5453c73a48`。
已有 196 passed / 1 skipped、21 例 4 complete / 17 unsupported 不在本审阅中重新认证。
没有改产品或现有测试，没有全仓扫描、GPU、NVCC、commit 或 push。
为主 session 统一执行小反例，只在证据目录新增 `audit_async_contracts.py`；它只建图和运行官方 host/device IR lowering。

## P1-1：TMA 的 emit_arrive 未经 lowering 合同就兑现，且丢失 leader scope

位置：[tma.py:6](../../src/tilesight_for_tilelang/model/semantics/catalog/tma.py#L6)、
[extract.py:1549](../../src/tilesight_for_tilelang/model/semantics/extract.py#L1549)、
[synchronization.py:536](../../src/tilesight_for_tilelang/model/graph/synchronization.py#L536)。

新增 decoder 只保存 `emit_arrive`。执行器只证明 barrier slot 在参与者之间一致，且 `expected == 1`，随后固定设置 `arrival_members = (members[0],)`、`contribution = 1`。
这既没有证明选中的 lowering 分支真的实现 emit_arrive，也没有证明实际只有一个 elected scope。
校验器 `contracts/source/synchronization.py:296` 只验证该已生成记录恰有一名代表，不能补上这些输入事实。

固定 TileLang 的公开 `T.tma_copy(..., leader_scope_threads=...)` 参数会写入调用 annotation；
`src/cuda/op/copy.cc:211` 的 `GetLeaderScopeThreads` 明确优先读取它，`:2089` 用该值构造实际 leader 条件。
`src/tl_templates/cuda/intrin.h:92` 的定义是每个指定线程组 elect 一人，其中 `thread_extent == 32` 时每个活跃 warp 都返回一名 elected lane。
所以“一个 tile 调用”不能单独证明“一个到达贡献”。
此外 `copy.cc:2262` 的 `LowerBulk1D` 在 `:2377` 的 explicit TMA 分支只生成 expect_tx，完全不读取 emit_arrive；只有非 explicit TMA 分支添加到达。
`src/tl_templates/cuda/barrier.h:104` 与 codegen `:2486` 确认 expect_tx 不隐含 arrive。

触发例：128 线程 CTA，`tx < 64` 为 producer，另一半为 consumer；producer 对同一 barrier[0] 调用
`T.tma_copy(X, S, barrier=B[0], leader_scope_threads=32, annotations={"emit_arrive": 1})`，barrier expected 设为 1。
本轮真实运行的两个测例均得到 semantic、sync、data proof complete；typed arguments 都没有 leader_scope_threads，模型都记一个 arrival。
实际 after-LowerTileOp 和 final device IR 走的是 bulk1D：producer 只有 expect_tx 与 tma_load，**没有任何对 B 的 arrival**。
producer 的 elect 参数分别为 32/64，但不能据此把本次实测说成“两次/一次 arrival”：两例实际都是零次。
输出一侧的 `tma_store_arrive` 属于 store group，不是 B 的 mbarrier arrival。
这已直接复现“模型发明 arrival 后 complete”；无需执行 GPU 来发现错误。

leader scope 丢失则是同一接受合同的第二个缺口：对确实实现 emit_arrive 的 descriptor-based TMA 分支（`copy.cc:2068`），64 人 producer 配 scope32 会产生两个 elected 到达，不能固定代表为一人。
该第二点来自固定源码推演，不冒称本次 bulk1D 例实测了两个到达。
本反例不是要求支持所有 TMA 变体：未证明所选分支会发出到达，或未证明 exactly-one scope 时，明确 unsupported 即可避免错误接受。
同样的 scope 差异还会影响实际传输发起次数，不能只在最终 validator 中把 count 改为期望值。

测试缺口：现有 elected fixture 固定 32 人 actor，只测 `emit_arrive` 的存在性、0/1 解码、expected 非 1 拒绝和 completion AND join；没有 bulk1D 未发出到达、真实 public leader 参数、64 人 actor、多个 elected warp 的反例。

## P1-2：managed-copy 请求已被当成实际异步协议并放行成本

位置：[async_copy.py:22](../../src/tilesight_for_tilelang/model/semantics/catalog/async_copy.py#L22)、
[extract.py:1588](../../src/tilesight_for_tilelang/model/semantics/extract.py#L1588)、
[synchronization.py:424](../../src/tilesight_for_tilelang/model/graph/synchronization.py#L424)、
[source_pipeline_costs.py:495](../../src/tilesight_for_tilelang/model/backends/tilesight/source_pipeline_costs.py#L495)。

`no_implicit_async_commit_wait=1` 使普通 `tl.tileop.copy` 获得 `requested_transport="cp_async"`，并直接变为 `cp_async_issue`。
候选动作的 requested completion 也变为 issue；显式 commit/wait 为它创建真实 completion 约束。
新增成本路由允许这种 full CTA 图绕开周期折叠而进入 finite 官方成本，只要求当前模型自己构造的同步和访问证明完整，没有 actual transport 证据门槛。
因此此问题已在旧实现路径中，不只是 future supplement 待补特性。

固定 TileLang 有明确相反路径：`src/cuda/op/copy_analysis.cc:353` 先检查能力与相同 dtype；
`src/cuda/op/copy.cc:788` 才做 injector，`:799-803` 在 managed 请求没有 eligible store 时返回同步 `lowered_loop`。
`src/cuda/transform/ptx_async_copy_injector.cc:353` 起检查线性地址、lane 一致性及合法访问字节宽度。
标记存在本身不能证明 actual cp.async；编译失败也不能当作已经成立的 async 协议。

本轮已复现：32 线程搬 32 个 float16 元素，随后 commit、wait(0)、CTA barrier、消费；对照换为 float32。
float16 实际 after-LowerTileOp 为普通 `S[tx] = X[tx]`，没有 `tl.ptx_cp_async`；float32 对照有一个真实 `tl.ptx_cp_async` 静态节点。
两例模型均为 `cp_async_issue`，semantic、sync、data proof 和官方 IR lowering 都为 complete。
该结果直接证明当前 data proof 不能识别由自身错误 async 假设构造的图。
已保存 Mamba 同组同步/异步混合证据也说明不能从 commit 或 annotation 反推所有 store 都异步。
本轮不把尚未支持的 parallel BufferStore 归属单独列为实现错误：它目前明确拒绝，没有伪造传输以通过。

修复方向是将请求和可进入协议/成本的实际完成语义分开；没有充分证据时保持 unknown/unsupported，或仅接受已经证明的受限合同。
普通 managed copy 和未来 parallel store 路径应共享这一原则。注释“models the IR async intent”不能替代执行路径的边界。

测试缺口：`test_complete_managed_copy_is_consumed_by_official_cost_path` 证明能产生成本，恰好没有核对该 copy 的实际 lowering；没有同步 fallback、编译失败、同组纯同步/异步来源分开的反例。

## 其余检查：已成立的局部规则和明确限制

- `CopyGroups.wait` 按提交组取较旧组，空 commit 保留 ordinal；wait 不提交 uncommitted copy，publish 不清 pending/uncommitted。未发现这些局部规则的计数错误。
- `check_accesses` 同时检查未提交、pending、completed-unpublished 目的范围；地址范围复用现有矩形图像证明。不同 buffer 或不相交槽不会仅因在途而串行，重叠范围会明确拒绝。
- `pipeline.py:69` 使 cp_async_issue 拥有一次工作量；commit 是控制/arrival，wait entry/release 和 generation 不拥有工作量。TMA bundled arrival 仍附在原 copy action，没有额外复制工作节点。多 leader 实际 multiplicity 的缺口属于 P1-1。
- CopyGroups 的 publish 清空只证明已完成复制的发布，不证明 consumer 已退出复用槽。后续成本确实调用 `prove_source_pipeline_data` 检查访问冲突；本轮未完成能够证明该下游误接受的独立反例，不额外声称已有一项 consumer-reuse P1，也不把 rotating-slot 的同步测试提升为完整跨线程复用证明。
- `periodic_pipeline.py:39` 新增 mbarrier waiter 轴；`:74` 使用参与该 completion→wait stream 的实际 slot 建 ordinal。offset 一致性和全轴覆盖证明仍在，非连续槽没有被直接当连续地址。没有发现新的错误 complete。最终 fold 的 period 仍来自 allocation extent（`:143`），大 allocation/少量活跃槽可能保守拒绝；新测试只验证 `_align_coordinates`，不构成整个 fold/成本通过证明。
- 分区 managed copy、混合隐式/显式 copy 协议、无法证明的稀疏访问目前明确 incomplete/unsupported；缺少 `shared.dyn` 泛化、空 commit 但无任何 managed source 的拒绝也是受限能力。本轮不要求以支持这些新范围作为本轮修复验收条件。

## 实验工具与错误边界

`scan_middle_ir.py` 捕获实际 IR 对象的 JSON；在 LowerTileOp 前主动异常停止。只有捕获恰一份 checkpoint 才接受包装异常；不凭“lowering 抛过异常”构造空 IR。
之后从 JSON 恢复、归一化 thread_extent，再交给现有模型，未把后续 CUDA/PTX 文本作为模型入口。
多 PrimFunc 明确拒绝。逐例异常写 failed，父进程覆盖 timeout/process_failed，batch summary 保留分母；没有发现这些已实现路径把异常吞成 complete。

scan 的 manifest 保存 TileOps snapshot、模型文件 SHA 和环境路径，但没有自动保存实际 TileLang/TVM 二进制及 TileSight 文件内容身份。
README 的“上游版本”不能解读为这三者都已自动核验；复现现有结果仍依赖额外的固定环境记录。
这是实验取证的来源完整性限制，本轮未据此发现被误计的成功案例，故不增加产品 P1/P2 阻断项。

`probe_middle_ir_origins.py` 保存实际库身份、配置和 pass 记录，异常分别为 lowering_error/probe_error，失败返回非零；`stage_a_pass` 固定为 false，模型消费固定为 false。
它确有已披露的限制：只比较捕获到的 label、`map_free_vars=True` 较宽、live snapshot 没有深拷贝布局对象、`lost_origins` 未作为全部标记存活门槛。
其成功状态也明确称 candidate/mapping_not_yet_proved，并未宣称 Stage A PASS。
已有 r2 的 pre-insertion mismatch 是明确失败并停止；不把“尚未成为正式验收器”重复列为旧产品阻断问题，也不能以后直接用它的进程成功代表 Stage A 通过。

## 验证范围及交接

主 session 已在 183 统一运行仓库外 `audit_async_contracts.py` 的 TMA leader32/64 和 managed float16/float32 四个小例；本审阅随后独立读取本地回传结果和实际 IR。
输出独立保存 source、semantic arguments、sync action/generation、data proof，以及实际 after-LowerTileOp 调用与 elect 参数；只做 IR lowering。

| 测例 | semantic / sync / data / lowering | 模型动作 | 实际 after-LowerTileOp |
|---|---|---|---|
| tma-leader32 | 全 complete | TMA arrival=1 | elect32；expect_tx + tma_load；B arrival=0 |
| tma-leader64 | 全 complete | TMA arrival=1 | elect64；expect_tx + tma_load；B arrival=0 |
| managed-float16 | 全 complete | cp_async_issue | 普通 shared store，cp_async 静态节点=0 |
| managed-float32 | 全 complete | cp_async_issue | cp_async 静态节点=1 |

证据根目录为仓库旁 `gemm-lowering-inspection-20260921/`：

- `audit_async_contracts.py`：本轮最小反例脚本。
- `audit-async-contracts-r1.json`：四例完整结果。
- `audit-async-contracts-r1/tma-leader32/after-LowerTileOp-1.tir:26`、`device.tir:20`：actual producer 和缺失的 B arrival。
- `audit-async-contracts-r1/tma-leader64/after-LowerTileOp-1.tir:26`：scope64 对照。
- `audit-async-contracts-r1/managed-float16/after-LowerTileOp-1.tir:25`：普通 BufferStore。
- `audit-async-contracts-r1/managed-float32/after-LowerTileOp-1.tir:25`：实际 cp_async。

这里计数的是实际 IR 静态节点；没有将其称为测量到的硬件指令次数，没有测量或声明 latency 变化。

没有独立确定的其他 P2。两个 P1 都针对当前已实现接受路径；应先形成接受合同修正方案，经独立审阅后实施并补相应负例，再独立复审。
本报告不认证完整实验分支通过；其他 actor/value/shuffle/work 增量见同轮独立报告。
