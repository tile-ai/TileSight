# 中间 IR 编译同步方案独立设计审阅

日期：2026-09-21。审阅对象：`middle-ir-compiled-sync-plan-20260921-cn.md` v0.2（已复审）。

结论：**DESIGN PASS，仅允许 Stage A 关联可行性实验。**

这允许编写和运行独立 probe、记录编译身份、验证标记透明性及逐项来源关联；当前不允许正式合同接线、事件图回填或改变成本结果。B/C 必须以 Stage A 的实际通过证据为前提，仅限 A 证明的子范围。v0.1 的三项澄清已在 v0.2 落实，没有阻止 A 开始的未决设计项。本结论不证明 metadata 已能穿过 lowering，不是 CODE PASS，也不认证任何新增 latency。

本次完整阅读计划及 `docs/validation/middle-ir-sync-evidence-review-20260921-cn.md`，并核对本仓库的 `model/semantics/extract.py`、`model/graph/synchronization.py`、`model/graph/copy_groups.py`、`tests/test_managed_copy_groups.py`，以及旁目录 TileLang 的 `tilelang/cuda/pipeline.py`、`src/cuda/op/copy.cc` 和 Mamba 的真实 `after-LowerTileOp-1.tir`。仅新增本审阅文档；未改产品代码、测试、kernel 或配置，未运行编译、GPU、全仓扫描，未 commit。

## 通过的设计边界

计划采取的方向是系统性的：中间 IR 保有逻辑工作量与地址的唯一所有权，后续编译证据只提供实际搬运方式和同步关系。既不复制 ThreadSync 插入规则，也不以实际指令数量重新计费。

第 5 节要求同次 lowering 的来源关联、未标记/标记编译结果的结构等价性、最终 device IR 确认、克隆坐标解释及丢失/歧义拒绝；第 7 节明确 A 不通过就停止 B/C。把 metadata / AttrStmt 作为实验候选合理，不应要求实验开始前已经证明其可行。若标记妨碍 vectorize、storage rewrite、同步插入或后续结构变化，就应报告失败，不能降低等价比较标准。

计划分别处理 wait 完成、线程发布、旧消费者完成后的复用；支持 shared/shared.dyn 时保留参与域；不把 GLA 的 128 线程同步扩大为完整 CTA；保留具名 barrier 的作用范围、计数和 generation；保留 Mamba 同一提交区中不同 origin 的普通/异步访问；同一 origin 无法分解则拒绝。这些边界与现状证据一致。空 commit 不得虚构 copy，禁用 ThreadSync 不得只凭 pass 回调判成功，也已写明。

## v0.1 意见与 v0.2 复审

以下保留首次审阅的具体问题；已完整复读 v0.2，三项均关闭为设计已规定、等待实施取证。

1. **把旧模式假定与新模式实际搬运方式的选择点写清。** `extract.py` 当前对 managed flag 直接设置 `transport="cp_async"`，`synchronization.py` 随后把 managed 集合改为 `cp_async_issue`。仅列出修改 catalog 还不足以证明新模式不会沿用该路径。计划应明确：源模式可保留既有估测行为，但证据等级是 request/assumption；新 compiled 模式必须在协议构造前消费已校验的实际 transport，ordinary 不入异步组，mixed/unresolved 按既定范围拒绝，缺补充不得走旧判定。将 `extract.py` 或其明确的 transport 合并边界列入接线职责，并验证两种模式不会互相冒用证明。Stage A 不必改旧模式产品行为。

2. **补一个真实 managed T.copy 同步 fallback 对照。** TileLang `copy.cc` 的 `LowerCPAsync` 明确在 injector 没改写 eligible store 且 `no_implicit_commit_wait` 为真时返回普通 `lowered_loop`。已核对的 Mamba/Conv2D 普通存储主要证明 parallel 路径；已有 `test_managed_copy_groups.py` 直接建源图，不证明该 fallback。应在 A 用固定编译器构造并确认这一分支，B/C 验证 ordinary 工作量仍由源操作拥有、无异步 completion、保留的空 commit/wait 不造成假 copy。不要用关闭自动 async 代替此反例，因为 managed 显式语义并不因此自动关闭；也不要把 dtype/目标能力的编译拒绝冒充 injector fallback。若暂时无法获得该输入，明确标此分支未验证并限制支持范围即可，不要求无限寻找。

3. **把 A 的通过范围与 B/C 的许可范围一一对应。** 当前表格要求 BMM 所有相关发布/复用同步定位，而其他三例只要求完成等价性与关联清单。应明确输出每例及每种结构的 pass/unsupported/error、实际 transport 与同步关联覆盖、获准继续的子范围。BMM 通过只能解锁其已证明范围的 B/C1；GLA/Mamba/Conv2D 仅有清单或未解析项，不能自动解锁相关 C2 接线。若 A 发现新的关联机制需要，先修设计并复审；已批准方法内的明确拒绝范围不必重新扩成一般编译器项目。

v0.2 第 6 节已列出 `extract.py` 接线责任，并明确新模式在协议构造之前采用实际转换证据，禁止先按旧假定建事件再改标签；原 source-only 行为只代表请求/建模假设。第 7 节新增官方 lowering 的真实 managed fallback 小例，并将 A 的通过范围与后续子范围绑定，BMM 通过不能自动许可 C2。三项修订满足要求，无需再为这些已明确的设计点追加一轮计划。

A 若失败或出现等价性差异，就停在实验结果；A 若通过，可按计划内已证明的子范围进入相应 B/C，不能把本次 DESIGN PASS 本身用作 A 已通过的证据。关联机制或接线边界发生实质变化时再修订和复审。

## 测试充分性与去重

v0.2 已补上 managed fallback，计划中的真实四例、四个旧回归例与小型反例足以作为本轮受限能力的验证起点。真实例验证编译关联适用性，小型反例验证错误不会被接成完整图；这两层不能互相代替。

已有 CopyGroups 测试已经覆盖多 copy/组、wait(N)、未提交请求、空组序号和访问提前发生。复用这些测试，只在实际 transport 接线、partial domain 和新增同步事件使行为变化处补验证；不需要另建一套同义协议测试。对复制 origin 的小型例应同时有重复相同操作、分支或展开，以实际检查唯一关联；主体/补充身份错配、捕获失败及显式同步去重已有验收条目，实施时落实即可。

无需在 A 实现通用 partial actor、一般地址反推、任意版本支持或混合来源工作量拆分。中央合同在 A 后收敛、不修改上游编译器、不先接成本，以及只在 D 审阅后进行一次固定 272 项扫描，均是合理范围。对昂贵扫描和已有局部测试的去重安排可接受。

## Stage A 首个 BMM probe 停止判断复核

2026-09-21，只读检查 `tools/probe_middle_ir_origins.py` 及旁目录证据 `origin-probe-bmm-r1.json`、`origin-probe-bmm-r2.json`，未运行新实验。

结论：**维持 Stage A 未通过，不能进入 B/C；r2 的停止分类正确。** 两个 fresh builder 均完成，源 IR/有效配置相等，20 个 origin ID 在最终 device IR 中均保留；ThreadSync 前后及最终 host/device 剥除自有标记后结构比较为真。但标记插入前的 `before-LowerTileOp-1` 已比较失败，首个差异位于 `layout_map[a_smem]`；`after-LowerTileOp-1` 的首个差异位于 `layout_map[c_local]`。因此 r1 的 `marker_changes_ir` 不能用作“标记造成变化”的因果证据，r2 改为 `pre_insertion_comparison_unresolved` 是合理纠正，并未降低通过标准。布局差异的根因仍未确定。

未见本 probe 删除 layout 或仅按节点数量判等；保留标记、最终 IR 判等也没有被当成同步落点或实际 transport 归属证明。两个比较边界需在未来任何通过判定前明确：`map_free_vars=True` 允许的映射比计划所写“绑定变量 alpha-renaming”更宽，不能不加说明地作为自由变量/资源身份一致性的证明；当前比较集合来自已捕获 labels，尚无固定必需检查点及 pass 序列的完整性门槛。当前 `stage_a_pass` 始终保持 false，故这两点没有造成此次误报通过，不要求现在继续修 probe 或深挖布局。

下一步若修改布局比较、变量映射或检查点验收合同，应先写明具体方案再审阅；本次复核没有批准跳过失败检查点、删 layout 或正式产品接线。
