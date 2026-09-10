# 第 2 步同步与异步完成关系：独立设计审阅

日期：2026-09-10。独立 session：`review_gqa_stage2_sync`。

## 结论

**DESIGN PASS：v0.2 已补齐两项接口合同，可进入第 2 步实现。**

本结论是设计通过，不是实现 CODE PASS 或完整流水时间验收。
首轮两项阻断及修订要求保留如下，v0.2 定向复审结果见文末。
无需新增成本模型、专用 Attention DAG，或提前完成第 3 步后端投影。

## 审阅依据与限制

完整阅读本步设计、总体流水计划和第 1 步独立代码审阅；核对真实 TIR、绑定 Work bundle，
以及 `semantic_extractor.py`、`vnext_schema.py`、`branch_partition.py`、
`dependency_projector.py` 和官方 TileSight 事件/依赖 lowering 的相关代码。
只做只读检查，未改产品实现、运行全仓测试或 GPU 计时，未读取任何内核生成 CUDA、PTX、SASS 或二进制。

固定输入仍为 TileOps `7435f7411ec797075a9f08c3b6d08f41feb01071`，
B=1、Hq=16、Hkv=4、D=64、FP16、Sq=Sk=8192、noncausal、softcap=0。
独立检查官方 TileSight HEAD 为 `48e4158459bee5df830ae4ab7dda541edaa3dc4d`。

- `stage1-final-capture/kernel.tir.txt` SHA-256：
  `b7c85cfba657ae579fec78807b59d62c786b46835298cfc9351acc8f64ed2474`。
- `stage1-final-work/bundle.json` SHA-256：
  `1a6daa2af1bde8bd3f69e6ad7b9264609891897b33069685a2c3c4eaafaee6a8`；
  只读 JSON 检查仍为 172 phases / 521 dependencies。本次不重复宣称执行了 strict decode。

## 首轮阻断 1（v0.2 已解决）：事件端点、代次汇合和参与合同

草案的 `CompletionConstraint.source_endpoint` 只有 `issue / completion`，
但 `target_endpoint` 有 `release`。因此等待解除虽然能成为目标，却不能成为后续操作的前驱。
若实现时偷偷把 release 当 issue，会把等待到达与等待解除合并；若当 completion，
必须明确这就是 wait 的零工作完成事件，不能依赖实现者猜测。

同时，草案允许零成本 join，却没有说明 join 的身份、输入和代次存放在哪里。
当前 `SyncAction` 只有原始 operation/control 的引用；单独的 pairwise constraint 也未说明
同一等待收到多个输入时采用 AND 汇合，还是多个候选配对。真实 TIR 的 Q ready 同时关联两次 TMA，
而 K/V free 每一代都要收齐两组 consumer 的 128+128 到达；这是首例必需信息。

最小修订：

1. 定义事件引用的身份和合法端点。允许 `release` 作源端，或明确 wait/join 的
   `completion == release`；统一规定 wait 的到达/进入与解除是不同端点。
   同一 actor 后续 issue 依赖 wait release，不能只依赖 wait entry。
2. 用一个小型代次/汇合记录，或明确等价的现有字段编码，保存
   `(CTA 身份, barrier 身份, slot, generation)`、输入 arrive 事件、所关联的异步 completion、
   需要解除的 wait 事件及证据。输入为 AND 条件；未收齐不生成已满足 release。
   所有引用都必须能回到原始 fact 与迭代坐标，零工作汇合点无独立数据工作量。
3. 初始化 `expected_arrivals` 与每次调用贡献的人数分开。保存或可追溯实际线程集合，
   `participant_count` 是集合/原语合同的结果，不能把 named barrier 参数 256 当作每组贡献 256。
   对应同一代的两组集合及各自到达事件，不能用“出现两条到达”代替人数证明。
4. named barrier 的身份是同一 CTA 内的 ID；要求人数是该身份的合同，
   不能用 `(ID, count)` 生成两个互不相关的 barrier 来吞掉人数冲突。
   与 mbarrier 一样保留代次、局部顺序和 bootstrap 来源。

上述记录不要求按本审阅建议的类名实现，也不要求第 2 步建立新的可执行 DAG。
关键是下游无需重新猜测代次、释放者和解除语义。

## 首轮阻断 2（v0.2 已解决）：同步计划的统一消费合同

仅写“第 3 步与数据需求一起投影”还不足以约束实现。现有
`dependency_projector.py` 的跨 actor 共享访问分支会产生静态 RAW 候选；
`paired_control_ids` 的路径又使用词法区域先后决定边方向。
这些边没有 issue/completion 端点，也没有当前异步代次。把旧 521 条边原样保留，
再并入新同步边，不能自然得到正确的动态流水 DAG。

最小修订：

- `SourceSynchronizationPlan` 明确绑定产生它的 semantic/bound schedule 身份或 digest，
  使用当前 fact、phase、actor、region 与 loop 坐标；不能成为按名称重新提取的第二份操作列表。
- 第 2 步保留 actor 局部的完整推进关系：异步 issue 后可继续；同步操作的完成后可继续；
  wait release 后可继续。无数据交换的 named barrier 交接也不能被访问分析删去。
- 第 3 步正式投影入口消费这个计划和已有访问/状态事实。旧静态依赖是待解释的需求与证据，
  不能无条件与新约束取并集；涉及异步的 RAW/WAR/WAW 需在有证据的动态实例及端点上落实。
  旧 `paired_control_ids` 路径不能再为本计划已解析的跨 actor 同步另按源码顺序生成一套边。
- 第 2 步可以尚未接入完整时间入口，但输出必须明确同步解释覆盖状态、未解析原因和
  下游尚未投影状态。序列化结果应足以供第 3 步直接消费，不靠导出报告或临时 GQA 修补。

这只是确定消费者和语义所有权；第 3 步仍负责共同周期轴、iteration distance、有限首尾和
TileSight phase/token 的具体展开。第 2 步不必提前实现这些后端工作。

## 已成立的设计方向

真实 TIR 中 producer 是 `tx in [256,288)`，两组 consumer 分别是 `[0,128)` 和 `[128,256)`。
384 是 CTA 线程总量，不能直接作为这三种调用的参与人数；第 0 步已有有界集合证明可复用。
`set_max_nreg` 的较宽分支也不能被误当作 producer barrier 的线程域。

TIR 的 barrier 初始化确为 Q ready `[32]`、K/V ready 各 `[32,32]`、K/V free 各 `[256,256]`。
两次 Q TMA 使用同一个 ready barrier，两片 Q 供不同行 consumer 使用；
K/V 的 `%2` 索引与 free/ready 生命周期才提供环形槽位证据。
草案已经正确拒绝把 buffer 第一维统一当 pipeline stages。

TMA 的 barrier annotation 可用
`PrimitiveArgument(name="completion_barrier", role="synchronization",
semantic_fact_ids=(barrier_buffer_id,), value_expr_ids=(slot_index_expr_id,))`
表达，合同明确 buffer 与 slot 的位置关系并保留 annotation occurrence 来源。
这是 barrier handle selection，不必新增数据 load；索引继续用正式 expression。
若现有抽取路径产生 metadata access，应有唯一 owner 和非数据服务 disposition，
不能使 TMA 的源/目标读写字节增加 8 bytes。此表示比把 barrier 并入 copy 数据 operands 更直接，
无需新增专用工作量类型。

TIR 中 consumer 1 的起始 `named_barrier_arrive(1,256)` 解开 consumer 0 的第一次
`sync_threads(1,256)`；后续 ID 1/2 交接在 WGMMA wait 之前发生。
这证明交接不能默认等待异步计算完成，也不能删除启动事件后自由选择循环相位。

官方 `tilesight_new_api/ir.py` 有 phase 的 start/done 事件；
`lowering.py:_DependencyCollector.add` 支持来源 start/done，目标必须是 start。
它把源事件偏移折成 backend `min_delay`，所以草案的发起顺序和完成可用关系有可行落点。
wait/join release 可以在第 3 步映射为零工作 phase 的 start；应保留原始 release 来源。
前端 `Dependency` 本身使用事件和 lag，`min_delay` 是后端依赖字段，文档宜明确两层名称。

WGMMA 提交组原先是待核实事实。主线审阅期间报告已查固定版本库源码：
`language/gemm_op.py` 的显式调用令 `wg_wait=-1`；
`cuda/intrinsics/macro/wgmma_macro_generator.py` 的 SS/RS helper 在 tile 内循环之后各提交一次，
只有 `wg_wait>=0` 才执行 wait；`wait_wgmma(n)` 对应库的 `warpgroup_wait<n>`。
这支持“一个显式 tile-op 对应一个提交组”的版本化合同，
但该远程库源码检查由主线执行，本审阅未独立读取远程文件。
正式设计应将文件、版本和对应调用路径列为证据，不再保留一面说待核实、一面按组配对的状态。

## 本步实现验收的最小补充

保留原计划门槛，并把以下关系列为有端点、参与集和代次的可核对例子：

- Q ready：两次 TMA completion 加真实到达贡献全部具备后才解除两组等待。
- free：首次反相等待来自初始化 bootstrap；槽位再次使用须等待两组 consumer 的释放。
  缺任一释放时对应覆盖不得启用。
- WGMMA：一次 QK 提交后的一侧 named arrive 不等待 QK completion；
  两组提交后的 wait(1) 只要求较早组完成，wait(0) 约束剩余组；
  后续读写与 free arrive 必须连接相应 wait release。
- 代次：覆盖 0→1→0 槽位复用与 parity 翻转；已有“同 parity 不同代次”反例应确实验证
  同一槽位的隔代事件不会错配。有限前缀截断不应凭空生成原 IR 不存在的收尾 release。
- 对绑定后执行次数为零的尾循环保留事实覆盖去向，但不实例化到达、等待或工作量。

有限展开是本步语义检验；不能依靠一种跨 actor 执行顺序让计数刚好闭合。
不要求穷举所有调度、加入指令成本、跨 CTA barrier 或动态不规则任务图。

## v0.2 定向复审

完整复读 v0.2 设计，审阅时 SHA-256：
`c8a9ab247059d8e049b1e75eaf5cba54ad19cd77d6cd511e32a9fba2d3cd7588`。
并独立读取已保存的 `stage2-source-contracts/gemm_op.py` 与
`wgmma_macro_generator.py` 对应 API/helper/commit/wait 代码，及 `copy_op.py` 的 TMA 接口合同。
这些是库源码快照，不是内核编译产物；本次未执行远程版本取证或性能测试。

| 首轮问题 | v0.2 处理与复审结论 |
|---|---|
| wait 解除无法作源端 | 所有约束引用 `PipelineEvent`；wait_entry/release 分离，release 可作后续 issue 前驱。已闭合。 |
| 多释放者与代次不可寻址 | `BarrierGeneration` 保存 CTA、身份、slot、generation、到达事件、参与域、异步完成及 release，明确 AND 与 bootstrap。已闭合。 |
| 要求人数与贡献人数混同 | `ActorThreadDomain` 和 contribution_count 独立于 expected_arrivals；named barrier 按 CTA+ID 定义，count 冲突报告。已闭合。 |
| 第二份同步图与旧边重叠 | 正式 builder 绑定 semantic/schedule digest，完整保存 actor 局部推进；第 3 步正式消费，旧异步静态边逐项 disposition，不取并集、不复走旧 paired 路径。已闭合。 |
| 未接线却返回完整时间 | synchronization/backend projection 状态分离，显式异步投影 pending 时正式完整时间入口拒绝。已闭合。 |
| WGMMA 提交组待核实 | 保存库源码支持显式 `wg_wait=-1`，SS/RS helper 每次 tile 调用在内部循环后提交一次；该固定版本的一调用一组合同已具证据。 |

TMA completion_barrier 已改为 buffer+slot 的同步元数据参数，保留来源且不新增数据字节。
原语协议归入现有统一原语表，符合通用实现范围。有限展开明确时间轴与空间轴区别，
保留零轮事实去向但不制造执行事件，也不制造前缀收尾 release；原计划所需定向反例足够。

因此 SourceSynchronizationPlan 是统一源事实的派生同步解释，接口足以成为下一步通用 TileSight DAG 的输入；
当前没有剩余设计阻断。实现时依旧需要落实 canonical ID、字段类型与 strict codec 校验，
这些属于本方案正常实现及代码审阅，不需再开设计阶段或扩张任务。

一项非阻断文案建议：named barrier 规则段仍写“ID 与要求到达人数确定 barrier”，
可统一改成“ID 确定身份，要求人数约束该身份”，与前文明确合同保持措辞一致。
审阅以 v0.2 已明确的 CTA+ID 身份和 count 冲突错误合同为准，不将旧措辞解释成新身份规则。

实现后仍按计划独立检查 codec、定向反例、真实 TIR 台账和必要回归。

复审后主线补充指出：冻结 GEMM 也包含显式 TMA/WGMMA，已有通过验收的 periodic 投影。
同意保留该类既有路径，前提按结构和来源判断：当前输入 digest 匹配，正式投影覆盖涉及的
显式操作及同步/复用控制，且没有新增未解析同步。仅 `periodic status=complete`、存在循环
或已知迭代次数不足以放行。其他显式异步输入继续报告 `async_projection_pending`，
不能从 `not_applicable` 回落为串行完整时间。该过渡规则不按 GEMM 名字豁免，也不增加用户模式；
主线应将此纳入实现合同，避免将 v0.2 的 pending 门槛误实现成“见到显式 async 一律拒绝”。
