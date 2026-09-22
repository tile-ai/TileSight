# GEMM 周期 proof 聚合：独立设计审阅

日期：2026-09-22。审阅者：`/root/identity_test_fixture`。

当前结论：**限定 DESIGN PASS（R1 定案补充已关闭首轮阻断）**。仅授权计划前部 R1 明确收窄的范围，不授权下文原版中已被覆盖的 actor 推断/if-else-sibling 一致性重构。尚无实现 CODE PASS。

审阅输入：`gemm-periodic-grouping-repair-plan-20260922-cn.md` 与 `gemm-overestimate-diagnosis-20260922-cn.md`；只读核查冻结 clone 的 `partition.py`、`periodic_projector.py`、`resolve.py`、`synchronization.py`、后端 `periodic.py`/`native.py` 及保存的 `current-partitions.json`。未修改产品，未采集硬件。

## 首轮结论：暂不批准实施，需闭合一个授权接线阻断

诊断成立：4+5 份 selector proof 对应两个真实 loop；现有 unique-loop 数与 proof 数比较阻止联合，而 fallback 每 loop 只取首份 evidence。按真实 loop/actor 聚合所有成员、保留完整循环内容，是正确修复方向。不能只去重或以 latency 降低验收。

### R1：不能假设既有 finite 同步门一定验证本例

计划 D 称 source 只发出联合候选，后续 finite synchronization 是最终授权门。然而冻结实现并非所有路径都如此：

- 后端 `periodic.py` 的 `schedule_source_dag` 在 active transfer 或 `existing_periodic_async_coverage(...)` 返回非空时，才进入 `bind_official_pipeline_costs`。
- `synchronization.py::existing_periodic_async_coverage` 的普通分支返回的是**不在现有注解循环中的** async/synchronization source IDs，不是完整协议证明。
- 本 GEMM 的 async 全被联合注解覆盖、且没有 active transfer 时，可以走旧 static 周期路线；`native.py` 相应路径校验 context 和 phase coverage，并未因此运行完整 barrier/slot/generation 验证。

因此，仅用源结构发候选，再声称现有 finite 门必然阻止错联合，尚不成立。实施前须选定一种可接线的小方案：明确限定的 source 协议结构正面证明（列出检查的记录/身份/顺序以及输出拒绝位置），或列出确实触发的最小后置同步验证入口、输入和身份核验。不得在 projector 内递归构建自身 graph，也不要求因此重写整个流水后端。

### 建议收窄非必要范围

当前保存件已正确识别 producer/consumer 两个 actor，共同来自 `control:0000`。本轮可保留 actor 推断原样，仅处理已有同 control、已证明互斥双 actor 的 loop/proof 聚合。if/else 与 sibling 交换筛选统一、跨独立 guard 寻找新伙伴，建议拆后续独立变更，不把它们设为本例修复先决条件。

### 实施合同必须保留的最小细节

- group 键使用实际 actor/loop identity；`periodic_region_id` 必须对应该 loop。candidate axis、carry、规范化 modulo 和 candidate counts 都要一致，不借变量显示名碰巧相同来配对。
- state 正证需要唯一实际初始化及其支配关系；统计所有该 state 的写入，而非 `set(steps)=={1}`。只接受本轮范围内无条件单次尾部更新，全部 selector 位于更新前，条件/多次/中间更新拒绝。不同初始值即使产生相同 candidate 总计数也不能推导同轮 slot 对应。
- 出现冲突 proof 或相关状态证明失败时，明确进入 unresolved/拒绝路径；不能在 `prove_parameterized_selectors` 静默漏掉失败片段，剩余 proof 又获得 complete。需说明错误从哪里传到 assessment。
- 保留所有成员 evidence 与完整 loop 中的普通操作、同步和更新；Work owner 不变。跨 loop 注解的 scope 不能包含未参与的第三循环。

上述边界不要求通用 SSA、任意递推或新 actor 系统。待计划说明 R1 的具体执行门及收窄范围后复审；尚未授权实现，尚无 CODE 结论。

## R1 复审：通过

已完整复核计划新增“审阅修订 R1”及“R1 接线定案补充”。原文承认旧 static 路线缺少 finite 门，现改为两个公开消费入口的明确后置授权，关闭了首轮阻断：

1. `schedule_source_dag` 与 native 入口均在 device 校验后、官方成本和 static 路线选择前执行同一有限授权 helper；native 外传 periodic projection 也不能跳过当前 source/graph/context 核验。失败返回各自 unsupported，不暗中回到 async 串行 complete。
2. 复用同步展开、事件阶段投影、完整 coverage、数据证明四个已有组件；memory 发布与读版本不是靠名字或 `sync.complete` 猜测。实施者的只读可行性实验已取得这些完整结果（含 capture 总 8.16 秒）；本 reviewer 未重复远端探针，不将此视为修改后验收。
3. 窄授权再核实际 actor/source fact/真实 loop 坐标的同轮发布、跨 stages 复用以及合法 bootstrap。candidate axis 仅表示槽选择，不改通用 fold、不把其拒绝转换为成功；尾部只要求真实存在的后继约束，不虚造释放。
4. 候选范围收窄为已有同一 thread if/else control 的双 actor、每方一个真实周期 loop。保持 actor 推断与同步解释器不变；同 loop 聚合保存全体成员，selector assessment 将失败成员的 loop/control/reason 显式带入 unresolved。

实施时 context 身份应直接沿用现有包含 parameters、scalar values、buffer shape overrides 的定义，不另缩减字段；本次不引入全局缓存或新证明框架。完整有限证据与输出静态约束的对应检查是新门的职责，不能只用“有限程序合法”代替“生成 DAG 保留这些约束”。计划已经要求失败即停，代码审阅将核这部分与反例。

准许据此开始有界实现。完成后仍需独立代码审阅，以及合并/拆分 guard 等价性、状态中途更新/重复更新拒绝、缺同步/错误 slot/旧 projection 拒绝、GEMM 原 Work/Timing 不变和四 example 回归。2671.962441 微秒只是诊断核对预期，不是可用于删边/调成本的目标值。
