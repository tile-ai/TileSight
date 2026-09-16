# 源层依赖与控制补齐

基线：`92c5724`。仅使用 Python / 高层 TIR；不修改 TileSight、成本、定标或 occupancy，不按 kernel 名称选择规则。

## 顺序与审阅

每步先由独立审阅者审阅方案，通过后实施；针对性验证后再次独立审阅，通过才进入下一步。完成全部步骤后统一回归，不重复全仓扫描。未覆盖的后续阻塞如实记录。

| 步骤 | 真实例子 | 目标 | 验证 |
|---|---|---|---|
| A | Shared Expert gate-up / down | 区分 actor 范围与同步操作实际参与范围 | 子集到达、嵌套分支、计数及序列化合同；真实 TIR 重放 |
| B | MLA / DSA WS Decode | 解释 cp.async 到 mbarrier 的完成关系，核对共享内存别名复用依赖 | 先核实上游协议；异步完成与访问顺序合同；真实重放 |
| C | Persistent GQA | 核对 named barrier 初始通知与后续轮次配对 | 精简协议复现、初始化/排空验证；真实重放 |

B / C 的具体修法不能由错误消息预设；进入各步时补齐证据和设计并独立审阅。

## A：操作参与范围

问题：`if tx % 32 == 0: mbarrier_arrive(...)` 每个 128 线程 actor 只有 4 个线程参与。现有 walker 拒绝非一致分支，后续 barrier 计数也只认识整个 actor，不能仅删除检查。

设计：

1. ActorThreadDomain 保持原定义。SyncAction 增加实际参与线程坐标，坐标轴沿用其 actor。旧记录缺字段时表示整个 actor；新生产记录显式写入参与集合。
2. walker 对绑定线程轴的确定谓词，在当前参与集合上求值，递归传递 true / false 子集；不更名 actor，不按 warp / kernel 类别匹配。不能求值仍保留明确失败。
3. 到达贡献与重叠验证使用 action 子集，不再使用整个 actor。生成记录仍引用 actor 用于来源追踪，真实贡献从 arrival event 找回 action。验证器检查参与集合属于 actor、无重复、到达贡献吻合和生成 AND join。
4. actor 顺序改为参与线程集合上的前沿：操作仅依赖其参与线程之前的前沿，分支汇合后的全组操作依赖所有相关前沿。此处只有事件依赖，没有逐线程成本。
5. A 首轮仅允许子集的无状态 `mbarrier_arrive` 通知。子集 `named_arrive` 暂不支持：named barrier 的 warp 到达规则不能用 scalar mbarrier 的 lane 人数代替。子集工作操作（即使无状态）、部分线程修改私有控制状态、子集异步组提交/等待、子集 storage_sync 均明确不支持。原因是现有 data / cost 投影仍以 actor 范围查询，不能假装已支持任意子集 workload。异步组仍是 actor 级，不悄悄将其扩展为 per-thread cost。
6. slot / parity / expected 等同步参数必须在 action 参与集合内一致；否则不能把多个不同 barrier 合成一个 action。
7. 到达轮次按 `(barrier, slot, participating thread)` 的调用次数推进。同一个 actor 的 if / else 不相交子集分别到达同一个 barrier 时，应贡献同一 generation，而不是因为调用两次就产生两代。单个 action 的参与线程若已处在不同代，明确拒绝合并；不凭单个代表线程选择代数。

测试包含：4+4=8；嵌套与互斥子集；重叠/错误计数拒绝；子集操作不强加互斥分支顺序、汇合后顺序完整；旧记录读取、新记录 round-trip；部分状态或集体操作明确拒绝。

真实 A 验证至少证明 nonuniform_actor_branch 被消除、两个 consumer 的 empty barrier 每组贡献 4，不能把后续 cost / memory 问题误报为本步未解决或声称全部闭环。

## 统一回归

同步、有限状态、有限流水投影和成本接口合同；GEMM / GQA / Sum / GELU 与上轮相同测例和输入对照。既有七例结果位于 `scalar-identity-results-20260916`，只读保留。各步实施与 review 状态追加到本文，最终另出验证记录。

## B：已审方案——异步复制通知与真实访问顺序

已核对固定 TileLang 的 `language/builtin.py`：`cp_async_barrier_noinc` 明确表示 `cp.async.mbarrier.arrive.noinc`。其含义是此前本线程的 cp.async 完成后异步到达 barrier，`.noinc` 要求这一次到达已经计入初始化人数。它不是普通同步通知，不能只增加 128 个到达者而遗漏 copy 完成依赖。语义依据：[NVIDIA PTX 文档](https://docs.nvidia.com/cuda/archive/11.8.0/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-cp-async-mbarrier-arrive)。

拟分两部分实施，均不按 MLA / DSA 名称匹配：

1. 精确保留 `async_scope=1` 中的操作归属。现有 AttrStmt annotation 指向父 region，可能覆盖该 scope 以外的兄弟操作；增加面向操作的精确 scope 证据，而不是把父 region 整体当作异步。只对可证明 global→shared 的源层复制建立异步提交，未知作用明确保留。
2. Catalog 注册 `cp_async_mbarrier_arrive` 协议，连接当前 actor 之前的复制完成事件与指定 barrier generation，保持通知本身不阻塞 issue 前沿。贡献按参与人数，复用 A 的 generation / contributor 合同。不能把 noinc 当成零贡献。通知关联此前全部复制，包括已经关联过先前通知但未证明完成的复制，不在通知时清空历史。`copy A → notify A → copy B → notify B` 的 B release 必须等待 A 和 B。
3. 从该事件图重新检查 shared buffer 别名读写顺序。只有完整事件可达性证明才能解除原来的访问顺序疑问；不添加无源码依据的 consumer→producer 边，不把所有共享读写串行化，不删环。
4. 若仍存在源代码无法保证的访问顺序（例如最后一次通知之后写入的 epilogue 数据被另一 actor 读取，却没有后续同步），记录具体读写与缺失的 happens-before，不伪造端到端成功。B 的协议支持与真实 case 是否完全可投影分别验收。

B gate：精确 scope 不外泄；copy completion 必须成为 barrier release 的前置条件；错误人数/缺通知不通过；不同 barrier 的完成关联不混淆；未通知的复制不能悄悄完成。真实两个案例输出同步结果及剩余访问证据。依赖证明未闭合时继续拒绝 latency，不放宽 formal entry 的 completeness 合同。

candidate completion、同步解释与 async-requirements 覆盖共用精确 scope 查询；对 scope 内不属于已支持直接 global→shared 复制的操作，保留明确不支持，不静默当成普通同步复制。

固定 TileLang 所带 TVM 的 `inject_ptx_async_copy.cc:44–49` 拒绝嵌套 async scope，且不把 value=0 定义成关闭开关。因此本轮仅支持非嵌套 literal 1；其他值或嵌套保留事实并明确 unsupported。该收窄已独立审阅，不凭空添加上游语义。

## C：源码协议核对（独立诊断审阅通过）

实际 `gqa_fwd_ws.py` 非 causal persistent 分支的两个 consumer 首轮序列为：

```text
consumer 1: arrive(1,256) → sync(1,256) → QK → arrive(2,256)
consumer 2:                 sync(2,256) → QK → arrive(1,256)
```

`arrive(1)` 的初始化来自 consumer 1，后续 `sync(1)` 也来自 consumer 1。需要独立核验它是否构成合法启动协议；不能因为源码注释称为 bootstrap，就把本组线程重复算成另一组的到达。PTX 对同一 warp 在 barrier reset 前再次执行同 barrier 指令有明确约束：[NVIDIA 说明](https://docs.nvidia.com/cuda/archive/11.8.0/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-bar)。

这只是源层协议疑点，未执行 kernel，不宣称硬件实测死锁。若独立审查确认源代码没有合法初始条件，本步应保留 unsupported 并输出具体环，而不是修改 generation 编号或搬移初始化通知来获取 latency。

## 实施记录

- A 方案独立 DESIGN PASS。首次代码审阅指出公共反序列化入口也必须拒绝非通知的 proper subset；已补齐并增加反例。
- A 的 183 合同验证：55 passed，0 skipped，包含同步、有限状态、有限候选/成本、显式 async-copy。
- 两项 Shared Expert 的有限同步结果均 complete，consumer 到达贡献为 4，producer 为 128。gate-up 正式模型新增 complete，`5.064364951041017e-6 s`；down 同步通过但仍有既有跨 CTA 访问证明错误 `cta_memory_unknown_or_out_of_bounds_buffer_extent:access:0067`，不在本步伪造通过。
- A 独立复审 CODE PASS；步骤 A 四代表测例完整结果与基线精确相等。
- B 独立 DESIGN PASS / CODE PASS；两个真实案例同步均 complete，但地址几何与末尾共享数据版本仍 incomplete，不取消完整性检查。
- C 独立诊断 PASS；最小正反测试确认同组初始化不能当成对端的启动通知，真实 kernel 保留 unsupported。
- 最终针对性合同 70 passed / 0 skipped；B/C 完成后的四代表完整回归与基线精确相等。最后 scope 拒绝边界补充后，另行只读确认四代表均没有 async_scope，独立审阅认可复用完整回归，不重复昂贵 cost 计算。未提交 / 推送。详见验证记录。
