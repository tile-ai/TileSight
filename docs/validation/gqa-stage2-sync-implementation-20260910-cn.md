# 第 2 步：源级异步流水解释实现记录

日期：2026-09-10。范围仅为同步关系，不是完整 GQA 时间验收。

## 输入与结果

TileOps 固定 `7435f7411ec797075a9f08c3b6d08f41feb01071`，TileLang 0.1.12。
在 183 的隔离工作目录重新调用 `GQADenseWsKernel` 的 builder/get_tir，未编译或执行 kernel。
条件：B=1、Hq=16、Hkv=4、D=64、FP16、Sq=Sk=8192、noncausal、softcap=0、无 RoPE。

| 项目 | 结果 |
|---|---|
| 源线程域 | producer 32、两个 consumer 各 128 |
| 静态 phase / dependency | 172 / 521，与第 1 步一致 |
| 有限展开 TMA / WGMMA | 130 / 256 |
| 每 consumer 的 QK / PV 次数 | 64 / 64 |
| WGMMA wait(1) / wait(0) | 126 / 130 |
| 有限事件 / 约束 | 6573 / 7722 |
| barrier 代次 | 389 个完整，1 个未使用的末次通知 |
| 同步关系 | 完整；事件图无环；JSON 可严格往返 |
| TileSight 异步周期接线 | pending，留给第 3 步 |

barrier 初始化按 buffer 身份保存：Q ready=32；K/V ready 每槽=32；K/V free 每槽=256。
Q ready 汇合两个 TMA completion 与 producer 到达；free 汇合两组 consumer 的释放。
初始 free wait 用明确的 phase-zero 初始化证明通过，不制造前一轮生产者。

consumer1 在主循环 k=63 的最后 named arrive 通知不存在的下一轮：128/256、无等待者、无异步事务。
它被保留为 `unused_partial`，没有 release。只有完整有限边界才能作此判断；截断或未知后续不能如此处理。

## 实现边界

- 原语协议在 `semantic_callees` 单一表定义；普通 copy/gemm 与显式 tma_copy/wgmma_gemm 分开。
- extractor 保留 SBlock barrier_init 和 TMA completion_barrier。barrier 句柄不是新增数据 load。
- `prove_thread_coordinates` 被线程分区和同步参与人数共同消费。组内非一致分支暂时报未解析，不以首 lane 代表全组。
- `SourceSynchronizationPlan` 分开保存 issue、completion、wait_entry、release，以及 barrier 代次的 AND 汇合。
- 本步不把静态 521 条依赖与同步事件直接取并集。第 3 步负责数据版本与事件端点统一投影。
- 现有异步周期路径需要覆盖当前显式操作、同步控制，并验证输入/上下文身份和 phase 覆盖。
  新 GQA 尚未投影时正式入口明确返回 `async_projection_pending`。
- 唯一串行策略入口拒绝显式异步输入，避免后续 nested/persistent 分支绕回串行估计。

## 测试与独立审阅

本轮合同测试：120 passed、5 dependency skips、2 subtests passed。
覆盖 access、线程分区、Work 数量、atomic、变量求值、Phase3 schedule 和新增同步测试。
新增同步文件 11 tests，包括 Q 双事务、wait(1)/wait(0)、free 多代次双释放者、缺到达、启动环、
不均匀线程分支、末次无用通知、展开上限、正式入口与唯一串行入口拒绝。
codec 反例覆盖数字 digest、bool 到达计数、缺 generation→wait release 边和重复 release 实例。

五个冻结官方 TileSight 回放（TopK、reduction、ReLU、GEMM、旧 GQA）：
相对第 1 步最终结果，periodic 和 native payload 全部逐字段相等。
此回放不等于新 GQA 时间已完成；新 GQA 还需后续周期与成本接线。

独立审阅发现的两项问题已修正：串行策略旁路、同步 codec 字段与等待释放闭合。
最终结论由独立审阅文档记录，不由本实现说明代替。

## 可复现证据

均位于 `artifacts/gqa-dense-ws-20260910/`：

- `stage2-final-capture/`：183 fresh get_tir、TIR 与原始 bundle。
- `stage2-final-work/`：绑定输入、正式 Work、工作量守恒检查。
- `stage2-sync-final/`：同步 JSON 与摘要。
- `stage2-regression/`：五个官方结果与源文件 hash manifest。
- `stage2-source-contracts/`：固定版本 TileLang Python 接口实现证据，不是 kernel 编译产物。

TIR SHA-256：`b7c85cfba657ae579fec78807b59d62c786b46835298cfc9351acc8f64ed2474`。
绑定 bundle 文件 SHA-256：`0bdc771bacdddf3d1e31c24db42b8fe3858c17d9bb1993d0c4652786eec563ae`。
新旧 Work 排除来源 evidence 后逐字段一致，98 compute / 98 access facets 均完整。

相关文档：[设计](../gqa-pipeline-stage2-sync-plan-cn.md)、
[独立设计审阅](gqa-stage2-sync-design-review-20260910-cn.md)、
[独立代码审阅](gqa-stage2-sync-code-review-20260910-cn.md)。
