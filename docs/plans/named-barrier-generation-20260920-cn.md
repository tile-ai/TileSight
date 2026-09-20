# Named barrier 代次匹配修正

日期：2026-09-20。基线：`9065a32` 加已审阅的上下文循环 Stage A。
版本：v0.2。状态：实施、定向验证与[独立代码审阅](named-barrier-generation-review-20260920-cn.md)通过；结果见[验证记录](../validation/named-barrier-generation-20260920-cn.md)。本方案不代替上下文循环计划的 B/C 验收。

## 1. 根因和证据

旧规则把每个参与线程的第 n 次到达直接归到 barrier 的第 n 代，并要求同代贡献的线程集合不相交。
这不是 named barrier 的通用代次定义。代次应随该 barrier 的到达计数完成而推进，不能按每个 actor 的私有序号先编号再拼接。

固定旧 Attention 的 consumer A 先 `arrive(1,256)`，随后 `sync(1,256)`；A 有 128 个线程。这是两个动态到达事件，而不是同一事件的重复记录。
另一 consumer B 先 `sync(2,256)`，再 `arrive(1,256)`。现规则错把 A 的首次 sync 放到下一代，从而制造错误的等待环。

GPU 证据：183 H200、TileLang 0.1.12、TileOps `95ba6cae`、禁用编译缓存。
原始 persistent kernel 的高层 TIR SHA256 为 `d636eb7b89fc69285fc8f0e4589133e71d4f5d0ee6d2ef5a47d0502fd397721d`；运行完成，FP32 参考最大绝对误差 0.000970364。
两个最小双组握手 kernel 分别由同组/另一组发启动通知，均完成并输出 `[1,2,3,4,1,2,3,4]`。
最小脚本的模型探针因线程分区前置条件未满足而 incomplete，不把它宣称为 adapter 正向测试。
诊断脚本、原始日志保存在仓库同级 `contextual-loop-validation-20260920/`。

[NVIDIA PTX 8.8 barrier 说明](https://docs.nvidia.com/cuda/archive/12.9.1/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-bar-barrier)
规定 arrive 不等待其他 warp，sync 到达并等待，完成后重置；也警告同一 warp 不应在重置前发出超出协议预期的到达。
因此本轮不把一次 GPU 成功推广成“任何重复到达均合法”；只接受源事件关系能唯一确定代次的有限协议。

## 2. 修改边界

- 只修有限 source 同步分析中的 named `arrive` / `sync` 代次解析，以及同一 contracts 文件内的对应验证。
- 使用既有 `SyncAction`、事件、参与线程和前置关系；不新增 TIR 解释器，不按 kernel、变量或 barrier 数字加特例。
- mbarrier、TMA 事务完成、WGMMA wait、cp.async 和完整 CTA 同步原有规则不放宽。
- 不读取生成 CUDA/PTX/SASS，不改 kernel、成本、驻留数或 TileSight 算法。
- 证明的是当前源层参与组抽象下的代次唯一性，不宣称指令/warp 执行的完整硬件验证。

## 3. 通用求解流程

1. 保留 actor 本地顺序和非 named 同步边，先建立其 joins。named 操作先保留动态 occurrence，不预先按线程 ordinal 分组。
2. named sync 的 release 是受控门：只有其实际所属代完成才能打开；不能通过普通 action lifecycle 边提前通过。所有未取得完成证明的非 named wait 同样保持阻塞；缺少 join 不是“没有依赖”。
3. 状态记录已发生的 named occurrence、每个 barrier/slot 的待到达事件与计数、已开放的 wait release，以及已经完成的代次映射。
4. 在状态中传播普通事件的可达闭包，取得当前允许发生的 named 操作。一次推进一个操作：arrive 不等待；sync 贡献计数并等待；计数恰达 expected 时重置并释放本代等待。
5. 对所有允许的 named 操作顺序做有预算的状态探索，用完整规范化状态去重。不能仅按计数去重，必须保留事件身份；不能按 actor 名称排序挑一条路径作为证明。
6. 所有终止路径必须具有相同的 occurrence→generation 及 wait→release 对应，并正常完成。出现不同分组、超额贡献、阻塞或预算耗尽，返回明确 incomplete 原因，不选择一条有利路径。
7. 候选映射唯一后仍需防跨代证书：同一 barrier 第 g+1 代的每个 arrival，必须存在从第 g 代 release 到它的真实协议/参与者先后路径。使用 AND 前置边的传递关系证明，不依靠搜索临时顺序，不通过“同 actor 同时推进”增加额外边。最后的 partial 代也检查；第 0 代无此前代要求。不能证明则 incomplete。
8. 只有唯一性及防跨代证书均通过后才输出正式 BarrierGeneration 和 AND-join / wait-release 边。探索用的临时推进顺序不进入正式图，不人为串行化工作。

此探索只处理 named 控制事件，不枚举成本或真实 GPU 调度。普通事件闭包可预处理；预算独立且可测试，预算耗尽不退回旧算法。若目标真实输入超预算，先检查状态表示和去重，不无限提高限额。
原有图循环检查保留；非 named 未完成等待仍必须阻塞，不因本求解器而被当作已完成。记录本轮真实输入的探索状态数与峰值，作为有限求解的开销证据。
例如 64 线程组连续 `arrive(id,64); sync(id,64)`，按整个组为原子会误判唯一，但第二代到达不受前代完成约束，应拒绝；不为此建立逐线程成本模型。

## 4. 合同与输出

继续使用中心化 `contracts/source/synchronization.py`。通过 arrival 引用的 `SyncAction.kind` 加生成器定义的 canonical barrier identity 判定协议：`named:*` 的 named_arrive/storage_sync 与 `cta:shared` 的完整 CTA 同步分开；不能只看 storage_sync 的 kind。这里是结构化协议身份，不是从 kernel/变量名称猜测语义。不新增与 action 重复的 kernel 分类或可任意覆盖的协议标志。
named 完成组允许不同动态事件引用同一参与组，计数为各事件贡献之和；同一事件不能计两次。mbarrier 等仍保持原贡献约束。
验证同组事件均属于相同 barrier/slot、expected 一致、事件类型正确、每个事件归属唯一、等待属于该代，且 join 边齐全。
最后未被等待的不足额 named 通知可以是 `unused_partial`；有 waiter、异步完成义务或有限展开未完成时不能如此标记。
原 JSON 形态尽量保持；通过 assumptions 明确当前源层 named 事件计数及唯一分组证明范围。

本例的独立手算：N 次内层工作时，named1 第 0 代为 A.bootstrap + A.sync[0]；第 i>0 代为 B.arrive[i-1] + A.sync[i]。
named2 第 i 代为 A.arrive[i] + B.sync[i]。named1 最后 B.arrive[N-1] 为 unused_partial；两者各有 N 个完成代。
N=34 与 N=17 来自 Stage A 的两类 CTA，不反向写进解析器。

## 5. 验证与审阅

设计独立审阅通过后实施，实施后再独立审阅。

1. CPU：同组和异组启动均完整；无启动通知仍阻塞；同一事件重复计数拒绝；最后无 waiter 的通知仅 partial。
2. 顺序无关：反转 actor/事件存储顺序结果语义一致；A1→A2 与 B1 同时可达、count=2 的反例不得靠 ready batch 假定唯一。
3. 歧义：四个独立 32 线程组到达 count=64，存在不同配对，必须 incomplete；64 线程组连续 arrive64/sync64 缺少防跨代证书，必须 incomplete；预算耗尽同样不得成功。
4. 旧 mbarrier/parity、TMA AND-join、partial actor、cp.async、WGMMA 及事件循环测试保持。
5. 真实冻结 TIR：CTA 0/124 的循环次数及单次 Work 不变；named 完成代分别为 34/17，所有实际 wait 均有正确释放关系；同步图无伪环。
6. 正式 GEMM、GQA、Sum、GELU 源分析结果不回退。旧 persistent 的 13 条失败继续归入 B/C，不把仅同步完整说成已有正式 latency。

实施若暴露新的上下文投影问题，记录并回到原 B/C 计划；不把此次修复扩展成任意同步协议验证器。
