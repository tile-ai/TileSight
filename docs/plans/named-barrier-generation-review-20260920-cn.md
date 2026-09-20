# Named barrier 代次方案独立审阅

日期：2026-09-20。审阅对象：[named-barrier-generation-20260920-cn.md](named-barrier-generation-20260920-cn.md) v0.2。基线为 `9065a32` 加已审阅的上下文循环 Stage A；本轮只读核对设计、现有同步代码和已有 GPU 日志，未改实现，未重跑全仓或 GPU 验证。

**结论：DESIGN PASS。** v0.2 已闭合初审的两个必要问题，可以实施这个 named-only 有限代次解析子问题；实现后仍须独立代码审阅。该结论不等于上下文循环 B/C 或正式 latency 路径已完成。

## 通过依据

1. **不按 actor 顺序猜代次。** 保留每个动态 occurrence，逐个探索所有可达 named 动作，按含事件身份的规范化状态去重。全部终止结果必须具有同一分组且完成；歧义、阻塞、超额或预算耗尽明确失败。测试包含 actor/事件存储顺序反转及多个同时 ready 的分歧反例，能够约束不能用排序或 ready batch 代替证明。
2. **不把 128-thread actor 当作硬件原子。** 第 3 节第 7 步新增真实前置关系的防跨代证书：下一代的每个 arrival 必须受上一代 release 约束，最后 partial 代也检查。允许使用正式协议的 AND 前置边，禁止加入搜索临时边；原图无环检查继续保留。64-thread 连续 arrive64/sync64 缺少该证书而被拒绝，覆盖了“粗粒度分组唯一但没有跨代保障”的缺口。此为保守的源层准入，不需要扩展逐线程成本模型。
3. **等待不能因缺边而提前释放。** named sync release 是受控门；非 named 的未完成等待也显式阻塞。缺少 join 不会被当作没有前置依赖。真正发布的图只包含源顺序、完整代的 AND join 和 wait-release 边，不包含探索顺序。
4. **named 合同与其他协议分离。** 使用 action kind 与生成器的 canonical barrier identity 共同判断：`named:*` 的 named-arrive/storage-sync 与 `cta:shared` 分开。mbarrier 的参与者不重叠要求、TMA 完成义务和其他等待规则均不放宽；named 只允许不同动态事件重复引用同一参与组，禁止同一事件被重复计数。barrier/slot/count 一致性、事件归属和 join 完整性继续集中验证。
5. **有限性和真实目标有明确验收。** 状态空间由有限 occurrence 和可达关系定义，预算独立，耗尽后不退回旧算法；真实 N=17/34 要记录探索状态数与峰值。这里批准可实施的有界算法及其验收方式，不预先宣称任意协议或真实目标已在预算内通过。超过预算先检查状态表示和去重，不能无限提高限额。

## 已有证据的准确范围

只读核对了仓库同级 `contextual-loop-validation-20260920/persistent-gpu-probe-20260920/result.json` 和 `named-barrier-minimal-20260920/result.json`：旧 kernel 运行正确，最大绝对误差约 0.000970364；same/peer 两个最小握手均完成且输出预期数组。两份最小 adapter 探针仍因 `explicit_thread_partitions_not_proved` 不完整，不能拿 GPU 成功冒充 adapter 代次证明。

此前核对的 [NVIDIA PTX 8.8 barrier 说明](https://docs.nvidia.com/cuda/archive/12.9.1/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-bar-barrier)明确区分 arrive 与 sync 的等待行为，且要求注意 reset 前的额外 barrier 指令。这支持取消“每个 actor 私有到达序号就是 barrier 代次”的错误等同，但不能推广为任意重复到达都正确。v0.2 的全路径唯一性与防跨代检查保留了这一边界。

旧“同组 bootstrap 必须失败”的测试可在实现后按源协议证明和新反例重新审定；无 bootstrap 的互相等待、歧义分组、缺防跨代证书、mbarrier/parity 和异步完成负例继续保护拒绝边界。无需为此追加 kernel 特例、另一套表达式求值器、成本调整或全仓 CUPTI。

## 实现独立审阅

**结论：CODE PASS，仅限本次 named-only 有限代次求解子问题。** 下述合同缺口已修复，正式四例回归完整且数值不变；没有剩余实施阻断。本结论不等于上下文循环 B/C 已完成。

只读审阅 `model/graph/named_barriers.py`、同步生成器集成与中心化同步合同。当前实质边界如下：

- 符号 gate 的闭包包含 named wait release 与未完成非 named wait；搜索逐个展开每个 enabled occurrence，完整 memo 状态保留成员身份与代次映射。任何分支歧义、阻塞、超额或预算耗尽均失败，不发布临时探索边。
- 防跨代证书在生成器及中心 validator 共用，含末尾 partial；JSON 回读同样执行。mbarrier 的重叠参与者、parity、TMA/异步完成规则保持原路径。
- 发布成员和 join 来源改为静态 actor/source fact/endpoint 优先的规范顺序，再比较坐标和动态 ID。这只稳定已证明映射的表示，不以排序裁定代次；反转动态 ID 的测试保护周期投影所需的稳定来源。
- 独立复现并关闭一项合同缺口：overall complete 时，将唯一 named waited generation 改为 incomplete 并删除 AND-join 入边，原可绕过完整校验。修复仅在 named 分支禁止 complete plan 包含 incomplete generation，新增 JSON 降级并删边的负例；独立复核修复后 named 与既有同步测试 **35 passed**，无须改变其他协议。

独立定向测试：`test_named_barrier_generations.py`、`test_source_synchronization.py`、`test_source_async_scope.py`、`test_source_async_copy.py`、`test_source_pipeline_periodic.py`、`test_source_pipeline_contracts.py` 合计 **47 passed、20 skipped**。跳过来自本地缺 TileLang 或固定官方源码依赖，不算通过；未重跑全仓或 CUPTI。

独立读取并用当前 `SourceSynchronizationPlan.from_payload` 重新验证仓库同级 `contextual-loop-validation-20260920/named-real-final-20260920/cta-0-sync.json` 与 `cta-124-sync.json`：两者同步 complete、无 unresolved；N=34/17 各有对应数量的 named1/named2 完整代及一个 named1 末尾 partial。探索状态 230/114，峰值待探索状态 58/28，终止状态均 1，预算均 20000。证据表明这两个真实目标在默认预算内可实施，不声称已覆盖所有 CTA。

正式 GQA 曾暴露动态 hash 作为 join 来源引起的周期不变量回退，已通过静态来源规范化修复。独立读取 `contextual-loop-validation-20260920/named-examples-final-comparison.json`，四例均 exit 0、complete、unchanged：GEMM 2671.755831318539 μs、GQA 502.6986365502127 μs、Sum 36.62140952380952 μs、GELU 71.23139047619047 μs。主代理另确认 GQA 保留 periodic 路径、无 fallback，并在 183 完整 TileLang 环境取得相关六文件 75 passed；该远端执行不是本审阅重复运行的全套。

上下文循环 B/C、全 CTA 最大完整时间与 persistent 正式 latency 不属于本次 named 同步完成结论；不以定向通过称全仓通过。
