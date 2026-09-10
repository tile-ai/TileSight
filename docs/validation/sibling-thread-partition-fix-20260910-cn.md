# 并列线程分支识别修复

## 本轮完成什么

修复 `GQADenseWsKernel` 的 producer / consumer 写成并列 if 后无法被识别的问题。
不改变 TileSight 成本、定标、周期流水合并、buffer credit 或 WGMMA completion 模型。
不使用 generated CUDA、PTX、SASS、二进制，也没有新增 kernel 类型路由。

对应前置检查：[真实 TIR 首轮核对](gqa-dense-ws-ir-inspection-20260910-cn.md)。

## 规则与边界

1. 保留现有 if/else 分区支持；新增同一词法作用域下、没有 else 的并列条件。
2. 从条件表达式引用的线程轴事实 ID 获取参与线程，而不是按变量显示名称猜作用。
   使用现有 `WorkloadValueResolver.at_axis_values()` 求值，不新增表达式解释器。
3. 有限 CTA 内逐线程求值，要求不同候选分支的参与线程集合确实互不重叠。
   空集合、未解析条件、不同作用域、重叠线程集合不据此认定为独立 actor。
   本规则只枚举 CTA 内线程，设置 4096 个线程坐标的分析上限，不枚举 grid / tensor 内容。
4. 根据 shared / dynamic_shared / tensor_memory 的跨分支写读关系识别角色。
   仅调整寄存器策略、没有数据交换的分支不被当成搬运 actor。
5. 已知不相交的常量 buffer 切片不构成数据交换。例如两个 consumer 分别使用
   `Os[0,:,:]` 和 `Os[1,:,:]`，不能因 buffer 名相同就将两者误判为互相生产数据。
   此处只排除可直接证明的常量区域不相交，不尝试实现一般地址别名分析。

## 如何接入后续组件

- `branch_partition.py`：线程域与数据交换的唯一识别实现，返回 actor key、region、role 和事实引用。
- `actor_projector.py`：将完整属于同一分区的 phase 映射到 source actor。
  跨多个分区的 phase 不被强行归属到其中一个。
- `schedule_resolver.py`：消费共享 projector，保存逻辑 actor 及 phase 归属。
  这不是编译后的物理线程组，不生成假的 semantic/physical binding。
- `vnext_schema.py`：校验器也使用同一分区证明，只有 actor ID、role 与来源吻合时才允许无物理 binding 的逻辑 actor。
  访问依赖校验移除原先另一套只识别 if/else 的条件扫描，复用共享分区结果。
- 现有 dependency / periodic 消费者继续调用同一分区函数；本轮不增加周期合并规则。

旧 source bundle 仍可保留 generic actor；这表示未分配角色，不是已证明物理执行。
新建图会填入可证明的 source actor。伪造 source actor ID 不能绕过校验。

## 真实 TIR 验证

183 环境，官方 TileOps `7435f7411ec797075a9f08c3b6d08f41feb01071`，TileLang 0.1.12。
与前置核对使用完全相同的 Python 来源、参数和 TIR SHA256：
`b7c85cfba657ae579fec78807b59d62c786b46835298cfc9351acc8f64ed2474`。

| 源码线程域 | 修复前 | 修复后 | 静态 phase 数 |
|---|---|---|---:|
| 256 ≤ tx < 288 | 未识别 | producer | 11 |
| 0 ≤ tx < 128 | 未识别 | consumer | 71 |
| 128 ≤ tx < 256 | 未识别 | consumer | 72 |
| 未归属到上述分区的结构 / 控制等 phase | generic | generic | 18 |

这张表为静态图计数，不是运行次数。两组 consumer 相差一个 phase，源码确实由其中一组额外执行 named barrier 的启动通知。

总体 phase 数保持 172；依赖由 263 变成 260；periodic region 仍为 0，缓冲容量仍未绑定。
当前 source assessment 为 `partial / unresolved_dependency_order`。
分区识别后，不能再把不同线程组的源码顺序当作同一线程的执行顺序，因此显露出下一阶段的依赖解释缺口。
本轮不删除诊断、不强行串行或添加无依据同步边使其变为 complete。

## 验证结果

- 新增 11 项线程分区测试：并列三分区、显示名变化、重叠/空集合、未知条件、无共享交换、
  不同作用域、不相交切片、正式 phase 归属、伪造 actor 拒绝。
- 分区、source binding/work、atomic、workload values、Phase 3：98 passed，5 dependency skips，2 subtests passed。
- 额外运行 Phase 0：87 passed，3 failed，10 subtests passed。
  这三个失败使用本轮修改前的 src 归档独立重跑，均能复现：两个畸形表达式的诊断测试、一个既有 fixture 摘要不一致。
  不修改这些不属于本轮的实现或基线，作为后续待处理问题保留。
- 改动涉及的 branch / actor 模块及新增测试、回放工具通过 Ruff 检查。

### 既有模型结果回归

使用原始 semantic bundle 重建分区与 source graph，再运行现有值解析和官方 TileSight 的周期及完整时间分析。
比较基线为 atomic 修复之后的 `artifacts/atomic-count-20260910/final-replay`；不是重新测量 CUPTI。

| 原测例 | 完整模型时间（µs） |
|---|---:|
| GEMM | 2417.244441 |
| 旧版 GQA | 563.404612 |
| ReLU | 75.163833 |
| reduction | 1.369394 |
| TopK | 3400.388909 |

以上用于验证原路径未退化，旧 GQA 数值不代表新版 GQADenseWsKernel。
最终对比结果及逐测例输入摘要见 `artifacts/gqa-dense-ws-20260910/regression-final/manifest.json`。
初次回放工具直接比较 Python tuple 和 JSON list，错误显示不一致；对已保存的 JSON 检查确认数值未变。
最终工具在比较前统一 JSON 表示，保留初次结果而不将其当成最终结论。

## 证据和复现

- 真实捕获：`artifacts/gqa-dense-ws-20260910/branch-fixed-final/`。
- 模型回归：`tools/verify_thread_partition_regression.py`。
- 定向测试：`tests/test_sibling_thread_partitions.py`。

```text
python tools/verify_thread_partition_regression.py
  --references artifacts/workload-values-20260910/final-v2
  --baseline artifacts/atomic-count-20260910/final-replay
  --output artifacts/gqa-dense-ws-20260910/regression-final
```

下一步仍是从已有 IR 事实核对槽位、ready/free、named barrier 和跨轮数据依赖，之后才计算新版 GQA 的 II / latency。
