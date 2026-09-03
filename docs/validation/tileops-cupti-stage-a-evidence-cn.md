# TileOps — Stage A 重复因子归属修正

> 日期：2026-09-04  
> 状态：实现与代表性 H200 验证完成；最终全仓验收仍以 Stage G 的冻结测例为准。

## 1. 问题

Work 投影、访存投影和 periodic region 原先各自重建循环次数的归属。当 TileLang
为同一语义维度产生不同 axis ID 时，cache projector 可能把 K-loop 的范围同时算入：

- 单次 phase 的 memory payload；
- periodic region 的 `inner_iterations`。

这会把相同因子重复计费。Grouped GEMM 的 K-loop 因此多算了 64 倍访存量。

## 2. 通用修正

`MultiplicityLedger` 现在是 Work、cache projection 和 periodic assembly 共享的重复因子事实。
cache projector 不再通过自己生成的 axis ID 猜测归属，而是使用：

```text
(operation_id, domain_id, dimension)
    → Work 拥有的局部因子
    → periodic region 拥有的迭代因子
```

一个非 block 维度只能由一方拥有。共享 ledger 不能证明归属时，数值路径拒绝投影，
不使用默认倍数。直接调用 cache projector 的兼容接口仍可重建旧规则，但会在 assumption
中明确记录“未使用共享 ledger”；正式产品路径总是传入 ledger。

实现中没有 kernel 名、Grouped GEMM 名或 Attention 名分支。

## 3. 验证

合同测试覆盖：

- semantic loop axis 与 operation-domain axis ID 不同，但代表同一个 64 次因子；
- 单次 payload 保持 2 bytes，`inner_iterations=64`；
- ledger 给出冲突归属时 fail closed；
- cache、memory report、TileOps Stage-5 和 CUPTI 工具的相关回归共 `72 passed`；
- Ruff 检查通过。

183 服务器 H200 代表性结果：

| case | 修正前模型时间 | 修正后模型时间 | CUPTI 参考 | 说明 |
|---|---:|---:|---:|---|
| Grouped GEMM | 194.35 ms | 3.092 ms | 1.441 ms（探索性） | 64 倍重复计费已消失；剩余差异待 residency 和正式 CUPTI 重测分析 |
| GQA dense prefill | 52.133 µs | 16.943 µs | 18.352 µs（Stage 0 exact-symbol） | 有符号误差 -7.7% |

GQA 在修正后仍使用 cache-aware full-native 路径，不是回退到旧 cost。该结果还表明：
Stage B 所担心的 periodic/full-native 差异在这个 case 上主要是同一重复因子的上下文归属错误，
不应再加一个 Attention 专用的时间转换。

## 4. 未在本阶段声称的结论

- Grouped GEMM 剩余误差尚未达到 25% 门槛；
- 1.441 ms 是旧的探索性 CUPTI 值，不替代 Stage 0 身份加固后的正式重测；
- 本阶段没有修改 occupancy、短 workload calibration 或地址模型。
