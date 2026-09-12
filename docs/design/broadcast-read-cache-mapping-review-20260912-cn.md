# 只读广播缓存映射：独立审阅记录

## 设计审阅

审阅 session：`/root/broadcast_read_design_review`。审阅代码、官方接口与原始 PReLU TIR，不修改产品实现。

v0.1 结论：需修订，暂不通过。

| 必须明确的问题 | v0.2 处理 |
|---|---|
| 根地址 exact 不能排除中间整数溢出 | 对完整地址依赖链验证整数范围，cast 必须无损，只接受列示的纯整型语义 |
| 单次 phase 与有限循环倍率边界 | 首轮限制 parallel/vectorized/thread-binding，排除 serial/unrolled/periodic/finite-region 外层重复 |
| 官方同一 region.value 的映射限制 | 仅完整 canonical 地址表及 allocation 相同才能共享 value；不同表隔离 |
| readonly 与 alias 前提 | 拒绝同 buffer write/read_write/atomic/unknown；不同 buffer 不别名是现有模型假设，不谎称已证明 |

补充实验要求：真实 model_cache 消费自定义 IndexMap、canonical 确定性、65536/262144 坐标证明耗时、旧路径早退出、记录 reuse unit 的全问题影响。

v0.2 独立结论：**DESIGN PASS**。明确“此结论仅为设计通过，实施正确性仍按 B/C/D 验收”。通过后主 session 才开始修改实现。

## 实现复审

同一独立 session 对实现做了多轮只读审阅。两项必须修改并已完成：未知调用/副作用的 readonly 阻断、未知 block axis_min 的局部退出（不能影响旧 generic 路径）。

按要求补充不同/等价 full-table 视图的官方消费测试、lossy cast、tensor地址、非零局部起点、轴改名以及逻辑/独立字节证据文案。

最终代码结论：**CODE PASS**。审阅者说明最后核心重放仍需完成，并要求诚实披露跨进程 stable_id/bundle_digest 差异。随后主 session 完成最终重放：GEMM/BMM/GQA/Sum/GELU 的执行结构及预测结果与基线一致，PReLU改进保持，ReLU两配置原值不变。详见验证结果；没有把已有3项旧入口失败记为通过。
