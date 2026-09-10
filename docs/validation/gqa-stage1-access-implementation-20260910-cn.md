# 第 1 步：访问与工作量实现记录

状态：CODE PASS，独立最终复审通过。不是完整流水验收。

## 实现边界

新增 `access_relations.py`，提供直接访问使用位置、同 CTA 的区域关系查询。
共同基址仅允许 block 坐标与明确输入及其纯定义；不把不同 actor 的 thread ID、不同循环轮次直接消去。
依赖的生成、校验和线程分区的数据交换判定共用查询。
后写只有证明完整覆盖前访问区域，才会移除早期候选依赖。

9 个 loop header load 通过 For occurrence 和直接表达式引用找回来源；不借变量名。
`source_work.project_source_access_footprint` 按访问分别排除该 header 自身的循环轴，保留外层次数。
提供具体输入值不会移除输入 tensor 的访存。既有官方 backend 用 `local_no_service` 记录不单独计价的
local/fragment/scalar-state 操作；本步不增设成本模型。

历史输出包含旧的推导结果，不能冒充新合同下的有效结果。定向重放显式使用
`--reproject-access-origins`，从历史 semantic 重新生成 action 来源和 schedule，之后仍经过严格校验。
正式 JSON codec 没有放宽。所有历史结果保留。

## 当前证据

- 183 上固定 TileOps 7435f741、TileLang 0.1.12，重新调用 `get_tir`，未编译 CUDA、未 launch。
- `artifacts/gqa-dense-ws-20260910/stage1-capture`：原始 TIR、bundle、捕获条件。
- `stage1-work`：8192 参数绑定、正式 `project_source_work` 输出、访问与计数检查。
- TIR SHA-256 仍为 `b7c85cfba657ae579fec78807b59d62c786b46835298cfc9351acc8f64ed2474`。
- 静态 phase 数仍是 172，generic 从 18 降为 9；缺失的 9 个 header 来源全部恢复。
- 依赖从 260 增至 521：保留不能证明被完整覆盖的早期写关系；并排除了可证明不相交的切片。
- 98 个 operation 的 compute 和 access 工作量均 complete；typed JSON 严格 round-trip 通过。

| consumer | QK 64×128×64 次数 | PV 64×64×128 次数 |
|---|---:|---:|
| 第 1 组 | 64 | 64 |
| 第 2 组 | 64 | 64 |

每组均为 QK 首轮 1 + 主循环 63、PV 主循环 63 + 末轮 1。零轮 tail 不贡献工作量。
每次矩阵乘 1,048,576 FLOPs；每 CTA 两组共 268,435,456 FLOPs。
以上是事实与工作量投影，不是新 GQA 的时间预测。

定向测试最终：109 passed、5 dependency skips、2 subtests。
其中新增 11 项覆盖不相交/部分覆盖/完全覆盖、不同动态坐标、header 绑定前后、零轮与外层次数、
明确输入 load 不免费，以及定义引用不转移执行所有权。

## 独立审阅中修复的性能问题

首版区域查询误调用完整状态求值器，导致 TopK 在 resolve 阶段耗时数分钟。
独立审阅用有界诊断定位到 `_form → evaluate → _read → region_disabled`，而非 TileSight 求解。
最终区域查询仅处理方案规定的简单仿射结构；不解释 mutable memory state。
新增测试主动禁止区域查询调用状态求值器。工作量求值器本身未改。
中止的 v2 重放记录保留，未删除历史证据。

最终 fresh TIR 位于 `stage1-final-capture`，绑定/Work/strict round-trip 位于 `stage1-final-work`。
最终五例重放位于 `stage1-regression-v3`，`numerical-audit.json` 单独审计数值，不重新运行模型。

| 冻结案例 | 修改前/后时间范围（µs，完全相同） | 原始完整 payload |
|---|---:|---|
| TopK | 3400.388909 | 结构/遍历顺序变化 |
| reduction | 1.369394 | 完全相同 |
| ReLU | 75.163833 | 完全相同 |
| GEMM | 2417.244441–2617.042228 | 完全相同 |
| 旧 GQA | 563.404612 | 结构来源/摘要变化 |

五例 periodic payload 完全相同，native 完整时间范围也完全相同。
每例 phase 服务时间及资源记录按多重集比较完全相同，仅排除遍历位置编号，保留重复执行次数。
TopK 的 header 归属改变了 phase/region 遍历位置及相关摘要；旧 GQA 改变了拓扑来源摘要。
原始 `native_unchanged=false` 如实保留，未刷新基线，不能说所有 payload 都完全相同。
旧 GQA 的数值不是新 `GQADenseWsKernel` 的预测。

## 后续仍待完成

基础 `SourceDAG` assessment 已为 complete，仅表示当前基础依赖检查通过。
periodic annotation 仍是 0，ready/free 与异步 completion 尚未解释；不能据此宣称流水完整。
下一步须补显式同步语义与周期合同，再运行正式 TileSight 周期和完整时间入口。
