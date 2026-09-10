# 第 3 步周期图与有限边界：独立代码审阅

日期：2026-09-10。独立 session：`review_gqa_stage3_code`。

结论：**CODE PASS（第 3 步 3A/3B）。可以进入第 4 步正式成本绑定。**

本结论不是新 GQA 的 H200 延迟验收。当前真实图使用明确标注的合成 Timing 验证官方接口；
尚未把本模块接到正式预测入口，尚未生成新 GQA 的正式 kernel-body latency。

## 审阅范围与独立验证

完整阅读第 3 步 v0.2 设计及其独立设计审阅；检查以下实现与测试：

- `source_pipeline.py`：事件端点转换、源 phase 覆盖、外层初始化。
- `source_pipeline_data.py`：实际访问实例、线程与空间索引像、读写版本和完成依赖。
- `source_pipeline_periodic.py`：跨 actor 坐标对齐、整个内部窗口平移证明、首尾实例保留。
- `backends/tilesight_h200/source_pipeline.py`：官方 DAG 装配、有限资源顺序、N=1 有限边界查询。
- `test_source_pipeline.py`、`test_source_pipeline_contracts.py`、`test_source_pipeline_periodic.py`，
  以及前置 `test_source_synchronization.py`。
- `tools/inspect_source_pipeline.py` 与真实第 2 步 bundle/synchronization 输入。

独立执行上述四个测试文件：**28 passed**。使用 `TILESIGHT_SOURCE_ROOT=../TileSight_author` 的独立
Python 进程，确实执行官方接口测试，未把它们记为 skip。
官方 checkout 为固定版本 `48e4158459bee5df830ae4ab7dda541edaa3dc4d`。

另独立从 `stage2-final-work/bundle.json` 与 `stage2-sync-final/synchronization.json` 重建真实流水，
输出到 `artifacts/gqa-dense-ws-20260910/stage3-review-reproduction/`。
`projection`、`coverage`、`data`、`periodic`、`synthetic`、`summary` 六份 JSON 的完整解码对象，
均与实施者 `stage3-final-projection/` 一致，不仅是汇总计数一致。

本审阅没有重新扫描全仓、没有启动 kernel、没有 CUPTI 测量，也没有读取 kernel CUDA/PTX/SASS/二进制。
新增模块尚无旧产品入口调用者，未要求重复之前五例的数值重放；正式接线后的回归仍属于第 4 步。

## 审阅发现与闭合

### 1. 第一线程不能代表整个 actor 的访问地址

初稿给每个 actor 仅绑定第一个参与线程，再用地址范围证明读写覆盖。独立复现：同一 128 线程 actor
先写 `shared[2 * lane]`，再读 `shared[lane]`，初稿把两者都记为 `[0, 1)` 并返回 complete，
实际上奇数地址没有写来源。空间 Parallel 的稀疏索引及二维相关索引也不能用包围盒假装完整矩形。

修复后的统一规则根据相关轴枚举索引像，检查每维连续性及各维变化轴独立性，并纳入真实 actor
参与线程集合。稀疏、相关、超出有限枚举范围的情况明确 incomplete，不增加猜测性的依赖。
`local/register` 的 thread-varying 地址不能按集体存储合并，当前明确要求后续 per-thread 版本能力。
连续 actor 地址、线程/Parallel stride 孔洞、二维 diagonal 以及 local 隔离均有定向测试。

这是通用访问证明的修正，不是针对 GQA 名字或地址常数的特例。真实 GQA 的完整性保持不变。

### 2. 局部覆盖不能只报告旧的整块初始化

初稿只选择单个完整覆盖读范围的写入；整块初始化后局部覆盖时，解释记录可能漏掉新切片来源。
现在从所有相交且 happens-before 的写入中保留未被完整覆盖的新旧来源，并单独判断初始化覆盖条件。
整块初始化与后续单元素覆盖的反例已通过，读版本同时引用两者。
多片写入才能共同初始化、但没有已证明完整覆盖来源的形状，仍明确 incomplete，不伪称已求解。

### 3. 各阶段证明必须绑定同一输入

访问证明核对 semantic、schedule 与 synchronization 的身份；折叠核对访问证明引用的 projection
及同步记录；backend 装配核对 folded graph 引用的 projection。
旧访问证明不能在修改后的实例边集合上继续使用，已有 stale-proof 反例。

以上阻断项已闭合，没有剩余需要更换架构的第 3 步问题。

## 关键算法核对

1. 一次 TMA/WGMMA 只有一份 workload，issue/completion 成为同一 phase 的 start/done。
   `wait_entry` 与 `release` 保留为两个零工作节点，named sync 的到达贡献和等待不会被收缩成环。
2. 访问证明以全部实际操作访问为基准，不把旧 521 条静态边直接叠加为更强的完成顺序。
   异步读写用 done→start 可达性检查，单独的 issue 顺序不能证明结果已可读。
3. 周期轴通过 barrier 的槽位/代次和 TMA completion、consumer wait 关联，不按变量名或
   相同循环数值匹配。测试中的两个 actor 循环值相差 5，能推导出相应偏移。
4. 全部可用内部窗口比较归一化节点与带端点、距离、类型的边多重集；内部缺边、对齐代次缺失
   均不能被伪装成合法稳态或任意扩大边界。
5. 周期 witness 按 `(window - iteration_offset, resource rank)` 提升为有限顺序；裁剪后重连
   存活资源用户，统一拓扑扩展插入不同静态首尾用户。每资源恰好覆盖一次，成环明确拒绝。
6. 有限实际实例全部 distance=0、offset=0，以 N=1 调官方 `_finite_periodic_boundary`。
   官方算法没有复制到 adapter；版本检查集中于 backend。测试保留异步重叠，有限时间为 6 而非
   串行相加 9；指定完成汇合锚点得到时间 3。这些都是合成时间单位。

## 真实源图结果

固定 TileOps `7435f7411ec797075a9f08c3b6d08f41feb01071` 的 `GQADenseWsKernel`，
B=1、Hq=16、Hkv=4、D=64、FP16、Sq=Sk=8192、noncausal、softcap=0、sm_scale=0.125。

| 项目 | 独立重建结果 |
|---|---:|
| 有限实例 / 约束 | 4255 / 5418 |
| 实际访问 / 读版本记录 | 3734 / 2564 |
| 数据证明 | complete |
| 周期节点 / 约束 | 132 / 168 |
| 每组合周期的逻辑轮数 | 2 |
| 验证内部窗口 | 2–31 全部匹配 |
| 未映射为周期同源角色的首尾实例 | 83 |

132 个周期节点中 56 个拥有 workload；168 条约束有 159 条 distance=0、9 条 distance=1，
112 条以 start 为源端点、56 条以 done 为源端点。
公共坐标以 `buffer:0009` 交接为锚：producer 与两个 consumer 分别由 64、63、63 个代次支持，
三个轴偏移均为 0；这来自实际交接验证，不是因为它们恰好都使用相似循环名。

172 个源 phase 全部有归属：108 个已有事件实例，4 个外层初始化，42 个处于零轮循环体，
2 个在恒假分支，16 个明确标为待正式成本确认的零工作元数据。
最后一项不代表已经完成 H200 cost 验收。

## 第 4 步必须继续完成的边界

- 正式官方 Work→Timing 绑定，时间迭代次数只剥离一次；16 个元数据项必须逐项验证零 Timing。
- 正式 Python 文件入口接线，取得内部 II、首轮/最终完成锚点和完整 CTA/grid 时间，并做原路径回归。
- 将搜索范围和有限拓扑扩展选择写入报告：有限结果是选定周期 witness 的可行构造，不能宣称全局最优。
- N=1 的 steady=0 不是内部 II；公开周期 affine trace 也不能冒充真实有限执行 trace。

任意动态任务图、非矩形/复杂别名、per-thread local 版本、编译器寄存器分配及实测 issue 顺序
不要求在本阶段继续扩充。相关未覆盖结构保持明确未解析，不静默退回串行时间。
