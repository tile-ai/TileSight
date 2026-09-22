# S2 访问集合取证记录

日期：2026-09-22。状态：只读取证，产品未改，设计尚待独立审阅。

## 输入与方法

复用183目录 `/home/ang.gao/middle-main-20260922-RX6Blh/s1-prelude-11-r1` 的
`bundle.json.gz` 与 `profile.json.gz`，用当前已审前置修复代码重算同步、phase coverage、
数据版本证明。`WorkloadValueAnalysis` 原输入/逐条resolution全部保留；不重新执行
builder、lowering、TileSight成本、GPU或NCU/CUPTI。

先decode原bundle，将profile.value_analysis重建为原中央typed记录，提供给 SourceDAG
的 quantity_context。然后调用原 build_source_synchronization_plan、
project_source_event_phases/complete_source_phase_instances、prove_source_pipeline_data。
表达式由semantic expression IDs和其bound_axis_fact_id追踪，不按变量显示名称推断。

## 首轮具体结果

| case | 同步 | 数据证明 | 具体信息 |
|---|---|---|---|
| deltanet-decode-fp32-b64-h16-d128 | complete | 16条incomplete原因 | access:0026 的 shared `(2,16,128)` 坐标为 `(kt%2, fused//128, fused%128)`；access:0029 的 global `(64,16,128,128)` 为 `(bx,by,kt*16+fused//128,fused%128)`。 |
| gated_deltanet-decode-fp32-b64-h16-d128 | complete | 16条incomplete原因 | 对应 access:0027/0030，结构相同，来自各自独立 expression/axis ID。 |
| gla-decode-fp32-b64-h16-d128 | complete | 17条incomplete原因 | access:0028/0031 同样的整除余数相关坐标；另有 `access_frontier_unsupported:non_equal_overlapping_rectangles`。 |
| attention-bwd-f16-s8192-h16-kv16 | complete | 2条incomplete原因 | `unordered_read_frontier` 和 `unordered_write_frontier`，不是相关索引枚举错误。 |

前三例访问 region_shape 均为逐维1；fused轴是 axis:0017，时间轴kt为axis:0016，
CTA轴为axis:0000/0001。上述显示变量名仅帮助人阅读，实际定位取决于各例的fact ID。
应进一步用实际轴extent和起点证明整除余数联合映射，不能仅凭这些公式就宣称矩形完整。

当前 `_rectangular_intervals` 先各维独立检查稠密，再发现两个维度共用同一因素，因而
拒绝精确联合映射。可实现的修复应保留联合绑定，证明完整域/尾块；对真正对角或稀疏
映射保留分片，不能给独立min/max笛卡尔盒。

GLA的部分重叠必须另核覆盖与版本；attention bwd的顺序缺口须列出真实读写及事件路径。
本记录不把这些未知问题归为同一个矩形错误，也不授权补依赖。

## 第二轮：保留具体 frontier 反例

在同一只读进程包装原 `prove_access_frontier`，记录其返回值后原样返回；不改变投影或证明。
attention bwd 的三组首次冲突如下（公开原因列表会合并同类原因，因此两条原因不等于只有两对冲突）：

| 访问对 | buffer及操作 | 原证明返回 |
|---|---|---|
| `access:0048` / `access:0006` | `q_frag`，dynamic_shared `(2,64,128)`；operation:0016 WGMMA读，operation:0002 TMA写 | `unordered_read_frontier` |
| `access:0023` / `access:0027` | `qkt`，fragment `(128,64)`；operation:0009 WGMMA读写，operation:0010 elementwise写 | `unordered_write_frontier` |
| `access:0034` / `access:0043` | `dst`，fragment `(128,64)`；operation:0012 WGMMA读写，operation:0015 elementwise读 | `unordered_read_frontier` |

具体实例端点分别为：

```text
sync:c9de3bb13f2f9998b31bbc2c:access:0048 / sync:7e6f874f62df2b50e4144498:access:0006
sync:1f58566a5f637e408597aa6e:access:0023 / sync:93245ac56800ca3f840acc4d:access:0027
sync:02053b6159ae3e18e6bd53d8:access:0034 / sync:395db7ab965652664b24d7e1:access:0043
```

这些是当前证明器未证明顺序的证据，不等于证明真实 kernel 存在数据竞争。需要继续检查异步完成、
buffer槽位及迭代实例；不能擅自将 WGMMA 当同步完成或给所有同 actor 工作加完成边。
S2几何改进必须保留这些拒绝边界，不能假设相关多维映射修复会同时解决它们。

GLA三组 frontier 调用均返回 `non_equal_overlapping_rectangles`，访问数分别257、137、137。
这里才需要检查部分覆盖/版本分片。现有超过小规模fallback预算的诊断只保存
`access_frontier_unsupported:<reason>`，没有透传具体冲突witness；上述记录补充了只读调查证据，
本轮尚未修改公开诊断接口。

## 代码盘点与下一步

现有 geometry/版本所有者已记录于
`docs/plans/middle-ir-access-sets-design-20260922-cn.md`。后续取证优先：原 B1/B2/B3
五项的大域/稀疏/视图，以及 GLA 部分覆盖和 attention 的具体无序读写对。
只复用有效上下文保存件；若必须重新capture，先确认工具安全及独立设计批准范围。

新建独立reviewer及复用旧空闲reviewer均返回 thread limit，已通知主会话协调。
设计未过审前只补取证和文档，不实施产品。
