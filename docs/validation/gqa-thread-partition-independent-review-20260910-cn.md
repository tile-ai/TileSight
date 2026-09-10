# 并列线程分区修复：独立审阅

日期：2026-09-10。独立 session：`review_gqa_thread_partitions`。

## 结论

**PASS：本轮并列线程分区修复通过审阅，可以进入工作量、访问与同步关系的下一阶段。**

未发现需要阻断本阶段的代码问题。本结论只批准“识别逻辑线程执行组并传递 phase 归属”，
不代表新版 GQA 的完整流水、II 或 latency 已完成。

审阅期间未修改产品实现，未运行 GPU、重新定标或全仓扫描。

## 审阅范围与基线

- [修复记录](sibling-thread-partition-fix-20260910-cn.md)。
- [真实 TIR 核对](gqa-dense-ws-ir-inspection-20260910-cn.md)。
- `branch_partition.py` 的并列分支规则及调用接入。
- `actor_projector.py`、`schedule_resolver.py` 的 source actor 归属。
- `vnext_schema.py` 的 actor 后置检查和线程分区访问检查。
- `tests/test_sibling_thread_partitions.py`、`tools/verify_thread_partition_regression.py`。
- `artifacts/gqa-dense-ws-20260910/branch-fixed-final` 与 `regression-final`。

实现差异以 `artifacts/gqa-dense-ws-20260910/baseline-adapter/src` 为基线检查，
没有将整个未提交工作树中的其他修改当成本轮新增内容。

## 架构与规则检查

| 检查点 | 结论与依据 |
|---|---|
| 不按 kernel 类型添加规则 | 通过。入口消费 semantic facts，没有接收 GQA 类名、shape 白名单或时间。 |
| 并列条件不能默认互斥 | 通过。使用线程轴事实 ID 和统一值解析器，有限枚举参与线程；不同分支集合必须不相交。 |
| 条件与作用域 | 通过。仅在相同词法父区域、相同祖先线程轴域内比较；未知条件、空集合、不可绑定轴不生成证明。 |
| 角色由数据交换确定 | 通过。根据 shared/dynamic_shared/tensor_memory 的写读关系确定 producer/consumer/mixed；寄存器策略分支不会单独变为搬运 actor。 |
| 切片处理 | 通过。可求得常量起点及长度的已知不相交区域被排除；不会仅因 Os 名称相同便认定两组 consumer 交换输出。 |
| 逻辑与物理边界 | 通过。source actor 不伪造 physical overlay、thread-group binding 或寄存器事实。 |
| phase 归属 | 通过。所有直接来源 region 均属于同一、唯一分区时才归属；跨分区或嵌套归属不唯一时不强塞给某一组。 |
| 校验一致性 | 通过。解析与校验共享同一分区证明；actor ID 和角色必须吻合。伪造 source actor 有拒绝测试。 |
| 旧入口 | 通过。旧 if/else 推导仍保留，既有 source binding 测试通过；本轮没有借机重写旧证明。 |
| 下游状态 | 通过。新 GQA 仍报告依赖未闭合，不靠取消诊断或补无依据边将结果标成 complete。 |

4096 个 CTA 线程坐标的上限是有界分析限制，不是 GQA 特例。
未求解一般别名关系、未完全统一旧 if/else 的表达式入口，都不作为本阶段新增阻断项。

## 独立复核的实际结果

在本地 Python 3.14 环境重新执行：

```text
python -m pytest tests/test_sibling_thread_partitions.py -q
11 passed

python -m pytest tests/test_source_binding_work.py -q
14 passed

python -m pytest tests/test_vnext_phase3_schedule.py -q
30 passed, 2 subtests passed
```

合计 55 个测试和 2 个子测试通过。未重复执行已有全套测试。

重新解码真实 `branch-fixed-final/bundle.json`，调用当前分区函数与正式 validator：

| 项目 | 独立结果 |
|---|---|
| producer | `control:0002`，11 phases |
| consumer 0 | `control:0008`，71 phases |
| consumer 1 | `control:0036`，72 phases |
| generic | 18 phases |
| bundle validator | `valid=True` |
| 保留的诊断 | `VNEXT_ACCESS_ORDER_UNRESOLVED`、`VNEXT_RESOLVED_SCHEDULE_PARTIAL` |

`valid=True` 表示这一份 **partial 状态的报告自身合法**，不是完整流水已获得证明。

原始 TIR 的 SHA256 重新计算为：

```text
b7c85cfba657ae579fec78807b59d62c786b46835298cfc9351acc8f64ed2474
```

与首次捕获、修复记录相同。当前四个修改模块 `branch_partition.py`、`actor_projector.py`、
`schedule_resolver.py`、`vnext_schema.py` 的文件摘要也分别与 `regression-final/manifest.json` 一致。

对五个保存的回归结果独立读取并比较 `tilesight_periodic` 和 `tilesight_native_latency`，
均与 atomic 修复之后的原始 baseline 完全相等，不只是检查 manifest 中的布尔声明。
回放工具确实先重建 source schedule，再绑定值和运行 TileSight；不是直接返回旧 latency。
本次审阅没有再次跑五例完整回放，更没有重新测 CUPTI。

## 后续阶段的明确边界

以下事项是后续工作，不是本阶段失败：

1. 跨执行组的 shared-buffer 读写表明所需数据依赖，**不单独证明实际 ready/free 握手、槽位复用或异步完成顺序**。
   当前 dependency projector 与 validator 对这类关系的共同处理，不应在下一阶段被误当成全部同步已证明。
2. K/V 的双槽容量、Q 的行切片区别、named barrier 启动与交接、WGMMA wait 的组完成语义仍需逐项解释。
3. 显式 serial 异步循环尚无 periodic region；不能用整个源码顺序的串行时间冒充流水结果。
4. 旧 if/else 路径仍采用既有变量依赖检查，新增并列规则使用轴事实 ID；未来如统一接口，应单独做小范围重构，
   不需为本轮验收扩展成全语言证明工程。

## 完整任务计划的范围核对

[完整流水接入计划](../gqa-dense-ws-pipeline-plan-cn.md) 准确记录了当前 172 phases、260 dependencies、
38 carries、0 periodic region、容量未绑定和 partial 状态；也明确冻结五例回归、旧 Phase 0 问题单独记录。

计划将工作量/访问、同步完成、周期与有限边界、正式 TileSight 入口分开验收，
没有宣称本次 actor 修复已经解决这些问题。当前状态与前置阶段范围核对通过。
本次审阅不预先批准尚未形成的后续具体实现方案。
