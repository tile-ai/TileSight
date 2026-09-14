# Source coverage Stage A 独立代码审阅

结论：**CODE PASS**。Stage A 的参与域、执行次数与零 Timing 修复满足已通过的设计，可以进入 Stage B 的细化设计审阅。未发现需要阻断交付的代码问题。

审阅基线为 `5fe53208f260e3da1734a34519745f552832474b`；审阅对象是 `fix/source-coverage-20260914` 上本轮五个生产文件与 `tests/test_source_thread_collective.py`。本次只新增审阅文档，未修改生产代码，也未重跑十四组完整分析。设计依据为 [Stage A 设计审阅](../design/source-coverage-stage-a-review-20260914-cn.md)。

## 实现核对

- `model/semantics/thread_collective.py` 按 CommReducer 的单值结果结构和 lhs/rhs 对象身份识别 sum/min/max。`extract.py` 使用局部 reducer 栈并在 `finally` 恢复作用域，把 reducer 与源 annotation ID 接到 allreduce payload。未知 reducer 保持 unknown，Work 不再默认 sum。
- `model/lowering/thread_collective.py` 先检查单结果和已知 true predicate，再解释参数尾部的参与轴。轴解析沿既有 definition/reference，最终要求作用域内线程变量身份；缺少 axis ID、变量同名或仅依赖该轴的 `tk % 2` 均不构成证明。多结果先拒绝，不会把结果参数误当轴。
- `work.py` 无条件为 allreduce 建立独立参与域，消除外层 `(1,)` 抢占归约域的问题。`thread_collective` domain 标记同时调整执行次数归属：参与线程轴不再重复乘，外层循环和独立线程组仍重复；lifted loop 由执行区域负责。官方 ReduceOp 使用单次 domain，官方 binding 只应用一次 repetitions。
- 对 Simplify 产生的字面量零参与坐标，按单值坐标处理，不占用变化线程轴。当参与轴集合为空时，`domain_kind == thread_collective` 仍启用独立线程组计数。这两处配套修改解决了 1 lane × 2 groups × 3 rows，未回退到所有轴或首轴猜测。
- `operation_costs.py` 在构造零 Timing 前要求完整 binding 集合及有限非负 service，统一修正两处空 `max`。零计算保留 `Timing(0, ())`；unsupported 路径和非法数据拒绝保持独立。访存与 phase/依赖路径未删除。

本轮未改变官方成本表、增加定标或按 kernel 名称分派，也未读取生成 CUDA 或寄存器信息。min/max 的官方 binding 计比较次数且 semantic FLOPs 为零，新测试按官方合同核对，未把比较成本误写成 sum 成本。

## 验收证据

主会话提供的 101 环境执行结果：最终新增测试 **31/31 通过**，包含真实 TIR 和固定官方 TileSight 绑定。此前新增 27 项与相关既有 52 项合计 **79/79 通过**；随后补充的四项官方 sum/min/max/zero 合同已并入最终 31 项。此处复用已完成的远端测试，不声称审阅会话又执行了一遍。

审阅者独立读取本地冻结重放证据目录：

`C:/Users/AG/新建文件夹/tilesight-scan-101-20260911/incomplete-diagnosis/stage-a-results`

四项 `4aeed5f5a2b042c6`、`542a309d7ddc660b`、`af194bdeb1c597b8`、`f508b0e63a04d4ba` 的新 profile 均为 complete，源 TIR SHA-256 均可在对应原冻结失败记录中找到。完整 kernel body latency 均为 **37.1756 µs**。逐项读取 `.compute.json` 后，归约证据均为：

| 项目 | 值 |
| --- | --- |
| 单次参与 domain | `(256,)` |
| Work combine_count | 255 |
| official_repetitions | 1 |
| 官方 binding count | 255 |
| 归约 phase service | `7.560137457044673e-10 s`（约 0.756 ns） |

审阅者还将五个 core 配置、五个 reads 配置和四个 lerp 配置，与 `gqa-bwd-diagnosis/{core,reads,lerp}` 下既有 JSON 对照。十四组的 `results`、`semantic_summary`、`execution_region_plan` 均逐字段一致；这覆盖 GEMM/GQA/Sum/GELU/BMM、三 dtype PReLU、两种 ReLU 和四组 Lerp。比较使用已有 JSON，无额外编译或完整重放。

最终测试代码补齐了设计中的多结果拒绝、缺 axis ID 不按名推断、fold/lift 总量按 multiplicity 一致，以及零计算与官方 memory Timing 组合后保留 DDR service。非法负数/NaN/无穷 service、unsupported 不变零，以及未知 reducer/非真 predicate/派生轴反例均有对应断言。

## 结论范围

本次通过的是 Stage A 的源语义、官方归约成本接入与完整时间恢复。四个历史 GEMV 异常的原记录保持不变；新的 complete 状态存在本轮证据中。Stage B、C 尚需各自设计和实现验收，此审阅不将 Stage A 通过扩展为全仓剩余问题已完成，也不宣称性能误差已校准。
