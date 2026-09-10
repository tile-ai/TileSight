# 源码工作量与循环次数修正：独立设计审阅

日期：2026-09-10。审阅对象：`source-work-count-correction-plan-cn.md` v0.1 → v0.2。

## 最终结论

**DESIGN PASS，可以按 v0.2 实施。** 第一轮的两个阻断项已在第 3.2、3.3 节补齐，
复核没有新增阻断项。这是设计验收，不代表修改后的工作量或 latency 已通过代码验收。

v0.2 的变化明确且足够：

1. cache 正式 source 入口接收 Work 已算出的逐 access 单次 bytes；数量、access/phase/operation
   关联及账本进入请求摘要。不会把 whole-axis ledger 直接假装成旧 domain-factor ledger。
   缺失或冲突不会回到旧推导，独立 cache 输入的兼容保留不影响正式入口。
2. typed 操作保留固有 shape，Work 内重复在官方操作绑定处累计；证据同时记录官方单次 service、
   次数和最终 service。pointwise 已计入的 histogram 不再次乘入，修复穿透到实际 TileSight 输入。
3. 线程域使用 region 祖先关系；正确指出 `access.enclosing_axis_ids` 不是完整线程祖先，
   不以“没有 parallel”作为所有复杂线程谓词的充分证明。
4. finite 地址推进的缓存复用近似被明确保留为限制；没有把本轮扩大成缓存模型研发。

实施验收时，将 Work 内循环与 finite 外循环放在同一个小型混合用例中，同时断言最终
bytes 和官方 Timing 即可验证最重要的交叉边界；可以并入已有合同测试，不需要新建一轮大 gate。

以下保留第一轮审阅记录，便于追溯。

## 第一轮结论

**需补充两个接口约定后再实施。** 方向正确，修改范围合理，无需扩大为新成本模型或新解释器。
本审阅只读核对当前代码和扫描记录，没有修改实现，也没有重复运行 GPU 扫描。

### 1. 现有 multiplicity 字段不代表两边合同已经兼容

代码依据：

- `source_work.build_source_multiplicity_ledger` 生成 `slice_spec={kind: whole_axis}` 的轴级记录。
- `cache_projection` 的通用投影在约 813–947 行查找的是包含
  `operation_id/domain_id/dimension` 的 Work 记录，只识别 periodic 排除因子。
- 同一处 `domain is None` 的访问不执行上述账本检查，可能继续把 finite 等轴乘入 payload。
- `memory_costs.bind_source_memory_costs` 当前确实没有将账本传入请求。

因此不能只增加 `multiplicity=source_work.multiplicity`。方案应确定：由同一份操作级计数结果
给出 phase-local payload 与轴来源；轴级记录说明外层由谁消费，访问/操作投影不再按另一套规则重算。
可以扩展现有数据类型或形成其派生视图，不需要第二份独立轴表。必须覆盖 domain 缺失但访问有完整祖先的情况。

验收增加一个混合例即可：同一操作同时有 Work 内循环、finite 外循环、线程映射、typed tile 维度，
cache auto 与 no-reuse 的逻辑请求 bytes 相等；外层只重复一次；读取地址事实不因排除因子被删除。
periodic/persistent 的控制例也应确认未被错误保留在单次 payload 中，不需要额外全仓 gate。

### 2. 数量必须穿透官方操作构造，不能只修改 Work 的 flops

代码依据：`operation_costs.py` 的 contraction 使用 `tl.work.shape` 构造官方 MatmulOp；
reduction 使用 `tl.work.domain_shape/reduction_axis` 构造官方 ReductionOp。
两者不是直接把 `LogicalWorkSpec.flops` 当成官方输入工作量。

方案需明确外层 Work 次数如何随单次操作穿过这个接口：保持固有 tile shape，
通过明确的重复组合或重复绑定应用次数，不能扩大 M/N/K 冒充不同大小的 tile。
compute attrs、每条 access 和 TileSight service time 必须使用同一因子。
具体实现可自行选择，但 gate 应检查官方 Op/binding/Timing 的最终数量，而非只检查中间 flops。

## 已通过的设计部分

- 不按 kernel 类名路由；`_primitive_axis` 与访问的 `enclosing_axis_ids` 已提供区分固有 tile 和外层循环的事实基础。
- 不把 threadIdx 全局计入 Work；显式标量操作和 collective tile 分别解释，避免 GEMM/Attention 乘线程数。
- 不调整 TileSight 吞吐、利用率、cache 参数；CUPTI 仅复用为对照，不作为修复系数。
- TopK 的状态递推和调度问题单列，不把它们偷偷纳入本轮计数修正。
- 一次设计审阅、一次实施审阅，针对受影响模块和代表测例验证；不反复执行全仓 GPU 扫描。
- 未受影响 GEMM/Attention 的 Work、Timing、II、latency 保持不变；如确定原有计数也错，必须给出独立算式。

## 非阻断范围说明

当前 cache 的 `inner_iterations` 来自 periodic annotation；地址 Projection 主要保留 block 轴依赖。
去掉 finite 因子的 payload 重复，不意味着自动获得有限循环地址推进的精确缓存复用分析。
本轮应保留地址事实并披露这种近似，不承诺重建 cache 模型；若实现要求扩大到该项，先更新方案。

线程子域中的已知谓词仍需遵循现有支持边界。不能证明参与线程范围时如实报告，
不按 CTA 线程数硬乘，也不要求本轮建立任意谓词求解器。

## 复核范围

第二轮仅复核 v0.2 对上述接口和边界的补充，结合第一轮已读的实际消费者代码判断可实施性。
没有重复执行模型、GPU 或全仓扫描；实现完成后仍需执行方案中的代表测例和独立代码审阅。
