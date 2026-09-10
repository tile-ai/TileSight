# Atomic 执行次数修正与验证

日期：2026-09-10。范围：Python/TIR → semantic Work → 官方 TileSight DAG。

## 1. 修改内容

修正的是逻辑执行次数，不是 atomic 争用或硬件吞吐模型。

旧逻辑根据操作参数是否依赖线程轴、是否访问 local buffer，判断是否乘线程数。
这不适用于 scalar atomic：即使所有线程使用相同地址、相同增量，每个参与线程仍执行一次读改写。

现在使用下列规则，不识别 kernel 类别、不读取 CUDA/PTX/SASS：

| 情况 | 规则 |
| --- | --- |
| 每线程 scalar atomic | 乘参与线程数；相同地址不合并操作次数 |
| 已知条件，如 `tid == 0` | 根据条件筛选线程，只计满足条件的参与者 |
| 多维 thread domain | 联合计算各线程轴及条件，不只处理 threadIdx.x |
| Parallel 或 tile atomic | 保留已有逻辑元素数，不再乘整个 CTA 的线程数 |
| intrinsic domain 已包含线程轴 | 该轴不重复计数 |
| 返回旧值的 atomic | 保留既有返回表达式及定义引用；不因引用返回值再执行一次 atomic |
| 数据相关条件尚不能求值 | 记录该操作可能执行的线程数上界；不声称精确参与数 |

普通循环次数仍由既有 Work/finite-loop 分工处理。线程倍率与读写服务请求量同时更新，
不把“相同目标地址”解释为只需要一次原子操作或一次逻辑访问。

## 2. 实现边界与解释字段

- `lowering/work.py`：scalar atomic 不再依赖操作数是否包含线程变量来决定线程倍率。
  现有逻辑域识别继续排除 Parallel/tile 的重复计数。
- `workload_values.py`：新增 `at_axis_values()`，以 axis fact ID 查询具体线程坐标下的条件。
  复用原有表达式、定义引用与输入值解释器；不新增按变量名称猜测的求值路径。
  查询不改写共享索引，不把某一线程的值带入后续线程。
- 条件计数保留已有范围证明；可拆开的合取条件分别检查，因此未知数据条件不会抹去
  `tid == 0` 等已知限制。没有有限值范围的子条件保留为未知，不逐线程模拟整个算法。
- `operation_costs`、官方吞吐表和 DAG 调度代码未因本次修复而修改。

新增 Work 属性包括：

| 字段 | 含义 |
| --- | --- |
| `tl.work.participating_threads` | 此操作每次执行的参与线程数，或明确标识的上界 |
| `tl.work.thread_domain_size` | 筛选前的线程域大小 |
| `tl.work.participation_certainty` | `exact` 或 `upper_bound` |
| `tl.work.participation_policy` | 按已知条件筛选，或保留全部可能参与者 |
| `tl.work.participation_evidence_ids` | 控制节点及条件表达式的来源 |
| `tl.work.execution_multiplier` | 实际用于工作量和访问量的倍率 |

这些属性由既有 `OperationProjectionEvidence.source_attrs` 输出；计算与访存的 WorkEvidence
公式也保存相同倍率。WorkEvidence 的 `exact` 按既有合同表示所选 Work 的确定性计算，
是否为真实执行次数的上界必须同时看 `participation_certainty` 和对应公式，不能忽略它们。

`ideal_atomic_without_contention` 假设继续保留。这不是精确的 atomic 硬件延迟预测。
未给每个 kernel 调整系数，没有用 CUPTI 回填成本。

## 3. 真实 TopK 回放

测例：`4fa795f3ed9ca01f`，batch=4，seq_len=8192，seq_len_kv=1024，topk=32；
BLOCK_SIZE=1024，RADIX=256，SMEM_INPUT_SIZE=4096。
显式输入 starts 为 0、ends 为 1024，shape 均为 `[4,8192]`。

使用此前真实捕获并完成输入绑定的 semantic bundle，不重新获取 kernel，也未重新测量 CUPTI。
TileOps 固定版本 `95ba6cae78856ec2f610535fde3d44df198d39e8`；
官方 TileSight 固定版本 `48e4158459bee5df830ae4ab7dda541edaa3dc4d`，使用官方 H200 定标。

| 项目 | 修正前 | 修正后 |
| --- | ---: | ---: |
| 第一处 atomic 每轮逻辑调用数 | 1 | 1024，条件可证明，精确计数 |
| kernel 主体预测 | 3246.727717 µs | 3400.388909 µs |
| 相对此前 CUPTI 4878.124 µs 的误差 | -33.443108% | -30.293102% |

另外六处 atomic 也不再漏掉线程倍率，但数据条件未全部求值，仍为每操作上界。
其中已在 Work 内计入循环的操作，逻辑元素数包含原有循环次数，不应把最终数字再次乘同一循环。

**结论：已纠正已确认的线程执行次数漏计，但没有解决 TopK 的全部时间误差。**
没有为追平误差加入争用系数。数据相关分支的联合执行情况及 atomic 的实际资源服务成本，
留作后续问题；各操作上界不代表存在一条执行路径会同时达到所有上界。
Engram 循环地址的缓存问题按用户要求不处理。

## 4. 不退化验证

从 frozen semantic bundle 重放正式 Work、周期 DAG、finite/native 时间组合：

| 测例 | kernel 主体预测 / µs | 与修正前比较 |
| --- | ---: | --- |
| GEMM，8192³，`89fb6fdbc806d77f` | 2417.244441 | 完整 periodic/native payload 一致 |
| GQA，seq_len=8192，`af789b3a82ecc22f` | 563.404612 | 完整 periodic/native payload 一致 |
| ReLU，67108864 元素，`68c498f3aa727601` | 75.163833 | 完整 periodic/native payload 一致 |
| Reduce，128×8192，`5d6f01d7c8f3ce50` | 1.369394 | 完整 periodic/native payload 一致 |

五个测例的输入值求解与捕获结果一致；TopK 的 native 结果按预期改变。
本次验证不宣称以上各测例的模型误差均已达标。

CPU 合同测试命令：

```text
python -m pytest tests/test_atomic_execution_counts.py tests/test_source_work_counts.py tests/test_workload_values.py tests/test_dag_lowering_stage4_work.py tests/test_semantic_values.py tests/test_source_binding_work.py tests/test_source_report_rendering.py -q
```

结果：86 passed、25 skipped、7 subtests passed。跳过项涉及可选 TileLang/后端依赖，未记为通过。
另外设置正式 `TILESIGHT_SOURCE_ROOT` 后运行 atomic 与官方 capability 测试：23 passed、14 skipped。
其中 atomic 的 19 项测试全部通过，包含官方接口实际收到 1024 次工作量且服务时间同比变化的验证。

最终模型重放命令：

```text
python tools/replay_source_count_reference.py --references artifacts/workload-values-20260910/final-v2 --output artifacts/atomic-count-20260910/final-replay
```

本地证据目录：`artifacts/atomic-count-20260910/final-replay/`，保存逐测例结果及源码哈希清单。
`replay/` 是初次验证快照，不覆盖它；`final-replay/` 是最终代码验证。

- 最终 manifest SHA256：`897229668a013a0c2534c08c371754d26bb81c5070bc3c7a33768a89eed06ec4`。
- `lowering/work.py` SHA256：`7b12c424330c8ea4c52fea67f913c39557f54eb156529f19c67d8ac12459c8b8`。
- `workload_values.py` SHA256：`aa529854aecd280814d751ba3bed2901f183a7ff4640d37b1a889a7f0e240ea6`。

本轮未修改报告实现；报告补齐计划由独立 session 处理。未 commit 或 push。
