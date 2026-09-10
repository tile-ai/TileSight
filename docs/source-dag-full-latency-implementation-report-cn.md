# SourceDAG 完整延迟路径实施报告

> 状态：实现与验收门禁通过，等待最终独立代码复审
>
> 目标设备：NVIDIA H200
>
> TileSight 基线：`48e4158459bee5df830ae4ab7dda541edaa3dc4d`

## 1. 本轮完成了什么

本轮打通了不读取 CUDA、PTX、cubin 或 SASS 的完整分析路径：

```text
Python kernel factory
  → get_tir()
  → TIR Simplify（保留原始/分析用 TIR 和版本证据）
  → semantic facts
  → 变量定义与引用索引（求值追溯与工作量归属分开）
  → SourceDAG
  → source Work
  → TileSight 官方 H200 操作时间
  → TileSight 周期与有限区域模型
  → static grid waves 或 persistent CTA 工作分派
  → kernel-body latency
```

正式结果不使用本项目以前建立的本地定标模型，也不调用 FA3 整体模型来代替通用 DAG。GEMM、
普通 Attention 和 GQA 都从同一条 SourceDAG 路径进入 TileSight。

2026-09-09 补充：表达式仍由 `KernelPlan.expressions` 唯一保存，局部定义由
`variable_definitions` 记录；作用域绑定使用 TIR Var 身份。正式报告新增 `source_normalization`
和 `semantic_values`，供审计规范化过程、活跃定义、引用及计算归属。设计及旧表处理见
[变量定义与引用表计划](semantic-variable-table-plan-cn.md)。

## 2. 对外接口

Python 文件入口：

```python
from tilesight_for_tilelang.source_profile import profile_source_file

profile = profile_source_file(
    "kernel.py",
    function="make_kernel",
    factory_args={"seq_len": 8192, "num_heads": 16},
    specialization={},
    tilesight_source_root="/path/to/TileSight",
)
print(profile.payload()["results"]["kernel_body_latency"])
```

已经持有 `PrimFunc` 时，可以调用 `profile_source_primfunc()`。安装 wheel 后也可以使用：

```text
tilesight-tilelang-source FILE:FUNCTION \
  --factory-args @shape.json \
  --tilesight-source-root /path/to/TileSight \
  --output report.json
```

CLI 只是 Python API 的文件入口；`report.json` 是唯一结果通道。

## 3. static grid 的处理

对普通 GEMM、Attention 和 GQA，adapter 从 semantic launch 读取逻辑 grid、block 和循环次数，建立
完整有限区域。每个 phase 的计算量和访存量交给 TileSight 官方 H200 函数得到 `Timing`，周期循环交给
TileSight 求资源顺序端点，最后按照 H200 的 SM 数计算完整 wave 和尾 wave。

每个有限 occurrence 和它实际使用的 `Timing` 使用同一个 ID，并通过集合相等的后置条件检查，避免
区域树和计费记录错位。

当前 8192 规模结果如下。这些数字用于证明正式路径已经产生有限结果，不代表已经完成 CUPTI 精度
验收。

| 测例 | SourceDAG phase | kernel-body latency | waves |
|---|---:|---:|---:|
| GEMM 8192×8192×8192 | 6 | 2422.889–2567.948 µs | 32 |
| MHA，seq=8192，heads=16 | 23 | 1179.338–1403.278 µs | 16 |
| GQA，seq=8192，heads=16，kv_heads=4 | 24 | 1179.338–1403.278 µs | 16 |

GQA 与 MHA 当前结果非常接近；GQA 特有的索引算术仍在 SourceDAG 中单独保留并计费，因此机器精度下
不再完全相同。跨 CTA 的 GQA 缓存复用仍受固定 TileSight 版本的表达能力限制。

## 4. persistent Attention 的处理

persistent fixture 从 source facts 恢复出：

- 132 个物理 CTA；
- 256 次有序 assignment；
- 每个 assignment 的两个 query-block sub-work；
- 16 个 `loop_range` 工作类；
- first、steady-middle、tail 和 finalize 的有限 occurrence；
- producer 与两个 consumer 的同一 sub-work DAG；
- 双缓冲 acquire 到每个 consumer 的独立 credit 归还约束。

每个工作类的 first 和 tail 分别建立一轮有限融合 DAG；有 steady-middle 时由 TileSight 求周期 II，
没有 steady-middle 的短类由 first 与 tail 两个有限 DAG 顺序组成。KV=2 时，同一 source phase 在两轮
中拥有两个不同 occurrence，并分别使用本轮参数上下文计算 Work 和 `Timing`，不会再按 source phase
ID 去重。

TileSight 当前没有直接接收 persistent CTA assignment 队列和跨 sub-work actor 流水的公开接口。
因此最后一层采用明确记录的保守串行组合：

- `tl.wait_wgmma(0)` 只证明当前 consumer 的 tensor queue 已排空；
- 它不证明 producer、两个 consumer 和 store 在边界共同排空；
- sub-work 证据范围记为 `local_tensor_queue`；
- assignment 证据范围记为 `source_control_order`；
- 两者的 `source_proves_full_drain` 都是 `false`。

这项组合不产生新 phase cost，只组合 TileSight 已经给出的有限 sub-work 时间。报告不会把它描述成
真实硬件流水的源码证明。

## 5. 分支、缓存和搜索证据

条件分支使用 semantic lowering 库中的纯 `prove_branches()` 入口。该入口只证明双槽等价分支并给出
分支策略；它不重建 phase、dependency、carry、pipeline buffer 或 persistent region，也不调用旧
cost/readiness 路径。

当前 persistent fixture 中的 11 组双缓冲等价分支，每组只选择一个代表 phase 计费；未选择分支仍以
结构化证据保留。无法求值、无法证明等价且确实包含工作的分支会返回不支持，不会把两支相加。

整 kernel 场景只允许来自 launch 前可证明不变的参数条件，并必须保存正向证明。依赖 loop/thread
轴、BufferLoad、effect call 或未知表达式的条件都不能生成场景。`TopkSelectorKernel` 的 11 组核心
条件读取运行时 shared-memory 数据，因此它们保留在递归语义树中，scenario 数为 0。该 kernel 的
语法含 persistent loop，但不满足 Attention CTA-assignment 的结构合同；预先建立的 typed plan 因而
选择 `serial_source`，由官方 TileSight Timing 与递归 RegionIR 得到 0.3014 µs 的保守组合结果。
真正的 persistent GQA 有 9 条 loop 结构证据并选择 `native_assignment`。路由在调用组合器前完成；
组合器抛出的结构异常不能触发另一条路径。

局部 cost 缓存的键来自完整 source Work 摘要，包括操作、访问、数据类型、shape、向量化和已求值的
条件上下文；不能仅凭分支真假复用成本。

结果还保存 first、middle、tail 各段的 boundary anchor、有限展开上限、搜索配置、搜索是否穷尽以及
best/worst resource order。当前搜索使用有限 beam，若 `search_complete=false`，报告只称其为已搜索
合法顺序中的两个端点。

## 6. TileOps 全仓闭环

冻结的 TileOps 清单包含 226 个 kernel 类，其中 191 个有可运行的官方代表测试。扫描在测试首次调用
kernel 时截获对象，并在执行 kernel 前停止：

| 处置 | 数量 |
|---|---:|
| 能取得唯一 PrimFunc，并完成 SourceDAG 和官方 TileSight 时间 | 172 |
| TileOps 入口没有暴露唯一 PrimFunc | 19 |

172 个结果全部满足：

- 语义树完整；
- 每个 semantic operation 恰好有一个 Work 处置；
- 每个 semantic access 恰好有一个内存处置；
- 每个执行 phase 都有与实际 TileSight 输入一致的 Timing；
- `model_native()` 返回有限正的 kernel-body latency；
- 没有读取 CUDA、PTX、cubin、SASS，没有执行 device query，也没有使用本项目定标包。

这不是只检查 172 个最终数字。证据生成器逐项核对并闭合了 2578 个 semantic operation、3733 个
semantic access、3019 个 source phase 和 3334 个拓扑事实；这些事实最终产生 4351 条 TileSight
官方资源绑定和 3609 个实际提交的 `Timing`。每一类集合都要求 ID 完全相等，并重新计算资源时间与
总时间，缺项、重复项或无法复算都会使清单生成失败。

此前严格访存账本发现 14 个 kernel 中存在“访问事实没有 operation owner”的情况。这些主要是 barrier、
scalar-state、local 以及少量位于控制表达式中的 shared-memory 读取。修复没有把它们强行归类成某种
kernel：schedule action 原本已经为独立 access 保留 phase；访存层现在直接使用这个 phase、相同 Work
轴和相同整数求值规则。shared/global 访问进入 TileSight 带宽服务，其余访问保留明确的
`local_no_service` 处置。

机器可读结果由
[`build_tileops_source_only_coverage_evidence.py`](../tools/build_tileops_source_only_coverage_evidence.py)
从四个原始扫描分片确定性生成，并保存在
[`tileops-source-only-latency-stage6-summary.json`](manifests/tileops-source-only-latency-stage6-summary.json)。
四个原始分片也作为
[`tileops-source-only-latency-stage6-raw.tar.gz`](manifests/tileops-source-only-latency-stage6-raw.tar.gz)
归档，其 SHA-256 为
`e2e7b8484f008635048ebc826ee4c73d5ddb2db0a536a4cd39d44732bbf03817`。正式扫描还校验了实际导入的
adapter Python 源树摘要，并要求 TileOps 与 TileSight 实际 Git checkout 分别处于指定提交且
tracked worktree 干净。

## 7. 验证结果

最终验证包括：

- TileOps 全仓四分片：`48 + 48 + 48 + 47 = 191` 个 pytest case 全部通过；
- 全仓处置：`172 latency_complete + 19 entry_unavailable`，无 scanner exception；
- 使用同一批原始分片重建正式清单，文件 SHA-256 两次均为
  `70517c4e3f2862dffddd65a3c163d6a7256488cd2b3ce1d8085d3f9baf898372`；
- 172 个完整结果全部为有限正数，phase Timing 数量范围为 2–803；
- 当前 source binding、建图、调度、cost 与覆盖合同以及正式证据：全部通过；
- 183 H200 官方 TileSight 合同除已由全仓覆盖的 persistent 深度项外：`22 passed, 1 deselected`，19 个子测例通过；
- 全仓扫描包含 persistent GQA 的完整上下文建模，且该入口为 `latency_complete`；
- 安装后 8192 GEMM、MHA、GQA CLI：全部 `complete`；
- 安装后 TileOps GEMM、dense GQA、FFT、Conv2d、LogSumExp、GELU：`6 passed`；
- Linux wheel 构建：通过；
- 新建隔离 venv 安装 wheel、确认从 `site-packages` 导入并运行 CLI：通过；
- Ruff：通过；
- Python compileall：通过；
- `git diff --check`：通过。

最终 wheel 的 SHA-256 为
`a65a6f1268def3d34c9d1354cbcc89f6454d6907435de485b5eb5b5629e44fc4`。persistent 深度入口只保留
一份，不在多个 gate 中重复展开，以免同一项七分钟级搜索被反复执行。

同一 wheel 在本地 Windows 工作区构建时，setuptools 复制随包数据遇到旧版路径长度限制；Linux 权威
构建和隔离安装均已通过。这是本地文件系统路径限制，不是 Python 包内容或入口失败。

较宽的全测试组合结果为 `941 passed, 93 skipped, 17 failed, 15 errors`，另有 279 个子测例通过。
其中 14 个稳定失败和 15 个 setup error 均来自旧 Stage-A/Stage-B producer digest、旧定标与实验清单、旧 R1
扫描快照或 Windows 换行敏感的冻结文件；它们验证的是已经退出的生产源文件必须继续保持旧哈希，
不属于 source-only 入口的行为失败。另有 3 个 CLI 测试在这次全量运行中短暂失败，立即单独重跑为
`3 passed`，未能复现。本轮没有重写历史清单来换取全绿。正式 source-only 合同、
wheel、官方 H200 合同和全仓 gate 均通过；旧断言作为 legacy 退出清单留待后续删除或归档。

## 8. 当前边界

本轮交付的是 source-only 的可执行模型路径，不是实测精度结论：

- 不读取 CUDA 编译产物；
- 不查询设备；
- 不使用本项目本地 microbenchmark；
- 不执行 CUPTI 对比；
- 不处理多 kernel 算子；
- persistent 跨 sub-work overlap 仍以公开的保守组合代替；
- GQA 的跨 CTA 缓存复用能力受当前固定 TileSight 版本限制。

这些限制都进入结构化结果或文档，不通过隐藏 fallback 改变正式 latency owner。
