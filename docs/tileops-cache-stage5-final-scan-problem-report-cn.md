# Stage 5 TileOps 全仓扫描问题报告

> 状态：独立报告审阅已通过（`REPORT PASS`）；本文保留实施前的问题现场
>
> 扫描日期：2026-09-03
>
> 扫描对象：TileOps 中 191 个代表性 kernel class，每个 class 使用一个官方测试提供的具体参数

## 1. 结论

本轮已经在 H200 上完整运行了 191 个隔离 worker。环境采样为 SM 1500 MHz、HBM 3201 MHz，但没有验证扫描全程的锁频状态。每个 kernel 的原始 JSON、请求级 checkpoint、日志、环境清单和总索引均已保存。扫描器本身的闭包成立，但 Stage 5 暂时不能发布，原因是 137 个历史上能输出 latency 的 kernel class 中有 4 个没有保留下来。

| 结果 | 数量 |
| --- | ---: |
| 扫描的 kernel class | 191 |
| 正式入口完成 profiling | 166 |
| 完整得到 latency | 133 |
| 正式入口返回 partial | 33 |
| TileOps 入口没有提供单一 PrimFunc | 19 |
| 隔离 worker 超时 | 6 |

对于已经得到 latency 的对象，cache/shared-memory 接入覆盖较高：

| 分母 | 实际消费分层内存成本 | 比例 |
| --- | ---: | ---: |
| 133 个 latency kernel class | 132 | 99.25% |
| 145 个 latency request | 140 | 96.55% |

但这里必须同时说明证据强度：140 个被消费的 cache 结果全部是 `cache_approximate`，没有一个是 `cache_complete`。140 个 request 都使用了理想 128-byte 对齐和普通 global load/store 合并访存假设；其中只有涉及 shared memory 的 38 个 request 另外使用了“无 bank conflict”假设。因此本轮证明的是“正式入口能够调用 global-cache 与 shared-memory 成本路径并把结果带入 latency”，不是“缓存命中率已经经过实测验证”。

两部分模型的责任不同：global cache hierarchy 由 adapter 投影成 TileSight `CacheProblem` 并调用 `model_cache()`；shared-memory phase service、证据和成本绑定目前由 adapter 自己实现，不能称为 TileSight 的 shared-memory 模型。

## 2. 扫描合同

本轮没有通过 `op.forward()` 猜测 kernel，也没有把多个 launch 合成一个虚假的 kernel latency。扫描单位固定为 reconciliation manifest 中的一个 kernel class 和一个官方 concrete specialization。

- GPU：NVIDIA H200，GPU 0；
- 环境采样时钟：SM 1500 MHz，HBM 3201 MHz；environment manifest 声明 `clock_lock_state=locked`，但当前生成器直接写入该值，Stage 5 scanner 没有保存锁频命令或持续采样，因此本报告不把“全程锁频”视为已验证事实；
- TileOps revision：`95ba6cae78856ec2f610535fde3d44df198d39e8`；
- TileSight source digest：`229d0ac1b071d8f2e2138033a19aa2ae0bc858d31e531b4f87450733dbd30796`；
- calibration：`h200-sm90a-1500mhz-work-v1`，digest `d5302819e11a7d76919c996fe29c3ab6c58a79f455dc658d614e0a7d5a41bb2f`；
- 单个 profile 预算：700 秒；父进程总截止：760 秒；
- 每个 worker 使用初始为空的 `TILELANG_CACHE_DIR` 和 `TILELANG_TMP_DIR`；worker 内允许 TileLang 正常复用编译结果；
- 191/191 worker 都通过了“初始为空”和“退出后完成清理”的检查；
- 环境中的 `adapter_revision=252462b...` 是最后一次 commit 的身份；精确绑定本次未提交实现的是 `adapter_source_digest=267bab...cbe94`。

扫描期间没有按 kernel 名增加判断。对 6 个超时名称执行 `rg` 检查，`src/` 和 `tools/` 中命中数为 0。

## 3. 冻结证据

| 文件 | SHA-256 | 含义 |
| --- | --- | --- |
| `artifacts/tileops-cache-stage5/formal-full-scan-v5e.tar.gz` | `dc50c62924ddeeae720711a706b600b49cab73b6debe72a471c102e010124036` | 191 个 shard、请求 checkpoint、日志和 index，解压后约 45 MiB |
| `docs/manifests/tileops-cache-stage5-final-scan-environment.json` | `4d6523fde02cdab2ac5e279d8c30fc3036fe2eb6c4dcb0a9c1c664dffd9893e0` | GPU、源码、定标与编译缓存策略 |
| `docs/manifests/tileops-cache-stage5-final-scan-index.json` | `e9aa392e81ab811f08786e9025dfb657e3944d0ec7a4a1e7748550df369ff975` | 191 个 shard 的闭包和清理状态 |
| `docs/manifests/tileops-cache-stage5-final-scan-problem-summary.json` | `e8cebb2717fd315e5f694241d99ad6150b09ad56d2349508ca028ffd8c15db83` | 机器可读的问题摘要；明确标记为 blocked |

正式汇总器没有生成可发布 summary。它按设计以非零状态退出，并给出 4 个历史 latency preservation 失败项。这个失败没有被改写成空结果或 warning。

## 4. 阻断问题一：4 个历史 latency 没有保留

历史 manifest 有 137 个 latency kernel class。本轮保留 133 个，缺少：

1. `tileops.kernels.convolution.Conv2dKernel`
2. `tileops.kernels.convolution.Conv3dKernel`
3. `tileops.kernels.gemm_w4a16.GemmW4A16Kernel`
4. `tileops.kernels.gemm_w4a16_decode.GemmW4A16DecodeKernel`

这 4 个都在 760 秒 worker 截止前没有建立 numeric request plan。因此不能把它们描述为 TileSight 求解超时，也不能从 request checkpoint 恢复 latency。冻结记录的 `stages=[]`，日志只有 TileLang loader 输出，所以当前只能把边界定位到“进入正式 profile worker 之后、写出 numeric plan checkpoint 之前”，不能证明区间内任何一个步骤已经完成：

```text
正式 profile worker 入口
→ [未定位区间：取得/编译 PrimFunc、semantic、schedule、physical、readiness]
→ [尚未到达] numeric request plan checkpoint
→ TileSight 数值求解
```

本轮实现曾移除 full-native readiness 中重复的 `model_native` 调用，使 full-native 数值求解只在正式 model 阶段运行一次。本次冻结的全仓结果仍有上述 4 个 plan 前历史回归，因此该重复调用不是这 4 个问题的充分根因。保留这一边界调整是否合理，应依据“readiness 只验证结构、model 阶段负责数值求解”的职责划分，而不能把它说成已经解决超时。

原始数据中有 132 个 native readiness receipt 标记为 deferred，并有 132 个对应 native numeric result，说明正式全仓路径实际使用了新合同。但 `tests/test_dag_lowering_stage6_official.py` 仍有两处旧的“两次 `model_native` / sentinel probe”断言；本地 CPU 环境缺少 TileSight，这 11 个条件测试被跳过。因此更新断言并在 183 的 TileSight 环境运行相关测试，必须作为实施 gate，不能被 `692 passed` 掩盖。

## 5. 问题二：6 个 plan 前超时

除上面的 4 个历史回归外，还有：

- `tileops.kernels.attention.deepseek_dsa_decode.SparseMlaKernel`
- `tileops.kernels.convolution.Conv1dKernel`

共 6 个超时样本的 `numeric_request_progress` 都是 `not_started`，`plan_digest` 为空，完成和未完成 request ID 都为空。这个状态只说明 plan checkpoint 尚未写出，不能区分取得 PrimFunc、编译、semantic 构建、schedule 构建或 readiness 中的哪一步。父进程为每个样本写出 typed timeout，清理进程组和临时目录后继续扫描，没有阻塞后续 kernel。

下一轮不应增加 6 个名称分支。系统修改应先给 plan 之前的主要边界增加可持久化的开始/结束时间，再用图节点数、region 数和算法复杂度定位不伸缩的通用步骤。报告审阅前不实施这一方案。

## 6. 问题三：33 个 partial kernel

33 个 partial kernel 都进入了正式 profiling 入口，但没有得到完整 latency。下面的计数可以重叠，因为同一个 kernel 可能同时缺少结构证明和工作量：

| 问题 | 涉及 kernel 数 |
| --- | ---: |
| phase 工作量不完整 | 18 |
| 结构证明不完整 | 13 |
| 多个 launch domain 尚未组装 | 10 |
| pointwise 工作量仍含符号 | 9 |
| access order 无法确定 | 7 |
| 访问量仍含符号 | 5 |
| semantic 结构不完整 | 4 |
| 未注册的工作组件 | 3 |
| 不支持的表达式 | 3 |
| transfer 工作量仍含符号 | 3 |
| reduction 工作量仍含符号 | 2 |
| atomic 成本组件不可用 | 2 |
| 编译失败 | 1 |

应按事实缺口处理，而不是按 GEMM、FFT、pooling 等 kernel family 建专用解析器。优先级建议是：

1. 多 launch domain 的正式图组装；
2. 符号工作量和结构证明的统一求值边界；
3. 缺失的通用 work component；
4. 单独的编译失败和 TileOps 入口问题。

具体 kernel 与全部 diagnostic code 保存在原始 shard 中；机器摘要只保留问题发生数，避免复制一份会与原始证据漂移的大表。

## 7. 问题四：19 个 builder unavailable

这 19 个没有进入 adapter 的单 PrimFunc 分析，因此不是 cache projection 失败：

| TileOps 入口形态 | 数量 | 当前处理 |
| --- | ---: | --- |
| opaque | 11 | TileOps 测试没有暴露可分析的 builder/PrimFunc |
| multi-separable | 2 | 一个入口包含多个可分离 kernel；本轮单 kernel 合同不合并它们 |
| multi-inseparable | 6 | 入口无法在当前证据下安全拆成单 kernel |

这些记录仍属于 191 个 class 的 census，但不进入“已有 latency 的 cache 成功率”分母。是否扩展 TileOps entry provider 是独立接入工作，不应通过修改 cache 模型解决。

## 8. 问题五：5 个 cache fallback request

145 个 latency request 中有 5 个没有消费 cache 分层成本：

| Kernel | Request | 原因 |
| --- | --- | --- |
| GQAPrefillDenseFwdKernel | `periodic.primary` | 选中 region 不能完整投影 |
| GQAFwdWsPersistentCausalKernel | `periodic.primary` | phase 合并了频率不同的访存，当前合同没有 guarded frequency |
| DeltaNetDecodeKernel | `native.full_kernel` | 选中 region 不能完整投影 |
| GemmKernel | `periodic.primary` | 选中 region 不能完整投影 |
| GLADecodeKernel | `native.full_kernel` | 选中 region 不能完整投影 |

其中 Gemm、GQA dense prefill、DeltaNet decode 和 GLA decode 的其他 request 仍消费 cache 成本，所以 kernel-class 分母中只有 `GQAFwdWsPersistentCausalKernel` 完全没有 cache consumption。

这 5 个 request 都保留原有 latency 路径，没有被报成 `cache_failed`。下一轮应先解释 region projection 与 phase frequency 的通用合同，再决定是否实现；报告审阅前不修改。

## 9. 当前 cache/shared-memory 结果的含义

本轮得到：

- 140 个 `cache_approximate` request，它们都使用理想对齐与合并访存假设；
- 5 个 `cache_fallback` request；
- 0 个 `cache_complete`；
- 0 个 `cache_failed`；
- 31 个 kernel class、38 个 request 含 adapter-owned shared-memory 分析，共 100 条 phase 记录；这 38 个 request 使用无 bank conflict 假设；
- 631 条 cache finding，其中 572 条 `predicted_issue`、54 条 `not_detected`、5 条 `insufficient_evidence`。

`predicted_issue` 很多不等于模型错误；当前规则按每个 access 的 L2 hit-rate 阈值报告，天然 streaming 的读写也可能低于阈值。不过 572/631 的高比例说明报告筛选能力需要在后续验证中单独审阅。Stage 5 不使用 NCU 数据，因此本轮不能判定这些 hit rate 的准确度，也不能为了降低告警数量修改阈值。

## 10. 已通过的非 GPU 检查

- CPU：`692 passed, 78 skipped, 273 subtests passed`；其中 11 个需要 TileSight 的条件测试被跳过；
- `tests/test_dag_lowering_stage6_official.py` 的两处旧 `model_native` probe 断言尚未迁移，必须在 183 TileSight 环境形成单独 gate；
- targeted Ruff：通过；
- `compileall`：通过；
- request/report contract error：0；
- 191 个 worker 的初始空缓存、临时目录和清理检查：全部通过。

## 11. 建议审阅结论

请独立审阅者逐项判断：

1. 是否接受本轮 191 条记录为完整问题 census；
2. 是否同意 publication gate 保持 blocked；
3. 是否同意 6 个 timeout 的最窄结论仅为“numeric plan 前超时”；
4. 是否同意下一步先增加 plan 前边界的通用计时/复杂度证据，再修改算法；
5. 是否同意 33 个 partial 按事实缺口分组，而不按 kernel family 修补；
6. 是否同意 19 个 builder unavailable 属于 TileOps entry provider 范围；
7. 是否同意 5 个 cache fallback 按 region/frequency 合同系统处理；
8. 是否同意 `cache_approximate=140, cache_complete=0` 必须作为当前能力边界公开；
9. 是否同意报告通过后再实施，实施后重新运行全仓并开启新的独立代码复审。

实施 gate 还必须包括：迁移两处旧 full-native probe 测试并在 183 的 TileSight 环境通过；若要继续宣称“锁频 H200”，需要由环境采集器保存可验证的锁频状态，而不是只写一个常量。

独立审阅同意这一问题分类和实施顺序，并要求保留 33 个 partial、19 个 entry unavailable 和 5 个 cache fallback 的诚实边界。实施、最终全仓复扫和结果见[最终收口报告](tileops-cache-stage5-final-closure-report-cn.md)。
