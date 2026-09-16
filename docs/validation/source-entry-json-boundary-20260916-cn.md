# 源层参数 JSON 边界修复验证

## 范围与实现

接续[输入比较修复](tileops-entry-value-comparison-20260916-cn.md)的原 23 项容器阻塞，按[审阅通过的方案](../plans/source-entry-json-boundary-20260916-cn.md)修改。

只在 `model/api.py` 新增 `_model_json_parameters`，通过既有 `canonical_json` 和 JSON 解码深复制入口数据。PrimFunc 模型入口统一转换参数及 specialization；file 入口在 KernelEntry 校验和 resolve 之后转换，模型调用和最终 entry 记录都使用普通 JSON 副本。

没有放宽 KernelEntry 或 WorkEvidence 的合同，没有修改 input_values 的既有校验，没有使用 `default=str`，没有修改语义、工作量、调度、成本算法、kernel 或测例输入。

## 测试与审阅

- 新边界测试 9 项，加前轮入口比较测试 17 项：本地 **26 passed**。
- 本地其余相关合同/工具测试：**57 passed, 16 skipped**；跳过项需要官方 TileSight 环境。
- 183 同一组测试（含新增测试并提供固定官方 TileSight）：**99 passed**，无跳过。
- 独立 session `semantic_closure_design_review`：**DESIGN PASS / CODE PASS**，另跑 **26 passed**；模型重跑后独立核对全部结果、四代表精确回归、表内数值及证据摘要，最终验证报告 **PASS**。

测试覆盖嵌套冻结对象、对象与数组层次、顺序和标量类型、摘要不变、调用方数据隔离、真实 WorkEvidence 构造、标准 JSON 写出、非法输入拒绝、两入口接线，以及冻结 input_values 通过原解析合同后的普通 JSON 记录。

## 模型重跑条件

基线 `e4569bed9f86059064e36221a2f7d8f14b03222b` 加前轮工具比较修复与本轮 API 修改。183 隔离目录：`/home/ang.gao/source-json-boundary-20260916-l8aRcd`。

TileOps `ec7637d9bc886aceb861a4c99782ac9b42c614cf`，TileLang v0.1.12，TileSight `48e4158459bee5df830ae4ab7dda541edaa3dc4d`；使用 `tilesight-tl012` 环境。原参数、原 case ID，正式 `tools.tileops_cases.batch --model-only`。隐藏 GPU、禁用 TileLang 缓存，不执行 GPU、NCU 或 CUPTI。

选择范围为上轮 A/B 两类共 23 项，另加 GEMM、GQA、Sum、GELU 四代表例。`results/batch-request.json` 保存选项；`results/results.json` 保存逐项完整测例和各阶段状态；日志和产生的 profile 均保留。旧运行目录不覆盖。

本轮已结束：27 项中 **25 项完整、2 项语义不完整**。其中四代表例全部通过；原 23 项容器问题全部消除，**21 项新增完整 latency**，2 项暴露后续语义阻塞。两类原始容器异常在全部日志中均出现 0 次。成功项均通过现有完整性与有限正 latency 检查。

逐项对比上一轮 results 中完整的 case 记录，23 项参数和输入均未改变。

累计已验证模型覆盖由 **215/272 增至 236/272（约 86.8%）**，剩余 **36** 项。此数为历史扫描与定向验证合并，不是修改后全仓重新扫描。没有比较 CUPTI，不据此宣称预测精度通过。

## 四代表回归

逐项读取上一轮 `/home/ang.gao/semantic-closure-20260915-525Nzu/stage-b-regression/` 与本轮 profile：四项 `semantic_summary` 和整个 `results` 对象均完全相同，latency 原始浮点值未变。来源目录及派生摘要不作为数值回归相等条件。

## 逐项结果

单位为 µs，表内保留六位小数；原始 seconds 保存在结果 JSON。这里只展示模型输出，不是实际测量。

| Case ID | 本轮结果 | 模型 latency（µs） |
|---|---|---:|
| `gemm-ws-f16-8192` | 完整 | 2191.467054 |
| `gqa-ws-f16-s8192-h16-kv4-d128` | 完整 | 817.974222 |
| `sum-simple-f16-8192x8192` | 完整 | 36.049200 |
| `gelu-regcopy-bf16-67108864` | 完整 | 71.231390 |
| `rope-position-ids` | 完整 | 0.960328 |
| `topk-selector` | 完整 | 10.633024 |
| `moe-align-count` | 语义不完整 | — |
| `moe-align-scatter` | 完整 | 0.084504 |
| `moe-align-small` | 完整 | 5.527089 |
| `moe-contiguous-tight-scan` | 完整 | 1.111331 |
| `moe-contiguous-parallel-prefix` | 完整 | 3.487548 |
| `moe-contiguous-parallel-scatter` | 完整 | 0.263765 |
| `moe-contiguous-aligned-scan` | 完整 | 8.446884 |
| `grouped-gemm-nt-m8192-g8` | 完整 | 2.911459 |
| `attention-paged-prefill-plain-q8192-cache8192` | 完整 | 11112.005347 |
| `attention-paged-prefill-fp8-q8192-cache8192` | 完整 | 11001.810980 |
| `attention-paged-prefill-rope_append-q8192-cache8192` | 完整 | 16.040105 |
| `attention-paged-prefill-rope_fwd-q8192-cache8192` | 完整 | 17403.594023 |
| `attention-paged-decode-nosplit-k8192` | 完整 | 158.616235 |
| `attention-mha-paged-decode-nosplit-k8192` | 完整 | 192.162392 |
| `attention-varlen-s8192` | 完整 | 2408.991514 |
| `attention-sliding-varlen-s8192` | 完整 | 1652.902882 |
| `attention-dsa-ws-decode-q1-k8192` | 语义不完整 | — |
| `attention-dsa-basic-decode-q1-k8192` | 完整 | 5.726577 |
| `attention-nsa-compress-s8192-h16-d128` | 完整 | 145.861000 |
| `attention-nsa-topk-s8192-h16-d128` | 完整 | 463.477670 |
| `attention-nsa-selected-s8192-h16-d128` | 完整 | 17.813689 |

## 剩余两项：仅记录，未修改

- `moe-align-count`：`semantic_facts_partial`。46 phases、41 dependencies，源层语义事实未完整，kernel latency 为 null。
- `attention-dsa-ws-decode-q1-k8192`：`unresolved_dependency_order`。94 phases、134 dependencies、15 carries；native 记录 `async_projection_pending`，显式同步尚不满足完整有限同步证明，kernel latency 为 null。

两项现在均能正常产生 JSON 报告，并明确拒绝完整模型输出。不能为了跑通而删除依赖或绕过语义检查。

## 本地证据

完整结果已复制到仓库外 `../source-json-boundary-results-20260916/`；四代表旧基线保存在 `../source-json-boundary-baseline-20260916/`。保留完整测例、参数、输入、模型 payload 和日志，未覆盖旧结果。

SHA-256：

- `results.json`：`5f73646f9e588015a49d86f18c22406236feb0bcbef30c65aee424d952205ca9`
- `batch-request.json`：`9c2234ee98bd92c5aae3f703ceb656c62aa1a3900b5515042971eda24850aea7`
