# 历史执行路径清理：实现与验证

冻结基线：`5fe53208f260e3da1734a34519745f552832474b`。独立分支：`refactor/remove-historical-paths-20260914`。
工作在独立 clone 中完成，没有修改原开发目录，也没有合并新功能、采集 CUPTI/NCU 或 push。

设计及审阅：[计划](../design/history-cleanup-plan-20260914-cn.md)、[设计审阅](../design/history-cleanup-design-review-20260914-cn.md)、[代码审阅](../design/history-cleanup-code-review-20260914-cn.md)。逐文件恢复路径及混合测试删减见[删除清单](../design/history-cleanup-removal-manifest.json)。

## 1. 清理后的正式路径

`profile_source_file / profile_source_primfunc → model.frontend.semantic → semantic/graph/values → Work → 官方 TileSight 吞吐与 cache 接口 → Timing / DAG → 报告`。

- 从旧 `model/bundle_api` 原样搬出 `_as_primfunc`、`_snapshot_and_census`、`analyze_semantic_primfunc_vnext`。独立审阅确认三个函数 AST 不变；旧模块只保留 semantic 兼容引用。
- 删除旧 `profile / profile_primfunc / profile_tilelang_kernel`、`tilesight-tilelang` 命令、compiled orchestration、CUDA/二进制 extractor、自测 cost provider 和定标包。正式命令只有 `tilesight-tilelang-source`。
- 保留 source 真正调用的 `model/lowering/work`、cache 投影、TileSight 后端以及共享 codec/数据合同。不能因为模块名含 lowering 或 calibration 字段就删掉当前实现。
- GPU 注册表移除旧自测 pack ID/锁频的默认绑定；容量数据类型原样迁到 `contracts/architecture.py`，硬件上限与正式 source 的官方 H200 配置不变。这是历史元数据退出，不是切换模型频率。
- 保留旧报告的数据解码能力，不保留旧模型执行器。报告和 runtime 合同未改变。
- TileOps 桥接仍捕获同一个 `Kernel.__call__`；正式 worker 安装 source 回调。旧默认 compiled profile 分支明确拒绝，不静默转接。测试验证回调安装、实际 dispatch 与恢复。
- 旧实验中的共享 semantic fixture 单独迁出，函数 AST 保持相同。自测拟合器、pack 生成器、旧 profile 实验及专属计划真正退出，不复制一份 archive。

模型公式、工作量、访存假设、驻留策略和正式 source 分析默认参数均未修改。公开示例仍只有 WS GEMM、GQA、Sum、GELU。

## 2. Source 模型重放

101：Python 3.12.12、TileLang 0.1.12、TileOps `7435f741`、TileSight `48e4158459bee5df830ae4ab7dda541edaa3dc4d`。全部设置 `CUDA_VISIBLE_DEVICES=''`，仅重新构造高层 TIR 和调用官方模型，没有 nvcc、GPU kernel 或实测。

| 配置 | 模型 µs | 对比冻结结果 |
|---|---:|---|
| WS GEMM 8192³ | 2671.755831 | 完全相同 |
| GQA S=8192 | 502.698637 | 完全相同 |
| Sum | 36.621410 | 完全相同 |
| GELU | 71.231390 | 完全相同 |
| BMM B=1、8192³ | 4681.238452 | 完全相同 |
| PReLU FP32 | 142.187754 | 完全相同 |
| PReLU FP16 / BF16 | 各 71.253319 | 完全相同 |
| ReLU direct / explicit | 71.016838 / 71.088356 | 完全相同 |
| Lerp FP32 weight=0 / 0.5 | 142.033676 / 213.055068 | 完全相同 |
| Lerp BF16 weight=0 / 0.5 | 71.088356 / 106.641651 | 完全相同 |

上述共 14 个配置。递归比较 27 份完整 JSON，包括结果、phase/region/dependency 数量、Work、cache、资源服务时间、Timing 和流水组合：没有业务字段差异。不是只比较舍入后的 latency。

比较工具为 `tools/refactor/check_history_cleanup_payloads.py`。只允许明确列出的入口路径、动态模块名、TVM structural hash、定义的 stable_id 及由其传播的指定摘要不同；汇总中的 CPU 执行墙钟时间也不作模型结果比较。工具没有通配忽略所有 digest/evidence，测试确认改变 cost、cache digest、phase 数量都会拒绝。
这些身份差异来自既有 TVM 自由变量哈希和进程/入口位置：同名独立 `tirx.Var` 在同一进程得到不同 structural hash，已直接验证。TIR 文本、逻辑事实和模型输入内容不因此改变。删除退役测试 symbol 只更新维护元数据，不改变语义匹配。

补充最新有效访问范围目标：`FlashAttnBwdPreprocessKernel`，B=16、S=8192、H=16、D=128、FP16，仍为 **290.611200 µs**，有效 global 读 **1 GiB**、写 **8 MiB**。与 `final-target` 比较，完整 Work、compute、cache-memory、streaming-memory JSON 均逐字段相同；profile 仅已列明的身份摘要不同。单独导出的 semantic JSON 仅各事实 stable_id 不同，所有事实内容相同。TIR SHA256 保持 `ee4b57c91ef943126123879d5d3306c760d9ea823377eb512c40840ff6bb9f9c`。

## 3. 测试结果与既有失败

不能将本次结果描述为“全套全绿”。

- 本地保留测试首轮：**815 passed、109 skipped、23 failed、266 subtests passed**。
- 将同一 23 个失败原样放到未修改的冻结基线 worktree：**21 failed、2 passed**。本轮引入的两项是已退役 physical helper/locator 的测试引用；已迁移共享 fixture 或拆除仅 artifact 的断言，定向复测通过。
- 其中两项固定历史实验/source-tree 快照检查随后随其历史材料退出，不修改预期以伪装当前代码就是当时版本。其他既有失败保留原断言、没有 skip/xfail，也没有为了“做绿”改变生产模型。
- 最终本地定向检查：**36 passed、2 subtests passed**，覆盖清理边界、桥接、对比器、防重复 owner 相关 source cache 合同、文档、共享 schedule fixture 及旧注册退出。
- 101 copy 有效范围、typed conversion、observable work、source 计数：**71 passed**。额外运行共享旧 semantic tests，验证迁移仍可构造真实 TIR。发现四项原有测试/上游 pin 不匹配：移除 handler 后仍被调用语义识别的两项、已不存在的 `_KNOWN_TYPED_EXPRESSION_CALLS`、旧 Conv fixture factory。前三项在冻结源码定向重跑确认同样失败；Conv factory 属于同一固定 TileOps checkout 的旧位置问题。本轮未改这些语义规则。
- 额外测试中因漏带实验 fixture 造成的部署缺项已补足；退役模块的 mock 测试改为禁止 import 这些模块，真实 TIR 检查通过。

本地既有失败类型：catalog 静态 projector 引用闭包、旧 byte-projection 错误字符串、缺字段的人工 semantic fixture、memory fixture digest、旧报告 `PeriodicEstimate` 引用、报告字段表遗漏、历史 manifest 的 CRLF/摘要、负例 validator 抛错路径。它们单列后续问题，不夹带本次删除重构修复。

## 4. 最终 wheel 和报告

最终源码（包含审阅指出的 capability finalizer 退出）重新构建并隔离安装：**PASS**。

- wheel：`tilesight_for_tilelang-0.3.0-py3-none-any.whl`，714222 B。
- SHA256：`f0a2412daf07e227fab1c4192c34a3ed36e330fc37f606eeb114204d096a78d8`。
- 无历史 calibration pack、旧 compiled 命令或退役 executor；无 TileLang/TileSight 的独立环境能导入纯报告和 runtime 数据接口。
- 既有 **5 份 HTML、51 张 CSV** 的冻结哈希全部保持。source CLI help、缺依赖报错、非法输入报错、runtime `not_run` 占位均通过。

## 5. 证据位置和交接

- 101 新目录：`/home/ang.gao/codex_runs/tileops-full-101-20260911-Hk7Av5/history-cleanup-UKmDu6Kb/`；`core/reads/lerp` 为重放，`payload-comparison.json` 为完整差异清单，`preprocess-final` 为最终目标，`source-tests.xml` 为真实 TIR 测试。
- 原对照目录 `valid-copy-2H0ZPcIC/` 未改。
- 本地完整首轮/基线失败证据位于仓库外 `history-cleanup-tests-20260914.xml`、`history-cleanup-baseline-failures.xml`。
- 最终安装证据：`C:/Users/AG/history-cleanup-wheel-final/m6-3m3m2crc/result.json`。初轮 wheel 不是最终发布身份。

后续功能修复在原基线的独立分支提交，再逐提交整合，不整目录覆盖此 clone。原仓未提交工具修改不属于冻结基线，仍需单独评估；本轮不声称已包含那些实验。未重新进行全仓扫描或 CUPTI 准确率验收。
