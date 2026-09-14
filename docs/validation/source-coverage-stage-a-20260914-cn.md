# 全仓覆盖修复 A：跨线程归约与零计算成本

基线：`5fe53208f260e3da1734a34519745f552832474b`。本轮不修改上游、kernel、官方能力表，不新增定标或 CUPTI 测量。实施前[独立设计审阅通过](../design/source-coverage-stage-a-review-20260914-cn.md)。

## 修正

GEMV 的 `tvm_thread_allreduce` 参与轴是256个线程，不是外层长度为1的循环。现按 intrinsic 的参数合同、作用域内 axis 身份及定义引用解析；不依赖变量名，不选择第一个线程轴兜底。外层循环和独立线程组由已有次数账表计数，参与者只计算一次。

源层 `reduce_scope` 的标准单结果 sum/max/min 被保留到 payload，同时记录 annotation 来源；其他 reducer、多结果形式、未知/非全参与条件不猜测。对于全参与归约，工作量是 `独立组数 × 外层次数 × (参与者数−1)`。若 Simplify 将单位线程轴化为常量0，则其参与范围为1，而不是缺失变量名。

零计算成本只有在官方绑定完整、所有 service 有限且非负时才能生成零 Timing。保留该 Phase 及独立的访存 service。空绑定、NaN、负数或 unsupported 不转成零。

## 四个冻结 GEMV

均使用 TileOps `7435f741` 的原 builder/get_tir，无 GPU 编译或执行。N=K=8192、block_n=1、reduce_threads=256、num_stages=4；四个测试入口对应两种 dtype、两个唯一 TIR。

| case ID | dtype | TIR SHA256 | 修复后预测 |
|---|---|---|---:|
| f508b0e63a04d4ba | FP16 | dfa99f2d6b46cff74abdbac012d3188bee705eaaae851ab1de536cef53cca616 | 37.1756 µs |
| 542a309d7ddc660b | BF16 | 86d517a4482dedb1881d80d8a6fdf6aa65d19999234ac1ca72a5372a3d4646f7 | 37.1756 µs |
| 4aeed5f5a2b042c6 | FP16 | 同上 FP16 | 37.1756 µs |
| af194bdeb1c597b8 | BF16 | 同上 BF16 | 37.1756 µs |

四项原状态均为 `ValueError: max() iterable argument is empty`，现正式入口均 complete。原 TIR SHA256 严格一致。归约 domain=(256,)、combine_count=255、官方绑定 count=255，H200 官方 FP32 capacity=49.47e12、per-SM scale=146.66666666666666，得到 cuda service=7.560137457044673e-10 s。未把微小归约服务解释为全部 kernel 时间；后者由 TileSight 完整组合返回。

这是输出恢复与计数正确性验证，不是新的精度验收。

## 验证

- 101 Python3.12 / TileLang0.1.12 / 官方 TileSight `48e4158`，`CUDA_VISIBLE_DEVICES` 为空；仅执行 source 分析。
- 新测试最终31项全部通过，包括真实 TIR、官方 sum/min/max 绑定、合法零计算、零计算加 DDR、多结果拒绝、未知轴及非法服务。官方 max/min 将工作记为比较次数，不记成浮点 FLOP，测试分别核对 count 和 semantic_flops。
- 新测试前27项与已有 source work counts/copy valid region/observable work 合同合计79项通过；后补4项真实官方绑定测试通过，不重复运行相同公共组。
- Windows本地轻依赖合同通过，依赖TileLang/官方后端的项目在101验证。新文件 Ruff 通过。
- 首次真实 TIR 测试暴露单位线程轴被 Simplify 常量化，修正后补1lane×2groups×3rows反例；没有改 kernel 配置绕过问题。

14个既有代表配置的 `results`、`semantic_summary`、`execution_region_plan` 与上轮有效copy修复后的冻结结果逐字段一致：

| 配置 | 预测 µs（前后相同） |
|---|---:|
| WS GEMM 8192³ | 2671.755831 |
| GQA S8192 | 502.698637 |
| Sum | 36.621410 |
| GELU | 71.231390 |
| BMM B1 8192³ | 4681.238452 |
| PReLU FP32 | 142.187754 |
| PReLU FP16 / BF16 | 各71.253319 |
| ReLU direct / explicit | 71.016838 / 71.088356 |
| Lerp FP32 w0 / w0.5 | 142.033676 / 213.055068 |
| Lerp BF16 w0 / w0.5 | 71.088356 / 106.641651 |

## 证据位置与边界

### 与历史路径清理整合后的检查

本组修复作为第二个提交，接在历史清理提交 `6f728f9` 之后，无合并冲突；六个实现/测试文件与独立审阅版本逐文件一致。整合后本地定向测试为47 passed、32 skipped（依赖缺失）；101 对同一组测试实际加载 TileLang 与官方 TileSight，**96 passed**，没有跳过。覆盖历史入口退出、thread collective、source 计数、copy 有效范围与 observable work。

101 整合目录：`/home/ang.gao/codex_runs/tileops-full-101-20260911-Hk7Av5/history-cleanup-integrated-i3BZFH`；测试证据 `integration-tests.xml`。使用空 `CUDA_VISIBLE_DEVICES`，没有新增 CUPTI 测量或全仓精度验收。

最终[独立代码审阅通过](source-coverage-stage-a-code-review-20260914-cn.md)。审阅者独立核对四个 GEMV 的输入身份、计数及官方绑定证据，并逐字段比较十四组回归输出；未重复运行整套回归。

独立101目录：`/home/ang.gao/codex_runs/tileops-full-101-20260911-Hk7Av5/source-coverage-mPwWuWaJ`；输出 `stage-a-results`。代码是冻结git archive加本组明确文件补丁，不覆盖原扫描adapter。

本地输出：`../tilesight-scan-101-20260911/incomplete-diagnosis/stage-a-results`，归档 `stage-a-results.tgz`。对照 `../tilesight-scan-101-20260911/gqa-bwd-diagnosis/{core,reads,lerp}`。原全仓735项记录未更新。

剩余基础调用/shuffle/两个依赖问题属于计划 B/C，不宣称这26项已经修复。历史清理clone独立验收，尚未混合本轮功能修改。
