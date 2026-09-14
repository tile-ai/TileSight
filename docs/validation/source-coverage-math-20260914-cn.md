# 基础数学调用补齐：实现与验证

基线 `039d86a`，功能分支 `fix/source-coverage-math-20260914`。设计经[独立审阅通过](../design/source-coverage-math-review-20260914-cn.md)后实施，最终[独立代码审阅通过](source-coverage-math-code-review-20260914-cn.md)。已以 `474b45b` 提交并推送至 GitLab `main`；后续 shuffle 与依赖修复在独立分支进行。

## 1. 结果和边界

冻结26项semantic_incomplete中，本组22项均恢复为正式 source API 的complete，并输出有限完整kernel-body latency；另2项shuffle和2项依赖问题尚未修改。前一组4项GEMV异常已在独立提交解决。原始全仓扫描文件不回填新状态。

集中规则表 `model/semantics/catalog/math_calls.py` 维护8条精确调用语义，生成CallSurface；表达式、Call事实和Evaluate共用签名验证。NaN传播、log1p、快速除法、copysign等保留独立身份。copysign不再有落入旧cos子串分类的风险。工作量使用同表类别及既有元素数、复用和外层执行次数，不另按kernel类别路由。

成本完全取官方TileSight `48e4158459bee5df830ae4ab7dda541edaa3dc4d` 的H200配置；没有新增定标或修改容量。每种数学调用沿用一项issue-equivalent的既有近似，不代表函数专用吞吐；这一点同时写入Work、ScalarWorkSpec.attrs与ThroughputBindingEvidence.provenance。BF16别名与SFU dtype-agnostic fallback保留原有显式声明。

## 2. 22个冻结输入

原TileOps `7435f7411ec797075a9f08c3b6d08f41feb01071`；原构造字段及配置重建builder，22/22 TIR SHA256一致。N是逻辑输出元素数，B是二元操作第二输入元素数；“—”表示一元操作。以下均complete，时间单位µs；**并未进行本轮CUPTI比较或准确率验收**。8192元素广播测例的很小预测是kernel-body模型值，不包括单独实测的固定启动成本，不能作为GPU能在该时间内完成一次真实启动的证明。

| case ID | kernel | N | B | dtype | strategy | threads / 每线程元素 | 预测µs |
|---|---|---:|---:|---|---|---|---:|
| 02b517ebf9b5c729 | MinimumFwdKernel | 67108864 | 67108864 | torch.bfloat16 | register_copy | 128 / 8 | 106.635572489 |
| 03b91c20c9896a9c | MinimumFwdKernel | 8192 | 1 | torch.float16 | explicit_parallel | 128 / 4 | 0.071521825 |
| 09105066f52be746 | Log1pFwdKernel | 67108864 | — | torch.bfloat16 | register_copy | 128 / 16 | 71.231390476 |
| 0d8843578f8a810b | PowFwdKernel | 67108864 | 67108864 | torch.bfloat16 | register_copy | 128 / 8 | 106.736363081 |
| 0f8ea9e0eaa3b917 | DivFwdKernel | 67108864 | 67108864 | torch.float16 | register_copy | 128 / 8 | 106.644680231 |
| 18e2776a987bb163 | MaximumFwdKernel | 67108864 | 67108864 | torch.float16 | register_copy | 128 / 8 | 106.635572489 |
| 30dc694df5a760f5 | Log1pFwdKernel | 67108864 | — | torch.float32 | register_copy | 128 / 8 | 142.213401605 |
| 35811145270e19ae | LogFwdKernel | 67108864 | — | torch.bfloat16 | register_copy | 128 / 16 | 71.231390476 |
| 5f89663b408f85eb | PowFwdKernel | 67108864 | 67108864 | torch.float16 | register_copy | 128 / 8 | 106.736363081 |
| 75b9db0ec4627959 | MinimumFwdKernel | 67108864 | 67108864 | torch.bfloat16 | register_copy | 128 / 8 | 106.635572489 |
| 802dd0d894111a9d | DivFwdKernel | 8192 | 1 | torch.float16 | explicit_parallel | 128 / 4 | 0.071521825 |
| 81257f88660aeb40 | MinimumFwdKernel | 67108864 | 67108864 | torch.float16 | register_copy | 128 / 8 | 106.635572489 |
| 836b78bb3e964c48 | Log1pFwdKernel | 67108864 | — | torch.float16 | register_copy | 128 / 16 | 71.231390476 |
| 927af3e3e69e9030 | MinimumFwdKernel | 67108864 | 67108864 | torch.float16 | register_copy | 128 / 8 | 106.635572489 |
| a4dbd7635d6d123a | PowFwdKernel | 8192 | 1 | torch.float16 | explicit_parallel | 128 / 4 | 0.129652506 |
| a8d62e3238865632 | MaximumFwdKernel | 67108864 | 67108864 | torch.float16 | register_copy | 128 / 8 | 106.635572489 |
| aed2fa17cbf48db4 | MaximumFwdKernel | 67108864 | 67108864 | torch.bfloat16 | register_copy | 128 / 8 | 106.635572489 |
| b7251718a80e0e26 | PowFwdKernel | 67108864 | 67108864 | torch.float32 | register_copy | 128 / 4 | 213.097873668 |
| c76285da7a74bd55 | MaximumFwdKernel | 8192 | 1 | torch.float16 | explicit_parallel | 128 / 4 | 0.071521825 |
| df933771156f2e04 | LogFwdKernel | 67108864 | — | torch.float16 | register_copy | 128 / 16 | 71.231390476 |
| e305b6c8a40efc07 | Log1pFwdKernel | 67108864 | — | torch.float32 | register_copy | 128 / 8 | 142.213401605 |
| ee75e9719e470946 | MaximumFwdKernel | 67108864 | 67108864 | torch.bfloat16 | register_copy | 128 / 8 | 106.635572489 |

输入SHA按case保存于同批 `summary-complete.json`，构造参数、实际配置和原始call身份一并保存。原始kernel源码没有修改。

## 3. 回归

101现有Python3.12、TileLang0.1.12与固定官方TileSight，仅运行高层TIR分析，`CUDA_VISIBLE_DEVICES=''`。新测试19项、前轮相关合同96项，**115 passed、0 skipped**。覆盖各规则签名、错误dtype/callee仍opaque、语义JSON往返、准确工作量类别与调用次数、官方capacity来源和成本近似说明，以及collective/有效copy范围/无用私有工作/旧入口退出。

公开GEMM/GQA/Sum/GELU的序列化JSON与前轮冻结结果比较：`results`、`semantic_summary`、`execution_region_plan`全部逐字段相同，没有忽略字段。预测分别为2671.755831、502.698637、36.621410、71.231390 µs。

验证过程中测试夹具最初以字符串构造tl.* Call失败，改用真实Op对象；一次命令将官方源码设为相对路径，被现有绝对路径合同拒绝，改正环境参数后通过。两者不是生产解析修复。

## 4. 证据与脚本问题

101隔离目录：
`/home/ang.gao/codex_runs/tileops-full-101-20260911-Hk7Av5/math-coverage-rj0aXf`。
`math-tests.xml`为115项结果；
`math-results/summary-complete.json`为正式汇总；
每case保留profile、Work和compute JSON；
四个公开示例另有逐叶比较的空差异文件 `*.diff.json`。

本地副本：
`../tilesight-scan-101-20260911/incomplete-diagnosis/math-results.tgz`及解包目录。

附加导出脚本误调用了SourceWorkProjection不存在的payload方法，导致旧 `summary.json`/日志记录export错误；此前完整profile已落盘，未受影响。后用dataclasses.asdict补齐Work及binding导出，输出 `summary-complete.json`，没有重跑22项完整latency。原错误日志保留以便追溯。

最初 `*.comparison.json` 直接比较内存tuple和JSON list，产生类型差异；最终 `compare_math_regression.py` 比较新旧序列化JSON每一字段，未作通配过滤，`*.diff.json`为验收依据。没有修改旧冻结数字。
