# 重构后的真实 Python 入口验证

2026-09-11，183 环境。补齐此前仅验证存档、部分 Work/cost 和报告生成的缺口。

## 结论

三个测例均由独立进程执行正式 `source_cli.main`，从 Python builder 重新调用 `get_tir()`，经重构后的 model 包和官方 TileSight DAG/native executor，输出完整 kernel-body latency、HTML 和 CSV。每例 `get_tir` 一次、`JITImpl.compile` 零次、退出码 0、状态 `complete`。

| 测例 | 完整输入与配置 | 预测 kernel-body latency | 周期 II |
|---|---|---:|---:|
| GEMM | M=N=K=8192，FP16/FP32累加，tile 128×128×64，128 threads，3 stages，关闭 swizzle | 2615.295347 µs | 0.626970 µs |
| softcap Attention | B=1，H=Hkv=16，Q/KV长度8192，D=64，tile 64×64，128 threads，2 stages，softcap=50，无causal mask | 1176.696156 µs；调度范围至1373.098542 µs | 0.569346–0.665246 µs |
| elementwise + reduction | FP32输入128×128，128 threads，单CTA；tanh(A/50)×50后逐行max | 2.941681 µs | 非周期图，不适用 |

第三例是已有的融合示例，共16384个输入元素，不是独立的大规模访存吞吐测试。前两例为大形状模型请求，没有分配对应GPU输入或执行GPU kernel。

每例12张CSV，共3份HTML、36张CSV。原始JSON同时保留参数、PrimFunc结构hash、语义摘要、依赖图、phase timing、周期和完整时间结果。

## 环境和隔离

- 重构分支：`refactor/central-contracts-20260911`，代码HEAD `d51a409faf28e34a4cc9a3846a240ec5a041fcf8`；另有待提交M6文档及测试工具。本轮未修改产品实现。
- 使用M6已验证的wheel：`tilesight_for_tilelang-0.3.0-py3-none-any.whl`，SHA256 `733d530955d737f52ee9206533032828c0596b71a16a4d345a2b3c8f090aecf4`。
- 183新目录：`/home/ang.gao/refactor-fresh-source-20260911-vkyc3F`。
- 基础依赖环境：`/home/ang.gao/miniforge3/envs/tilesight-tl012`；Python3.12.13、TileLang0.1.12。
- 新建 `venv --system-site-packages`，只继承已有TileLang等依赖；离线安装wheel，不改基础环境。`-I`运行；检查正式API实际从新venv导入。
- TileSight checkout：`/home/ang.gao/tilesight-official-clean-48e4158-sw7etf/TileSight_author`，固定revision `48e4158459bee5df830ae4ab7dda541edaa3dc4d`。
- `CUDA_VISIBLE_DEVICES=''`，`TILELANG_DISABLE_CACHE=1`；拦截 `JITImpl.compile`，若被调用立即失败。
- 每例全新进程；输入只有仓库Python示例及参数，不传保存的TIR、分析JSON或模型Timing。

## 复现及证据

工具：[check_fresh_source.py](../../tools/refactor/check_fresh_source.py)。在装好本wheel和TileLang依赖的环境中运行：

```bash
python -I tools/refactor/check_fresh_source.py \
  --examples examples/kernels \
  --output fresh-results \
  --tilesight-root /absolute/path/to/TileSight
```

输出目录必须不存在。每个子进程调用与用户同一正式source CLI，并同时请求JSON、HTML和CSV；工具不实现另一路cost或报告逻辑。

本地完整证据在 `artifacts/refactor-fresh-source-20260911/results/`。`run.json`记录命令、耗时、退出码；`*-evidence.json`记录完整参数、源码hash、加载路径、get_tir/compile次数和结果；`*.log`保留原始日志。

工具补充正数、有限latency断言后，最终工具另跑三例全部通过，保存在 `results-final/`，没有覆盖首轮。最终包同时包含执行脚本和三个Python输入：`fresh-source-final-evidence.tar.gz`，SHA256 `c07d3f6bcf677a2fb0913a7f5f37a34a9bdf48dabbef0cfb498a8d598eb67cc2`。本地文档检查6项通过。

首轮打包文件 `artifacts/refactor-fresh-source-20260911/fresh-source-evidence.tar.gz`，SHA256 `f9a3df2a5a447a699b122ad1e3a59db20e162d12bb2fe3c69d842cfb226689b8`。未覆盖之前的存档或实验记录。

## 验证边界

这次确认重构后的实际模型接线可用，不是CUPTI/NCU精度验收，也不是全仓覆盖率。没有合入另一个实验分支的多CTA组合或GELU表达式复用；上表数值属于重构冻结版本，不能与实验分支新数值混用。runtime采集实现仍未完成。
