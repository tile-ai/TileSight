# Typed copy 有效访问范围：实施与验证

设计及独立审阅：[修改方案](../design/typed-copy-valid-region-20260914-cn.md)。本轮不重新采集 NCU/CUPTI，不调整成本模型、原始 kernel 或驻留策略。

## 修正内容

统一在 Work 层区分请求 tile 与有效 global 载荷。使用既有 `WorkloadValueResolver` 按事实身份求地址范围，只有能够证明每次 copy 的有效矩形大小恒定时才裁剪。cache 与无复用 streaming 消费同一份逐 access 字节数；local fragment、补零位置的运算、归约和依赖结构不变。

新增 `CopyValidRegion` 集中保存来源、requested/valid/used 字节、证明状态及 Work 倍率。符号区域即使用另一端 tile 得到计数，也必须留下 approximate 记录。零 global 访问按 access 记账，不能将整条 copy 或 shared 服务删除。

## 目标测例

TileOps `FlashAttnBwdPreprocessKernel`，不是完整 backward 算子：B=16、S=8192、H=16、D=128、FP16；grid=8192 CTA，128 threads/CTA。原 builder 的 `get_tir` 重新执行，TIR SHA256 保持：

`ee4b57c91ef943126123879d5d3306c760d9ea823377eb512c40840ff6bb9f9c`

| 项目 | 修正前 | 修正后 |
|---|---:|---:|
| 单输入每 CTA global 读量 | 131072 B | 65536 B |
| 两输入累计有效读量 | 2 GiB | 1 GiB |
| 输出有效写量 | 8 MiB | 8 MiB |
| 模型 kernel-body latency | 578.969600 µs | 290.611200 µs |
| 历史 101 CUPTI（本轮未重测） | 1028.686500 µs | 同一测量值 |

auto cache 总 DDR 载荷为 1082130432 B；streaming 为每 CTA 132096 B × 8192，也等于 1082130432 B。修正前后整个 compute cost JSON 结构和值一致。

修正使低估进一步扩大，这是预期的正确性修复，并非准确率改善。NCU 已确认的 spill 没有加入正式模型；也没有声称 spill 单独量化解释了所有剩余误差。详见[原诊断](gqa-bwd-preprocess-diagnosis-20260913-cn.md)。

## 原路径回归

复用上一轮输入、builder 和 TileSight revision，不重新选择配置。14 个配置的 `semantic_summary` 与全部 latency 结果均完全一致：

| 配置 | 本轮预测 µs | 对比修改前 |
|---|---:|---|
| GEMM 示例 8192³ | 2671.755831 | 一致 |
| GQA 示例 S=8192 | 502.698637 | 一致 |
| Sum 示例 | 36.621410 | 一致 |
| GELU 示例 | 71.231390 | 一致 |
| TileOps BMM B=1、8192³ | 4681.238452 | 一致 |
| PReLU FP32 | 142.187754 | 一致 |
| PReLU FP16 / BF16 | 各 71.253319 | 一致 |
| ReLU direct / explicit | 71.016838 / 71.088356 | 一致 |
| Lerp FP32 weight=0 / 0.5 | 142.033676 / 213.055068 | 一致 |
| Lerp BF16 weight=0 / 0.5 | 71.088356 / 106.641651 | 一致 |

这不是新的全仓准确率统计，也没有把历史测量当成本轮实测。

## 测试与审阅

- 101：copy 有效范围、typed conversion、observable work、source multiplicity 组合测试 **65 passed**；其中已包含真实 TIR、均匀裁剪、非均匀回退、mixed-zero、all-zero + shared、copy 转换工作量不变。
- 最后补充的显式谓词和非 copy 排除测试，在本地有效范围测试组执行：**19 passed、6 skipped**；跳过项需要 TileLang，已由上述 101 测试覆盖。
- 本地其他相关合同：**36 passed、10 skipped**。
- cache projection / refactor 合同组合：**46 passed、71 subtests passed、3 failed**。三项都是前轮已记录的旧编译入口问题，名称与失败位置一致，见[既有测试记录](unused-local-work-20260913-cn.md)。未修改预期、跳过或旧入口。
- `git diff --check` 通过。
- 独立 session `copy_valid_region_review`：设计 DESIGN PASS；代码审阅发现符号区域借用计数时缺少 approximate 记录，修复并独立运行新增合同后 **CODE PASS**。

代表性回归先验证初版实现；审阅补充只改变未解符号区域的精度记录，不改该回退字节数。最终代码又执行目标 fresh-TIR 重放和 65 项合同，结果仍为290.611200 µs。

## 证据与环境

- 101 远端根：`/home/ang.gao/codex_runs/tileops-full-101-20260911-Hk7Av5/valid-copy-2H0ZPcIC/`。
- `final/src`：最终实现测试副本；`final-target/`：目标 semantic/work/compute/memory/streaming-memory/profile/TIR。
- `core/`、`reads/`、`lerp/`：14 个回归配置的结果；对照上一轮 `unused-work-YeIJIlqx/after-*`。
- 本地证据：工作区外 `tilesight-scan-101-20260911/gqa-bwd-diagnosis/`，不将大体积实验文件加入仓库。
- 实现与测试快照 `valid-copy-final-20260914.tgz` SHA256：`cb6a7e40aecc67772862e484af28f889e13372c8c2b09adae7850d09fbaabc66`。快照生成后仅新增6项纯CPU测试及文档，运行代码未变。
- TileLang 0.1.12；TileOps 7435f741；TileSight `48e4158459bee5df830ae4ab7dda541edaa3dc4d`。正式成本仍来自 H200_SXM.microbench。

未做：非均匀尾块的逐 CTA 可变 Timing、spill/寄存器模型、全仓重扫或全仓 CUPTI 对比。未 commit/push。
