# TileOps 大参数扫描记录（2026-09-09）

状态：进行中。本轮只扫描、比较和记录，不修复解析器、模型或 TileOps kernel。

## 范围和统计口径

- 只执行 8K（8192）及以上的测例，不做大中小三档。
- GEMM：M、N、K 均至少 8192；Attention：KV 序列长度至少 8192。
- Elementwise：输入元素数至少 8192；reduction：归约元素数至少 8192。
- Convolution、pooling：用输入元素数描述规模，并保存全部维度，不能理解为每一维都达到 8192。
- 以上是**测例选择规则**，不参与 adapter 的 kernel 分类或模型路由。
- 10% 是需要调查的误差标记，不是为了通过验收而调整参数的目标。
- 不强行消除已讨论的 ReLU 约 12% 残余差异。

本轮收集了固定 TileOps 版本的 `tests/ops` 和 `tests/kernels`，共 3,874 个测试入口，
没有收集错误。用已有 kernel→代表性测试对照表筛选可明确判断规模的官方参数，
第一批得到 52 个测例；另有 104 个代表性测试入口没有直接满足条件的参数。

首批模型扫描已完成：实际触达 50 种 kernel，其中 46 种得到 latency；
1 种 semantic 不完整，3 种没有取得唯一可用入口；2 个测例在编译阶段失败，未触达 kernel。
结果见 [首批模型记录](../manifests/tileops-large-only-initial-model-20260909.json)。尚不能据此报告 CUPTI 误差。

随后为具有明确标量参数的官方测试补充大参数绑定，形成
[84 个测例的执行清单](../manifests/tileops-large-only-selection-20260909.json)，正在执行。
Elementwise 的 `n_total` 优先扩到 `2^26`；GEMM 的 M/N/K 扩到至少 8192；
Attention 的序列长度、二维归约/归一化的行宽扩到至少 8192。
记录中同时保存原参数、覆盖参数和最终参数。只改变实验输入，不改测试函数或 kernel 实现。
仍有 78 个代表性测试入口尚缺明确的大参数构造方式。
例如 group/instance norm 的 `n` 是 batch，不能把它误当归约宽度来放大；这两类没有据此入选。
首批完全相同的参数点通过源文件哈希核对后复用，其他点才新建图。

**52 是测例数，不是全仓 kernel 数，也不是已验证支持数。**
同一个测试函数可分派不同 kernel；必须以实际捕获到的 kernel 类统计。
没有大参数测例的入口单列，不能认定为 adapter 不支持，也不能宣称全仓已完成。
未参数化、内部固定形状或需要特殊数据结构的入口，后续需要补充明确的大参数构造方式。

## 环境和版本

- 服务器：183.166.183.33，使用物理 GPU 1，NVIDIA H200。
- GPU UUID：`GPU-3a3112ff-837c-3b87-38d1-cb203d656589`。
- SM / memory 频率：1500 / 3201 MHz；运行时继续采样核查。
- TileOps：`95ba6cae78856ec2f610535fde3d44df198d39e8`。
- TileSight：`48e4158459bee5df830ae4ab7dda541edaa3dc4d`。
- adapter 分支：`feature/ir-python-tilesight-h200`；HEAD：`62201aad51c7bc5651879e8d7aad7e1d063a7bee`。
- adapter 工作树有前几轮未提交修改，**HEAD 不等于本轮完整代码版本**；每次扫描保存实际 `src/**/*.py` 的 SHA-256，并检查扫描前后一致。
- TileLang 0.1.12，Torch 2.10.0+cu129；Nsight Systems 提供 CUPTI Activity 时间戳。
- 网络传输走本机中转。本轮不提交、不推送、不修改任何正式 cost 路径。

尚未实施的多 CTA / tail context 方案不算作本轮模型能力。

## 两条执行链

模型侧：

```text
官方测试的实际 Kernel.__call__ 边界
→ TileOpsEntryProviderV1.resolve
→ 唯一 PrimFunc + Python 参数 + 调用实参绑定
→ profile_source_primfunc
→ 官方 TileSight H200 cost + DAG/完整时间分析
→ 完整 JSON、原始 TIR、预测时间和失败原因
```

模型不消费 CUDA / PTX / SASS / binary，不使用本项目旧定标数据。
TileOps 构造 kernel 时可能自行触发编译；如果在此处失败，记为测试/编译入口失败，
不把它算成 semantic 或 cost 失败。模型扫描会在首次 kernel 调用处停止，
因此该轮 pytest 的 `passed` **不代表数值正确性验证通过**。

运行时侧：

```text
同一个官方测例
→ 核对 kernel 类、配置、PrimFunc SHA-256 与模型一致
→ 检查一次 Kernel 调用恰好分派一个 TileLang JIT kernel
→ 正确性原始调用、5 次 warmup（均在捕获外）
→ CUPTI 捕获重复 kernel 调用
→ 返回原始输出，继续官方测试的正确性检查
```

扩展清单的模型扫描结束后，顺序进入 CUPTI。每个可执行测例计划进行 3 个独立 session，每个 session 最多捕获 20 次。
输入使用逐次独立 clone，不显式刷新 L2；clone 的总输入预算为 16 GiB，
不足时减少次数并记录，少于 5 次不测。输入准备和 clone 不在计时区间内。
保留原始 Nsight 报告、SQLite、每次 activity 起止时间、grid/block、日志、频率记录。

若一次调用包含多个 JIT launch，或 CUPTI 范围出现额外 kernel，不合并成单 kernel 时间。
预期外的 trace、正确性失败、频率偏离和测量不稳定须单列；不得进入有效误差统计。
确定性的构造/编译/分派失败不连续重放三次。

## 已发现的问题（只记录）

| 项目 | 观察 | 处理 |
| --- | --- | --- |
| 扫描脚本相对路径 | 第一轮子进程切换工作目录后无法导入 adapter | 该轮作废保留；改用绝对 PYTHONPATH，未修改产品代码 |
| 官方测试组检查 | 单独收集一个 full 参数会因缺少同组 smoke 参数而被拒绝 | 收集完整参数组，通过原有检查后只执行选定的大测例；仅重试受此影响的记录 |
| Sigmoid / SiLU FP16 | 在 TileOps 构造阶段出现 `hexp(cutlass::half_t)` 编译错误 | 保留原始日志；不修复 TileLang 或 TileOps，不记作模型失败 |
| 唯一入口缺失 | 部分 Attention kernel 未得到唯一可用的 PrimFunc | 保留实际 provider 状态；不假定其内部一定是多个 kernel |
| Semantic 不完整 | 已出现 MLADecodeWsKernel 的不完整报告 | 保存完整 TIR 和模型诊断，待全批结束后归类 |

原始远端目录：`/home/ang.gao/tilesight-variable-table-T6m5l0/large-only-scan/`。
本地扫描脚本已迁移到 `tools/`；正在合并到已有桥接设施，审阅通过前不恢复全仓执行。
扫描完成后将补充机器可读汇总及逐 kernel 的覆盖/未覆盖清单。
