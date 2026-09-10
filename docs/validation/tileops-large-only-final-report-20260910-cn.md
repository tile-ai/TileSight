# TileOps 全仓大参数模型 / CUPTI 对照：最终扫描报告

日期：2026-09-10。范围：固定 TileOps 仓库清单、至少 8K 的参数规模、
Python/TIR → TileSight 官方 H200 成本与 DAG 路径。
本报告结束本轮扫描和问题记录，不表示全部 kernel 支持或误差达标。

## 1. 结论

217 个构造测例全部尝试结束，175 个返回模型时间；有效模型/实测对照 122 个。
其中 21 个误差不超过 10%，101 个超过调查阈值；绝对误差中位数 22.7571%。
不能用 GEMM 的接近结果代表全仓，也不能把大参数误写成全部都是长 kernel。

| 绝对误差 | 有效测例数 |
| --- | ---: |
| ≤10% | 21 |
| >10% 且 ≤25% | 48 |
| >25% 且 ≤50% | 21 |
| >50% 且 ≤100% | 19 |
| >100% | 13 |
| 合计 | 122 |

本轮发现的差异不是一个统一常数：包括循环计数重复、工作量遗漏、分支/表达式处理、
缓存和跨 CTA 复用、源代码串行调度、少量 CTA 完成成本，以及测试/测量本身的限制。
已逐项记录 101 个超过 10% 的 case，确定事实和候选原因分开。
没有为消除误差修改模型、kernel、容差、官方带宽或利用率。

## 2. 分母与覆盖

固定清单包含 **226 个 kernel 类**，不是 226 个 Op，也不是运行时 GPU 程序的总数。
一次 Op 可调用多个 kernel；包装类还可能启动多个 GPU 程序。

| 清单处置 | 类数 | 含义 |
| --- | ---: | --- |
| 实际捕获到 kernel 类 | 192 | 不保证取得唯一 PrimFunc 或有效计时 |
| 有构造，但该类未被实际观察到 | 11 | 分派到其他类、准备/编译失败等，逐项保留 |
| 仅源码审查 | 23 | 20 个共享构造/操作基类，3 个多程序 wrapper；不是全部不可实例化的断言 |
| 合计 | 226 | 没有从分母删除失败项 |

159 个实际类至少有一个模型时间；175 个模型时间是 **测例数**，不能混用。
历史 172 个纯 TIR 成功入口仍保留为旁列，不替代本次重新构造的大参数结果。
多程序 wrapper 内部尚未逐个建立独立测例，不宣称所有底层 GPU 程序已经计时。

11 个未实际观察到的预期类：GQAPrefillFwdWsPersistentCausalKernel、SigmoidFwdKernel、
SiluFwdKernel、SubFwdKernel、GemmFp8BlockScaledKernel、GemmW4A16DecodeKernel、
SSDStatePassingFwdKernel、FusedTopKKernel、AvgPool1dSpatialKernel、AvgPool2dSpatialKernel、
MeanPoolingFwdKernel。每项预期/实际类、所属 Op、case ID 在最终 JSON 的
`full_kernel_inventory` 与 `rows` 中，可区分分派变化与入口失败。

| 217 个测例的模型结果 | 数量 |
| --- | ---: |
| complete | 175 |
| entry_unavailable_or_multiple | 24 |
| semantic_incomplete | 8 |
| projection_unsupported | 2 |
| kernel_not_reached | 6 |
| exception | 2 |

187 个 case 尝试运行时采集，共保留 513 条 session 记录，包括中断后的排除记录。
127 个得到有效测量，其中 5 个没有模型时间；60 个没有足够的有效 session，
另有 30 个未进入运行时采集。因此误差分母是 122，既不是 175，也不是 127。

## 3. 测例与环境

所有 217 项都有稳定 case ID、原始测试入口、覆盖参数及 `size_evidence`。
GEMM 记录 M/N/K；Attention 记录 Q/KV 长度；归约记录宽度；FFT 记录变换长度；
elementwise 记录元素数；卷积、分块、grouped kernel 记录各自明确的规模指标。
8K 不代表每个维度都不小于 8192，也不保证总耗时大于 launch/完成边界成本。
部分固定官方测试仅含 16384 个元素，应按表里的最终参数理解，不能只看 node ID 名称。

| 项目 | 本次使用 |
| --- | --- |
| 服务器 | 183.166.183.33，未切换 101 |
| GPU | H200，GPU 1，132 SM |
| UUID | GPU-3a3112ff-837c-3b87-38d1-cb203d656589 |
| SM / 显存频率 | 1500 / 3201 MHz，锁频 |
| Driver | 595.71.05 |
| PyTorch / TileLang | 2.10.0+cu129 / 0.1.12 |
| Nsight Systems | 2025.6.3，采集 CUPTI kernel Activity |
| TileOps 实际源码 | 95ba6cae78856ec2f610535fde3d44df198d39e8 |
| TileSight 实际源码 | 48e4158459bee5df830ae4ab7dda541edaa3dc4d |
| 模型来源 | 官方 H200 表，不使用旧本项目定标 |

包管理器中的 TileOps 版本字符串不是实际源码身份：运行时通过 PYTHONPATH 使用固定 checkout，
并保存源码/测试摘要、PrimFunc 身份和实际 class。部署的 adapter 不是 Git checkout，
使用 156 个源码文件 SHA256 和源码归档确认身份，不能只用本地 HEAD 代表脏工作树。

结束时核验：与第二次续跑前相比，156 个模型文件、扫描工具、TileOps 测试/workload、
依赖包、GPU/频率均未变化；上游 checkout 保持相同版本和干净 tracked 状态。
最后环境快照来自结束后的 SSH shell，其三个运行环境变量为空，不是采集进程的环境；
真正运行环境以各批 freeze、命令和运行前快照为准。

## 4. 采集与误差口径

- 复用已有 `Op.get_or_build_kernel` / `Kernel.__call__` / `TileOpsEntryProviderV1`，
  模型在捕获实际 kernel 后读 TIR，运行时只重放选中的目标调用。
- 正式模型只消费 Python/TIR 和官方模型数据，不消费 CUDA/PTX/binary。
  CUPTI 一侧当然需要编译执行真实 kernel；两条数据来源不能混淆。
- fresh compile、TileLang cache disabled；5 次预热，至多 20 个 Activity 样本，最低 5 个。
  输入使用既定轮换副本、16 GiB 副本预算。没有逐调用刷新 L2；不宣称全冷缓存。
- 每项计划 3 个独立进程，session 身份须恰为 1/2/3；确定性编译/数值/多 Activity 失败
  可以提前停止，保留失败。没有为了跨过稳定性线反复重跑择优。
- 每进程 `(P90-P10)/median ≤ 5%`，跨进程中位数范围/汇总中位数 ≤5%。
  汇总实测为三个有效进程中位数的中位数。
- 单 Activity、GPU UUID、频率、测试状态和 PrimFunc 对应检查均须满足。
  多 Activity 不按 kernel 名称过滤为“通过”，不把 wrapper 总时间冒充单 kernel。
- 有符号误差为 `100 × (model/CUPTI - 1)`；10% 只是调查阈值，不修改时间使其达标。
- 官方测试通过只证明其已有断言通过。卷积分派测试只查 class；TopK 部分参考只检查集合，
  不能扩大为全面的逐元素数值正确性保证。具体限制见失败/误差记录。

两次其他进程出现后停止采集，四条无法证明独占的记录被显式排除，原始数值未改：
原批 Log/2、Log/3、Neg/1，以及第一次续跑 Sign/1。
续跑只补清单中的缺失/排除 session。无法证明独占不等于已证明受干扰。

## 5. 问题汇总与后续方向（未实施）

| 问题 | 已有事实 / 代表测例 | 后续应系统核对 |
| --- | --- | --- |
| 时间循环重复计数 | Delta/GLA、GroupConv、Pool、Engram：部分 Work 已含循环次数，finite region 又重复 | 明确每个轴由 Work 或时间区域唯一计数；不能按 kernel 名称打补丁 |
| 工作量遗漏 | GEMV 线程域；TopK 部分 load、轮次和零 Timing | 统一线程/空间/时间域及可变状态表达式求值，核对所有数量来源 |
| 分支和表达式 | AvgPool 分支相加；Clamp/NanToNum 中间表达式成本；Lerp weight=0 | 基于作用域和数据依赖统计一次，证明互斥分支及常量消除 |
| 计算类别映射 | erf/pow 已有语义，但下游 SFU 工作量映射缺口 | 根据调用语义补齐一致映射，不按激活函数类别绕过 |
| 访存与复用 | BMM 跨 CTA 输入复用；间接 Unpermute/Engram；非零 Lerp 仍高估约19% | 保留官方 cache 决策与层级流量中间证据，区分字节计数与服务上下文 |
| 调度与有限完成 | GQA 当前 source_serial；少量 CTA 的 norm/reduce 边界 | 核对源依赖和流水标注如何送入 DAG；服务时间不等同全部完成延迟 |
| 桥接与测例 | 24 个入口不可用/多入口，fixture 参数失败，合法 None 返回被拒绝 | 与模型修改分开设计；核对实际单 kernel 入口及参考精度 |
| 测量限制 | 多 Activity、稳定性不足、预算不足、参考断言过弱 | 保留失败，不使用无效数据拟合；下一轮另定协议 |

例如 BF16 GEMM 8192³：2417.244 / 2414.7825 µs，+0.102%；
普通 GQA：563.405 / 407.405 µs，约 +38.29%；
非零标量 Lerp：111.387584 / 93.631 µs，+18.9644%。
Engram 最大误差约 +15248.5%，已有层级访问/循环重复的具体证据，不能归为小常数偏差。
这些只是导航示例，最终表保留全部 case；没有仅报告较好结果。

完整逐项分析见[误差记录（34 节）](tileops-large-only-early-diagnosis-20260909-cn.md)，
失败见[失败分类（13 节）](tileops-large-only-failure-analysis-20260909-cn.md)。
尚未唯一确定的根因明确为候选，不承诺一个修改就能使全部结果落入 10%。

## 6. 交付物与复核

- [217 个逐项结果 CSV](../manifests/tileops-large-only-final-case-table-20260910.csv)：
  实际 kernel/Op、参数、配置、输入 shape/stride/dtype、PrimFunc SHA、模型/实测/误差/状态。
- [完整最终汇总包](../manifests/tileops-large-only-final-report-20260910.tar.gz)：
  `progress.json` 含 226 类清单、217 case、513 session 的原始统计与排除；
  同包保存模型结果、TIR 和自动生成表。并非只包含成功项。
- [完整测例构造清单](../manifests/tileops-large-only-all-concrete-cases-20260909.json)。
- [证据索引](tileops-large-only-evidence-index-20260909-cn.md)：源码、模型、原始
  nsys/SQLite/监控/日志归档及 SHA256。大包必须连同文件交付，不能只交摘要。
- [最终环境快照](../manifests/tileops-large-only-environment-final-20260910.json)。
- 工具及补充测例的独立审阅已通过，见
  [桥接审阅](tileops-tools-bridge-review-20260909-cn.md)和
  [测例审阅](tileops-large-fixtures-review-20260909-cn.md)。

最终汇总只消费四批模型、六批运行时目录及两份明确排除清单；不重跑 GPU。
每批的 `freeze.json` 保留执行命令与来源，早期探索目录不混入最终精度统计。

用户另行要求接入的 HTML 报告修改只在本地展示/CLI 层，未部署到采集环境，
没有改变本轮冻结模型或 CUPTI 数值。GEMM 网页复用冻结结果，不能当作新一轮测量。

本轮工作止于扫描与归因。代码修复、额外测量、提交与推送不在此报告中宣称完成；
下一轮应先审阅统一修改方案，再验证原有 GEMM/Attention 等不退化。
