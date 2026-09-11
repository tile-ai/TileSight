# 当前支持范围

本文记录 2026-09-09 的纯 Python/TIR 路径验收结果。机器可读证据见
[`tileops-source-only-latency-stage6-summary.json`](manifests/tileops-source-only-latency-stage6-summary.json)。

## 验证环境

| 项目 | 内容 |
|---|---|
| TileLang | `0.1.12` |
| TileOps | `95ba6cae78856ec2f610535fde3d44df198d39e8` |
| TileSight | 官方仓库 `48e4158459bee5df830ae4ab7dda541edaa3dc4d` |
| 目标架构 | NVIDIA H200；数值来自 TileSight 的 H200 数据 |
| 取样方法 | 每个有官方测试参数的 TileOps kernel 类选择一个代表测试 |
| 执行边界 | 在首次 kernel 调用前停止；不执行目标 kernel |
| 本轮目标 | 验证建树、工作量、TileSight 阶段时间和完整模型时间；不比较 CUPTI 误差 |

## 全仓结果

| 状态 | 数量 | 说明 |
|---|---:|---|
| 源码中发现的 kernel 类 | 226 | TileOps 中的全部候选类 |
| 有可用官方测试参数 | 191 | 能够观察实际构造和调用入口 |
| 能取得唯一 PrimFunc | 172 | core adapter 的验收分母 |
| 完成语义树和依赖图 | 172 | 没有未知 operation 或未处置访问 |
| 得到官方 TileSight 阶段时间和完整时间 | 172 | 全部为有限正数 |
| TileOps 未暴露可分析入口 | 19 | 集成入口问题；没有进入 adapter |
| 当前没有代表测试参数 | 35 | 不属于本轮 191 个动态扫描分母 |

即：`172 + 19 = 191`。能取得 PrimFunc 的 172 个 kernel 已全部走同一条通用路径得到
TileSight 时间；没有按 GEMM、Attention、FFT、Conv 或 Reduce 的 kernel 名选择特殊解析器。
`TopkSelectorKernel` 的控制条件依赖运行时读取的数据，因此这些条件保留在语义树内部，不能被
误解释成 2048 个 launch 前即可选择的整 kernel 场景。它的 scenario 数为 0；当前使用有明确
结构证据的 `serial_source` 策略，把完整递归 RegionIR 交给官方 TileSight，并保守地按源码顺序
组合运行时分支。真正的 persistent GQA 则由独立结构证明选择 `native_assignment`，二者不会靠
异常回退相互切换。

全仓清单同时逐项核对了 2578 个语义操作、3733 个访存事实、3019 个 phase、3334 个拓扑事实、
4351 条 TileSight 官方资源绑定和 3609 个实际提交的 `Timing`。这些不是抽样计数：每个完整 kernel
都要求输入事实与输出处置的 ID 集合完全一致，并能够从保存的绑定重新算出提交给 TileSight 的时间。

172 个结果中，171 个也能在不增加上下文的通用 cost 预试算中直接闭合。一个 persistent GQA
需要按实际 `loop_range` 工作类别补入循环值；通用预试算明确返回不适用，正式 persistent 路径则对
每个类别重新计算 Work、访问字节和阶段时间，最后得到完整结果。这不是零成本回退。

19 个入口不可用项目仍逐项保留在 manifest 中。它们没有通过 `_compiled_fn`、CUDA 代码或私有缓存
反取 PrimFunc；TileOps 将来提供稳定入口后，可以直接进入相同的 172-kernel 路径。
正式 manifest 绑定了实际导入的 adapter Python 源树摘要、TileOps Git 提交、TileSight Git 提交和
两个外部 checkout 的 tracked-clean 状态。四个原始扫描分片也随正式证据归档，可重新生成汇总结果。

## 当前正式分析规则

- 一次分析一个明确选中的 PrimFunc，而不是自动合并整个算子启动的多个 kernel。
- 不要求用户声明 kernel 类型；程序按 TIR 中的 operation、access、loop、control 和 dependency 建图。
- 每个 semantic operation 恰好有一个 Work 处置；每个 semantic access 恰好有一个访存处置。
- 普通算术、SFU、矩阵乘、归约、TMA/普通访存和 shared-memory 服务都使用 TileSight 官方 H200
  能力换算阶段时间。
- 不属于显存、L2、L1.5 或 shared-memory 带宽层级的 barrier、local、fragment、register 和
  scalar-state 访问仍保留在树和处置账本中，但不虚构内存层级带宽成本。
- 普通有限程序按源码区域顺序组成 TileSight RegionIR；能够证明周期关系的循环另外得到 II。
- static grid 计算 wave 和尾 wave；已支持的 persistent Attention/GQA 按有序 CTA assignment 组合。
- 缺少必要信息时返回结构化不支持原因，不把未知工作记为零。

## 数值表示什么

TileSight 根据语义工作量、依赖和 H200 资源能力，估计优化良好实现可达到的时间。它不是目标 kernel
的 CUPTI 实测值。本轮只验证所有结果都能从正式通路产生、可追溯且为有限正数，不做 25% 误差验收。

安装 wheel 后的门禁还覆盖：

- GEMM、MHA 和 GQA 的 8192 规模测例；
- TileOps 中的 GEMM、dense GQA、FFT、Conv2d、LogSumExp 和 GELU 代表 kernel；
- 一个包含多种 `loop_range` 工作类别的 persistent Attention 深度测例。

## 当前明确不支持

- 自动合并一个算子启动的多个 kernel；
- 为 TileOps 没有暴露 PrimFunc 的入口反向恢复编译前程序；
- 读取 generated CUDA、PTX、cubin 或 SASS 来修正本路径；
- 使用本项目旧定标包、device query、NCU 或 CUPTI 计算本路径的阶段时间；
- 预测 shared-memory bank conflict、访存冲突或低质量实现造成的额外损失；
- 把 TileSight 找到的最好资源顺序宣称为当前 TileLang 实现的实际指令顺序。

旧物理路径、旧定标覆盖和 CUPTI 探索结果只作为历史研究证据，不定义本页的正式行为。尚未完成的工作
统一记录在[下一步工作](roadmap-cn.md)。
