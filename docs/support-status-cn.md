# 当前支持范围

本文记录 2026-09-03 的实际扫描结果。latency 历史清单见
[`tileops-calibration-closure-summary.json`](manifests/tileops-calibration-closure-summary.json)，cache/shared-memory 全仓结果见
[`tileops-cache-stage5-final-rescan-summary.json`](manifests/tileops-cache-stage5-final-rescan-summary.json)。

## 验证环境

| 项目 | 内容 |
|---|---|
| TileLang | `0.1.12` |
| TileSight | 官方仓库 commit `c8be8db` |
| GPU | NVIDIA H200，扫描环境与中途采样为 SM 1500 MHz、HBM 3201 MHz |
| 取样方法 | 每个 TileOps kernel 类选择一个官方测试参数 |
| 本轮目标 | 检查能否得到 TileSight 时间；暂不比较 CUPTI 误差 |

## 扫描结果

| 状态 | 数量 | 说明 |
|---|---:|---|
| 源码中发现的 kernel 类 | 226 | 全部候选 |
| 有可用官方测试参数 | 191 | 能够尝试构造 kernel |
| 成功取得 TIR | 172 | 已经进入本项目的通用分析路径 |
| 完整得到 TileSight 时间 | 137 | 所需操作、依赖、工作量和阶段耗时都齐全 |
| 尚未完整得到时间 | 35 | 程序可以读取，但仍缺少一部分分析信息 |
| TileOps 未暴露分析入口 | 19 | 无法在启动 kernel 前取得可分析的 PrimFunc |
| 当前没有测试参数 | 35 | 已发现类，但扫描器不知道怎样构造 |

`137 + 35 = 172`。这 172 个 kernel 中，已经识别出的工作类型都有对应的 H200 阶段耗时数据；35 个未完成
案例不是简单地“再测一张表”就能解决。

## 缓存与 shared memory 扫描结果

| 统计口径 | 输出 latency | 实际消费分层内存成本 | 比例 |
|---|---:|---:|---:|
| kernel class | 137 | 136 | 99.27% |
| numeric request | 151 | 146 | 96.69% |

146 个可用结果全部标记为 `cache_approximate`：它们使用理想合并 global 访存和 128-byte 对齐假设；其中 44 个涉及 shared memory 的 request 还使用无 bank conflict 假设。5 个 request 证据不足，明确返回 `cache_fallback` 并保留原 latency 路径；没有 `cache_failed`。

这一轮证明正式入口能产生并消费分层内存成本，不等于已经用 NCU/CUPTI 验证了数值准确度。详细证据、剩余边界和原始产物 digest 见 [Stage 5 收口报告](tileops-cache-stage5-final-closure-report-cn.md)。

## 35 个案例主要缺什么

同一个 kernel 可能同时缺少多项，所以下表数字不能相加：

| 问题 | 出现次数 | 含义 |
|---|---:|---|
| 一个函数中有多个 GPU 执行入口 | 10 | 当前只支持一个入口，不能擅自决定怎样拆分或合并 |
| 某个阶段的工作量不完整 | 19 | 知道它做了什么，但还不能确定计算次数或访存量 |
| 依赖或循环边界无法证明 | 15 | 不能可靠决定阶段顺序或重复次数 |
| 局部操作含义不完整 | 4 | 能看到结构，但还不能完整解释其中某个操作 |
| 访问次数仍是符号表达式 | 6 | 缺少具体参数，无法换算成字节数 |
| 已知工作没有对应计算方法 | 3 | 需要补一个可复用的阶段耗时计算组件 |
| TileLang 编译失败 | 1 | `BmmFp8Kernel` 在 TileLang lowering 内部失败 |

报告中会保留对应错误码，便于程序处理。修复时按共同原因修改，不按 kernel 名增加特例。

## 当前分析规则

- 一次分析一个明确选中的 PrimFunc，而不是整个 TileOps 算子。
- 不需要声明它是 GEMM、Attention、Conv、FFT 或 Reduce；程序直接使用操作和依赖关系。
- 已支持矩阵乘、显式 TMA、普通 global 访存、逐元素计算和归约的组合。
- 对访问和循环关系能够完整投影的 H200 kernel，支持 L1.5/L2/显存命中率与分层流量预测；证据不足时保留原时间结果并明确报告回退原因。
- 能处理一个 GPU 执行入口内的普通循环、重复流水循环和循环前后工作。
- 缺少信息时返回已经取得的内容和明确原因，不把未知操作记成零耗时。

## 时间数值表示什么

TileSight 根据操作依赖、硬件资源限制和 H200 小工作负载测量，寻找可达到的较好执行顺序。因此输出是
“良好实现可以达到的模型时间”，不是目标 kernel 的 CUPTI 实测值。

本项目不会用目标 kernel 的完整实测时间反推它自己的阶段耗时。相关实验见：

- [H200 GEMM 验证](validation/h200-gemm-workload-dag-validation-cn.md)
- [H200 Attention 验证](validation/h200-attention-dual-wg-validation-cn.md)
- [普通访存与逐元素计算定标](validation/h200-elementwise-global-fragment-calibration-cn.md)
- [全仓定标覆盖检查](validation/h200-work-calibration-closure-cn.md)

## 当前明确不支持

- 自动合并一个算子启动的多个 kernel；
- 自动处理一个 PrimFunc 中的多个独立 GPU 执行入口；
- 预测 shared-memory bank conflict、访存冲突或低质量实现额外造成的损失；
- 自动运行 NCU/CUPTI 并把实测结果写入报告；
- 从 SASS 自动恢复每个阶段的实际执行顺序；
- 把 TileSight 找到的最好顺序当成当前 TileLang 代码的实际顺序。

尚未完成的工作统一记录在[下一步工作](roadmap-cn.md)。
