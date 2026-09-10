# 结构修正后的正式入口与 CUPTI 对比

> 后续状态：本报告记录的两处完整组合阻断已修复，见
> [修复与新对比](large-kernel-native-boundary-fix-20260909-cn.md)。以下保留修复前结果，不覆盖历史证据。

## 结论

本轮重跑 9 个冻结测例的正式 Python/TIR 模型入口：2 个 Add 得到完整 kernel 预测，7 个
GEMM/Attention/GQA 在完整 RegionIR 组合处停止。后者的周期 DAG 已通过上一轮验证，但
尚未成功接入完整 kernel 延迟组合。不能把“周期图可计算”描述为“完整模型已可与 CUPTI 比较”。

2 个 Add 分别高估 15.45% 和 16.83%，均超过 10% 问题线。其他 7 项没有本轮完整预测值，
不计算误差、不沿用修正前的错误预测，也不把周期主体时间当成 kernel 时间。

本轮没有修改生产代码、TileSight、定标数据、TileOps 或 CUPTI 测量程序。
只新增运行和汇总脚本、结果记录。没有新采 CUPTI；已核对原始测量身份并复用已有数据。

## 对比口径与实验身份

- 模型：183 上运行 `profile_source_primfunc` 正式入口，输入仍由原冻结 TileOps builder 的
  Python → `get_tir` 得到。全部 154 个生产 Python 文件的 SHA256 与上一轮结构验证一致。
- TileOps：`95ba6cae78856ec2f610535fde3d44df198d39e8`；TileLang 0.1.12。
- TileSight：`48e4158459bee5df830ae4ab7dda541edaa3dc4d`，`H200_SXM.microbench`。
- CUPTI：复用 2026-09-09 的原始 Activity 数据；183 的 H200 GPU1，
  UUID `GPU-3a3112ff-837c-3b87-38d1-cb203d656589`，SM 1500 MHz、显存 3201 MHz。
- 每个有效测例 3 个独立 session，每组 20 次 launch；正式值为三个中位数的中位数。
  capture 使用不重叠的 tensor clone，不显式刷新 L2，不扣除 admission。
- 8 个稳定测例的全部三组 `compiled_kernel_identity.primfunc_sha256` 与本次输入的
  `PrimFunc.script()` SHA256 一致；也从逐 launch 原始 duration 重算并核对 session 中位数。
  这是被测程序未变化的证据，不意味着模型代码未变化：当前模型已包含上一轮结构修正。
- 16384³ GEMM 仍保留原始设备/组内计时不稳定状态，不将两组探索数据冒充三组正式结果。
- 两个 Neg 在此前正确性检查失败，不进入本轮 9 个结构验证输入；没有更换 kernel 规避失败。

按本次用户确认，`search_complete=false` 只披露未穷举，不单独阻止误差比较；best/worst
只能称为已搜索顺序中的最好/最坏。本轮 7 项没有预测的原因是**完整图组合失败**，不是搜索未穷举。
此口径用于本次比较，不回写、改写上一轮冻结报告的历史结论。

## 结果

所有时间单位为 µs；误差为 `(预测 - CUPTI) / CUPTI`。

| 测例 | 当前完整预测 | CUPTI | 误差 | 本轮状态 |
| --- | ---: | ---: | ---: | --- |
| GEMM 8192×8192×8192 | — | 2418.751 | — | 完整图组合失败 |
| GEMM 16384×16384×16384 | — | 无有效正式值 | — | 完整图组合失败；计时不稳定 |
| GEMM 16384×4096×8192 | — | 2414.159 | — | 完整图组合失败 |
| MHA，S=8192 | — | 868.106 | — | 完整图组合失败 |
| MHA，S=16384 | — | 3355.848 | — | 完整图组合失败 |
| GQA，S=8192，Hkv=4 | — | 874.394 | — | 完整图组合失败 |
| GQA，S=16384，Hkv=4 | — | 3379.0955 | — | 完整图组合失败 |
| Add，2²⁶ elements | 112.971166 | 97.855 | +15.4475% | 超过 10% |
| Add，2²⁷ elements | 225.715026 | 193.199 | +16.8303% | 超过 10% |

Attention/GQA 均为 FP16、B=1、Hq=16、D=64、非 causal；MHA Hkv=16，GQA Hkv=4；
tile 为 64×64、stages=2、threads=128。GEMM tile 为 128×128×64、stages=3。
Add FP16、`register_copy`、threads=256、每线程 4 元素。完整参数、session 分布、身份摘要见
[机器可复算结果](../manifests/large-kernel-corrected-model-cupti-20260909.json)。

计数：尝试 9；有完整预测 2；有稳定且身份一致的 CUPTI 8；可比较 2；10% 内 0，超线 2。

## 阻断与差异分析

### 1. 跨线程角色的周期合并仍受平面顺序限制

三个 GEMM 都由正式入口的 `_partition_static_phases` 拒绝：

```text
non-periodic phases are interleaved with the selected periodic body:
phase:85791559b4cc260e8c7c
phase:93f0b9765c31dd124688
```

前者来自 consumer 分支控制 `control:0005`，后者是该分支周期循环前的 `tl.tileop.fill`
（`operation:0010`）。它们不属于循环体，但在语法遍历顺序上处于 producer 循环之后、
consumer 循环之前。两个线程角色的循环已经合成同一张周期 DAG；旧组合器却要求该 DAG
的 phase 在平面列表中连续排列，因此无法安置这两个节点。证据强度：已确认。

后续方向：根据区域归属和数据依赖放置线程角色的循环前/循环后操作，而不是要求平面序号连续。
不能删除清零或控制节点来绕过检查，也不应按 GEMM 名称增加分支。

### 2. 条件裁剪结果没有统一传入完整循环绑定

四个 MHA/GQA 都在官方 `model_native` 校验时拒绝：

```text
PeriodicAxisIR binding for source_periodic_0 must contain exactly
that loop's phases in its body
```

实际对照：周期 DAG 为 20 个 phase，完整 execution region 的同一循环仍有 26 个。
额外 6 个是已经证明不执行的边界分支：1 个控制 phase 与 5 个 operation phase
（`operation:0009` 到 `operation:0013`）。没有 DAG phase 缺失；是完整区域多保留了
不执行的 phase。证据强度：已确认。

后续方向：Work、周期 DAG、完整 RegionIR 共用同一份分支求值和活动 phase 集合。
不能只在最终报错处过滤某些 ID，也不能取消官方的 phase 集合一致性检查。

### 3. Add 仍稳定高估，不是本轮结构修正引入

两个 Add 的完整预测与上一版逐值相等。以 2²⁶ 为例，每 CTA 的正式 Timing 为：

- 两次读和一次写：每次 DDR 主导的完成时间 71.517460 ns；
- 两个 CUDA resource phase：9.714633 ns 和 3.039155 ns；
- 当前组合按顺序相加，得到 227.306169 ns/CTA；
- 65536 CTA、132 SM、固定 1 CTA/SM，模型按 497 个 wave 得到 112.971166 µs。

两个规模对应模型等效带宽约 3.56 TB/s、CUPTI 逻辑有效带宽约 4.12–4.17 TB/s。
这是逻辑字节除以总时间，不是硬件实测 DDR 带宽或 cache hit-rate。

已确认：当前固定 1 CTA/SM、各 phase 串行组合和官方 service 的联合结果偏慢。
尚不能确认：其中多少来自 service、多少来自跨 CTA 重叠、多少来自实际实现效率。
统一使用 IR threads/shared-memory 推导驻留上界的计划尚未接入，本轮不通过选择驻留数拟合 CUPTI。

## 下一步与证据位置

先修复上述两处**通用完整区域组合**，再重跑这 9 项的正式模型。不能从第一轮周期验证直接
跳到“GEMM/Attention 精度已得到结论”。统一 source-level 驻留推断随后验证，沿用既定不分类 kernel 的原则。
本轮只记录，不实施这些修改。16384³ 的 CUPTI 重采留到完整预测可用且设备状态稳定时。

当前完整模型原始 JSON：183 的
`/home/ang.gao/tilesight-structure-check-2u8ucE/comparison-public/`。
旧 CUPTI 原始归档 SHA256：
`0f40c699208771f754357018dd86bae570209741ade3ed2bcaf22b574d12c667`。
本机已下载并核对归档，原始模型及 CUPTI 文件均未覆盖。

运行入口：`tools/compare_corrected_large_kernel_model.py`；
复算入口：`tools/summarize_corrected_large_kernel_comparison.py`。
汇总 JSON 保存各个模型报告和 session 原始文件的 SHA256，以及生产源码完整摘要映射。
