# softcap Attention 的 NCU 驻留检查

2026-09-11，用户在183终端通过sudo完成采集；本会话只读取报告。GPU0 H200，kernel为仓库 `examples/kernels/softcap_attention.py`，B1/H16/Hkv16/S8192/D64、FP16、softcap50，与此前CUPTI测例的Python/TIR摘要一致，抽样正确性通过。

## 结论

NCU根据实际launch资源报告最多 **1 CTA/SM**，并非源层模型输入的6个。寄存器和当前shared-memory配置分别都将驻留数限制为1。

| 项目 | NCU |
|---|---:|
| grid / CTA总数 | (128,16,1) / 2048 |
| threads/CTA | 256 |
| 寄存器/thread：使用 / 分配 | 240 / 240 |
| 当前SM shared-memory配置 | 65536 B（64 KiB） |
| 每CTA dynamic shared | 40960 B（40 KiB） |
| 每CTA static shared | 1024 B |
| 每CTA driver shared | 1024 B |
| 每CTA shared总分配 | 43008 B（42 KiB） |
| 寄存器限制 CTA/SM | 1 |
| shared-memory限制 CTA/SM | 1 |
| warp容量限制 CTA/SM | 8 |
| barrier限制 CTA/SM | 16 |
| block架构上限 | 32 |
| 理论active warps/SM | 8 |
| 理论warp occupancy | 12.5% |
| 实测平均active warps/SM | 7.920173 |
| 实测平均warp occupancy | 12.375270% |
| NCU本次单kernel时间 | 6.325920 ms |

shared容量检查为floor(64/42)=1。H200架构最大shared容量228 KiB不等于本次launch选择的64 KiB。不要仅根据峰值shared容量声称kernel可驻留6 CTA。

active warp统计不是逐时刻CTA轨迹，但与每SM约一组8个warp的运行一致；不能将12.375% warp occupancy解释成Tensor Core利用率。本次没有采集tensor-pipe利用率。

## 对预测误差意味着什么

- 实验分支源估计6 CTA/SM，预测0.605833 ms；该并行条件不符合本次实际launch资源限制。
- 保留相同Phase成本、旧1 CTA/SM组合的预测为1.176696 ms。
- 独立三轮CUPTI主对照为6.365723 ms，所以即使使用1 CTA/SM，仍低估约81.52%。驻留假设只能解释一部分差异，不能据此宣布主要误差已解决。
- 不改变kernel、TileSight成本数据、adapter策略或频率；NCU数据仅用于诊断，未注入source-only正式模型。

## 证据与限制

原始远端目录：`/home/ang.gao/gemm-attention-cupti-20260911-gaZICq/softcap-occupancy.*`。

本地副本：`artifacts/gemm-attention-cupti-20260911/ncu/`，保存 `.ncu-rep`、raw CSV、输入metadata与TIR。

使用NCU2026.1.1的LaunchStats/Occupancy；目标1次、1 pass，`--profile-from-start off --clock-control none --cache-control none`。复用测量driver内的 `measurement.source` 仍写着历史CUPTI/Nsight Systems来源，该字段不用于判断本次采集器；本次采集器明确是NCU，原文件不篡改。

metadata前后设备读数均1500/3201 MHz，但NCU报告保留“without fixed GPU frequencies”警告，本次没有全程频率监测，因此不声称该单次时间是严格锁频统计。精度对照仍使用此前重复CUPTI值，而不以NCU单次时间替代。此限制不改变报告中实际launch资源预算为1 CTA/SM的结论。
