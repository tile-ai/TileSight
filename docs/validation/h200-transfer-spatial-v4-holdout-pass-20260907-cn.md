# H200 direct-global store spatial-v4 留出集通过记录

日期：2026-09-07  
结论：primitive holdout `pass`；允许进入正式 oracle 接入 gate，尚未成为产品回退点。

## 1. 实验身份

- GPU：锁频 NVIDIA H200；
- GPU UUID：`GPU-777ba55d-d138-d53a-4036-ffeba650c10f`；
- SM / memory clock：1500 / 3201 MHz；
- case：54；
- 每个 case：20 对 CUPTI zero-work/store-work observation；
- observation 总数：1080；
- inventory digest：`86eaddbf14fa277724e758db2135c75a723ac94c6c43aef184f91aa6177cd8cd`；
- model pack digest：`2533dca3cfde62cee528c7a50a83881ab1038265fb3be4e20fbed7fc238bb0b5`；
- run identity digest：`d38f69e4f5d20817a81af1e366db33143a44b33dc590a3989a7213b6fd78c6b2`；
- compilation digest：`9235aeee3c99e17cf867a8f41b1b27183386fe584a2d27757cb14a2d467cbef5`；
- report digest：`20bc7207c9e79e06058455bc2df903eaaafa8b80898298b5ebbc7ff137475a10`；
- report file SHA-256：`bedac5dee8a8bc283ffb385a128871a6239d7fc08c89217813d478bfc7db1c4f`。

机器可读逐 case 结果见
[`h200-transfer-spatial-v4-holdout-pass.json`](h200-transfer-spatial-v4-holdout-pass.json)。

## 2. Gate 结果

| 指标 | 结果 |
|---|---:|
| median absolute relative error | 8.484% |
| mean absolute relative error | 8.402% |
| mean signed relative error | -8.383% |
| maximum absolute relative error | 20.647% |
| error > 25% | 0 / 54 |

所有 participating-thread、access-width、round 和 grid 分组的最大误差也都不超过
25%。分析器返回 `product_installation_allowed=true`，含义是该 primitive 模型可以
进入正式接入验证，而不是已经完成产品验证。

## 3. 数据隔离

- v4 公式、模型包、分析器和 inventory 在 CUPTI 测量前已提交为 `d4d1fa0`；
- 新 holdout 的 participating threads 为 96/192/384，rounds 为 20/40，grid
  为 131/263/397；
- `holdout_used_for_fitting=false`；
- 本次分析只运行一次，没有根据留出结果修改 v4 数值或重跑样本。

## 4. 下一步

1. 从冻结 candidate 机械生成数值完全相同的 product-candidate pack，并绑定本报告；
2. 将 exact direct-store access stream 接入正式
   `TileLangWorkloadCostOracle -> TileSight model_native`；
3. 保留 cache provider 对层级 resource service 的所有权，不允许它覆盖 CTA-local
   completion；
4. 使用冻结的 P3 replacement inventory 做正式入口的独立验证；
5. 只有 P3 全部通过后，v4 才能登记为产品回退点。
