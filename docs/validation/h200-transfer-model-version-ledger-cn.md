# H200 普通 global store 模型版本台账

本文件记录普通合并 global store workload 模型的每一次候选变化。旧版本的
manifest、分析器和报告不覆盖、不删除，便于复查公式变化和恢复到一个已经通过
产品 gate 的版本。

> “回退”只表示恢复到曾经通过完整 calibration、独立 holdout 和正式产品路径
> gate 的版本。失败或尚未验证的候选只能用于复现实验，不能作为产品回退点。

## 版本状态

| 版本 | 核心变化 | Calibration | 独立 holdout | 产品状态 | 主要证据 |
|---|---|---|---|---|---|
| v1 | 分离 CTA-local completion 与 global-memory service；建立 workload 级 H200 定标 | 完成 | 失败：6/54 超过 25%，最大 29.32% | 已退役，不可安装 | [`h200-transfer-t2-calibration-fit.json`](h200-transfer-t2-calibration-fit.json)、[`h200-transfer-t3-holdout-retired.json`](h200-transfer-t3-holdout-retired.json) |
| v2 | 尝试用固定/对数 partial-overlap 系数组合 local 与 service | 失败：3/438 超过 25%，最大 28.31% | 未运行 | 已退役，不可安装 | [`h200-transfer-composition-v2-fit-failed.json`](h200-transfer-composition-v2-fit-failed.json) |
| v3 | 将 local execution wave 与 CTA-assignment memory-service round 分开投影；无新增拟合参数 | 通过：0/438 超过 25%，最大 24.48% | 失败：5/54 超过 25%，最大 31.64% | 已退役，不可安装 | [`h200-transfer-spatial-v3-fit.json`](h200-transfer-spatial-v3-fit.json)、[`h200-transfer-spatial-v3-holdout-failed.json`](h200-transfer-spatial-v3-holdout-failed.json) |
| v4 | 保留离散 execution wave；初始 resident window 内按 assignment cohort 服务，超过 resident capacity 的 CTA 作为连续 device-resource demand，不再形成孤立单-SM串行尾轮 | 通过：0/438 超过 25%，最大 24.48% | 通过：0/54 超过 25%，最大 20.65% | 允许进入正式 oracle 接入 gate；尚不是产品回退点 | [`h200-transfer-spatial-v4-fit.json`](h200-transfer-spatial-v4-fit.json)、[`h200-transfer-spatial-v4-holdout-pass-20260907-cn.md`](h200-transfer-spatial-v4-holdout-pass-20260907-cn.md) |

## v1

- calibration pack digest：`40a1a91a407ee332a0b8215679b8d8e0c7c33f529c8570965754209487f42b1d`；
- calibration report digest：`8f88539ddf7da66d3f7663501d587c5846eebb904d377af3048823801d900eee`；
- holdout report digest：`19ac6a8e77869560355793aa2ed05b8bb03932a2d07bdde9727b7632e05fd301`。

退役原因：模型没有正确表达 local completion 与 resource service 在有限 grid 中
的组合关系。

## v2

- candidate pack digest：`70bd6c8527a216ccb1b5291fb6b7a83b0757b3b329d8c63a37e93414c6a9ee98`；
- fit report digest：`1ed07affc5a1048be187c5787da8c99fef8f10779084b45b3bf8a3b4962eb683`。

退役原因：一个固定或仅随 access rounds 变化的 overlap 系数不能表达有限 grid
的空间调度；候选没有进入 holdout。

## v3

- candidate pack digest：`a8fa945b4dd91d6f5719737053888e1eea394121b229da57872101214b0b9eac`；
- fit report digest：`d8d2af3fdd2e575a89fe468dab0dce45d7fe0e8d28072b8f479fc0e88156aede`；
- holdout report digest：`83817139e76ca7127d91921123f91fa44fc860f3de23ea4dff52b98433f56565`。

退役原因：把超过 resident capacity 的最后一个 CTA 记作孤立的单-SM
memory-service round，系统性高估 `grid=265` 尾部。详见
[`h200-transfer-spatial-v3-holdout-failure-20260904-cn.md`](h200-transfer-spatial-v3-holdout-failure-20260904-cn.md)。

## v4 的冻结约束

v4 可以使用 v1/v2 calibration 和已经退役的 v1/v3 holdout 做开发期反例检查，
但必须在读取下一套 holdout 时满足：

1. v4 公式、代码、模型包和新 holdout inventory 已提交并具有 digest；
2. 新 holdout 的 CUPTI duration 尚未产生或读取；
3. 新 holdout 使用与旧集合不同的 participating threads、rounds 和 grid；
4. 新集合覆盖小于一个 SM wave、接近 resident capacity、超过 resident capacity
   的非整齐 grid；
5. 分析器一次性给出 pass 或 `fail_retire_holdout`，失败后不得改写同一版本。

冻结身份：

- candidate pack digest：`2533dca3cfde62cee528c7a50a83881ab1038265fb3be4e20fbed7fc238bb0b5`；
- fit report digest：`bb5c3651fa8bd6d9bf14d4889f6a9a098ce548c6bf33c90abf01eec3a8085ec8`；
- holdout inventory digest：`86eaddbf14fa277724e758db2135c75a723ac94c6c43aef184f91aa6177cd8cd`。
- holdout report digest：`20bc7207c9e79e06058455bc2df903eaaafa8b80898298b5ebbc7ff137475a10`。
- formal-oracle candidate pack digest：`f927bf257927a530a899ebdff8f45a166743c4a061ba9d850d67af14de01b029`。

v4 已通过独立 primitive holdout，因此可以进入正式 oracle 接入和 P3 gate；在 P3
通过以前，它仍不是可回退的产品版本。

## 产品回退信息

当前还没有一个普通 global store 模型通过全部产品 gate。因此当前唯一安全行为仍是：

```text
新 transfer cost 未安装
→ 正式产品路径保持既有、已验证的 fallback 行为
```

只有某一后续版本通过独立 holdout，并通过
`TileLangWorkloadCostOracle -> model_native` 的 P3 回归后，才会在这里登记第一个
可回退的产品版本及其 pack digest。
