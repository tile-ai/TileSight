# H200 direct-global store spatial-v4 冻结记录

日期：2026-09-04  
状态：calibration gate 通过；新的一次性 holdout 已冻结但尚未测量；禁止产品安装。

## 1. 修改内容

v4 保留 v3 已经验证有效的离散 CTA-local execution wave。对于 global-memory
resource service，改为：

```text
initial resident window
  → 每个 cohort 最多向每个 SM 分配一个 CTA
  → 使用已有 per-SM 与 device bandwidth 定标

overflow CTAs
  → resident slot 释放后加入尚未排空的 device memory resource
  → 按 overflow total bytes / device bandwidth 形成连续服务量

phase completion
  → max(local execution-wave sum, total memory-resource service)
```

它没有新增自由参数。v3 留出集只用于识别“孤立单-SM尾轮”这一结构错误，没有
用于拟合数值参数。

## 2. Calibration gate

使用 v1 原始 calibration 和 v2 composition calibration，共检查 438 个
completion/composition 点：

| 指标 | 结果 |
|---|---:|
| error > 25% | 0 / 438 |
| median absolute relative error | 5.943% |
| mean absolute relative error | 7.074% |
| maximum absolute relative error | 24.479% |

另对 24 个超过 finite-acceptance 的 service surface 做审计：0 个超过 25%，
最大误差 17.204%。

机器可读结果见
[`h200-transfer-spatial-v4-fit.json`](h200-transfer-spatial-v4-fit.json)。

## 3. 全新 holdout

[`h200-transfer-spatial-v4-holdout.json`](../manifests/h200-transfer-spatial-v4-holdout.json)
在测量前冻结 54 个 case：

- participating threads：96、192、384；
- access width：4、8、16 B；
- access rounds：20、40；
- grid：131、263、397；
- requested residency：2 CTA/SM；
- 最大单 case allocation：2,439,168,000 B。

这些 participating-thread、round 和 grid 组合均未出现在 v2 的 calibration 或
v3 的已退役 holdout。grid 分别覆盖：小于一个完整 SM wave、接近 264 CTA
resident capacity、以及超过 resident capacity 133 个 CTA 的非整齐尾部。

## 4. 冻结身份

- pack：[`h200-direct-global-store-spatial-v4-holdout-candidate.json`](../manifests/h200-direct-global-store-spatial-v4-holdout-candidate.json)
- pack digest：`2533dca3cfde62cee528c7a50a83881ab1038265fb3be4e20fbed7fc238bb0b5`
- pack file SHA-256：`66ea4265ebac9fbee0505695d6c7e559c553f382bf3da2853613c2360c472668`
- fit report digest：`bb5c3651fa8bd6d9bf14d4889f6a9a098ce548c6bf33c90abf01eec3a8085ec8`
- fit report file SHA-256：`78d368c531cda4e4c7f3d88a2ef357d8779a5196f171990d6ebfc4396fd7ce3a`
- holdout inventory digest：`86eaddbf14fa277724e758db2135c75a723ac94c6c43aef184f91aa6177cd8cd`
- holdout inventory file SHA-256：`061acc409a30bd430b42a807c7d8b6446af752517fe9b669a4d21135c47da7d9`

## 5. 下一 gate

只有已提交的 v4 analyzer 可以读取这套 holdout。它必须一次性完成 54 个 case
的 CUPTI control/workload 配对并逐 case 检查 `absolute relative error <= 25%`。

通过 holdout 仍不等于产品完成；随后还必须把 cost contribution 接到正式
`TileLangWorkloadCostOracle -> TileSight model_native` 路径，并通过 P3 回归。
