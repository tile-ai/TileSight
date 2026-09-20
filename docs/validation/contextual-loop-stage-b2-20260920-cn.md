# 上下文循环 B2/B3 验证记录

> 历史记录：全 CTA 正式入口和全 CTA 证明批次均已停止，未产出最终成功结果。新方案只按计算量选一个代表，验证及计时另记；以下中间数值不能作为全域 latency 已通过的依据。

日期：2026-09-20。状态：实施中，尚未最终 CODE PASS。基线 `9065a328a9357d7da33cbabb89b61f8361a0e2d0`，沿用 A、named-barrier、B1 已审阅改动。

## 本轮改动

1. 时间次数依赖 CTA/状态时，使用明确类型转入上下文执行；先检查其它非时间数量，不靠报错字符串分流。
2. 各 CTA 分别保留完整同步、分支、数据依赖和有限 DAG；不将次数不同的 CTA 强行合并。
3. 检查单次 Work 数量和实际参与线程；满足条件后，官方计算/访存成本在本次分析内绑定一次。后续 CTA 复用这份静态输入，不复用执行图。没有磁盘或跨次缓存。
4. 单驻留、单波、独立 CTA 范围取完整 CTA 时间的最大值。报告提供最小值、加权平均值、最大值和 `max/mean-1`；默认 10% 提示阈值可配置，不作为准入条件。

仍不支持非均匀 CTA 的 runtime 观测分摊、多波组合或动态缓存状态。本轮不改变官方成本公式、访存利用率、驻留策略或四个已有示例的预期。

## 已完成验证

- Work/partition 新增 11 项及原 partition 12 项：23 passed。
- 后端及报告定向 38 项：typed 分流、真实输入摘要变化、成本绑定一次而 DAG 分别构建、完整 CTA max 与加权 mean、全零报告、阈值配置等。
- 含 B1/A/同步/有限状态的十个定向文件：106 passed、3 dependency skips。该数字含上述 38 项，不与其重复相加。
- 183 fresh TIR preflight 通过；CTA 0/124 的实际 Work/参与域证明通过，明确只代表两个 CTA，不代替完整 launch。
- 四个正式示例重跑均 complete，预测值与原冻结值精确相等：

| 示例 | kernel body，µs |
|---|---:|
| GEMM 8192³ | 2671.755831318539 |
| GQA，序列长度 8192 | 502.6986365502127 |
| Sum，8192² | 36.62140952380952 |
| GELU，67108864 元素 | 71.23139047619047 |

示例结果保存在仓库同级 `contextual-loop-validation-20260920/contextual-b2-examples-comparison.json`；远端 `contextual-b2-examples-01/` 保留报告及日志。

## 完整入口批次（进行中）

183 工作根 `/home/ang.gao/tilesight-preview-20260920-r29R3c`，隔离 checkout `contextual-b2-checkout`。
TileOps `95ba6cae78856ec2f610535fde3d44df198d39e8`，TileSight `48e4158459bee5df830ae4ab7dda541edaa3dc4d`，TileLang 0.1.12。

固定测例 `attention_persistent_b1_h32_s2048_d128_fp16`：132 个 CTA，fresh `get_tir` 摘要 `d636eb7b89fc69285fc8f0e4589133e71d4f5d0ee6d2ef5a47d0502fd397721d`。
运行 `validate_contextual_public.py`，由正式 `profile_source_primfunc` 生成完整结果；禁 compile/lower/device init，`CUDA_VISIBLE_DEVICES=`。包装函数只记录调用次数，不替换结果。

批次输出目录 `contextual-b2-public-01/`，应核验全部 132 个 CTA、官方成本各绑定一次、每个 CTA 的有限 DAG、最终 max 选择和报告字段。未完成前不宣称已得到正式 latency。

本地 `tests/` 产品套件完成：**1352 passed、212 dependency skips、278 subtests passed、1 collection warning，303.55 秒**；输出仓库同级 `contextual-loop-validation-20260920/contextual-b2-product-tests.xml`。本地没有 TileLang/固定官方源码等完整依赖，不能据此宣称完整依赖环境全部通过。旧 13 条 persistent 测试失败仍属 C 待迁移事项；本轮没有新增 skip、删断言或修改成功目标来隐藏它们。

## 审阅补充与证据版本

独立审阅要求补齐 quantity context 身份检查，以及原动作投影之外的 source-entry Work 证明。两项最小修改仅发生在 `model/graph/contextual_cta.py`，不改变执行生成、图、官方成本或报告计算。最终版新旧 partition 27 passed；连同后端/报告六个文件 65 passed。独立 reviewer 已关闭两项代码问题，最终 CODE PASS 仍等待全域证据。

正在计算数值的 `contextual-b2-checkout` 保持原冻结版本，不用新文件覆盖运行进程。最终源码位于另一个 `contextual-b2-checked-checkout`。其 fresh CTA 0/124 检查已通过，包括 source-entry，约 50.64 秒；本地材料为 `contextual-b2-checked-work-summary.json`，仍只代表两 CTA。

原完整入口脚本只输出计划摘要，未单独保存所有计划，无法直接复用它们运行最终后置检查。经独立审阅同意，补做一次最终版 132 CTA 执行/Work 检查并保存计划，不重复绑定成本、不重复四例。应按完整 CTA 坐标逐一核对新旧 `execution_plan_digests` 完全相同，且最终 Work 证明完整；官方输入与成本代码也必须相同。新的 partition 摘要会因补充证明而变化，须单独保留，不修改原数值证据中的旧摘要引用。这是分层验收，不宣称执行了一次最终版全路径重跑。
