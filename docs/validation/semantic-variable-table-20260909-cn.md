# 变量定义与引用表：实施与验证

日期：2026-09-09。设计依据：[变量表计划](../semantic-variable-table-plan-cn.md)。
状态：实现完成，独立设计与代码复审通过。本轮目标通过；三项既有测试失败保留，见第 6 节。

## 1. 改了什么

```text
Python 构造函数 → 原始 PrimFunc
  → TVM TIR Simplify（原始与分析用 TIR 都留存）
  → 原有 semantic expression 表 + 新增 variable_definitions
  → SemanticValueIndex
      ├─ 求值、地址和条件：沿引用追溯
      ├─ 工作量：停在定义引用或其他操作拥有的调用处
      └─ 依赖：定义操作 → 消费操作/控制节点
  → 原有 Work 与官方 TileSight H200 cost
  → 官方 DAG/有限区域分析 → kernel-body latency
```

没有更换 TileSight 数据，没有新增定标，没有从 kernel 名字选择处理方式，没有读取 CUDA 或更低层编译产物。
局部变量绑定使用 TIR Var 身份及作用域，不再使用同名字符串恢复局部定义。

原来的 `KernelPlan.expressions` 不删除、不复制。新增定义表只引用现有表达式和操作 ID。
结构版本由 1.35 升至 1.36；旧 JSON 继续作为历史记录，不自动猜测新定义关系。
只读地址遍历暂时仍可使用保留的 operand 边；计算遍历使用明确的所有者规则。

## 2. 报告与复算接口

- `source_normalization`：规范化方法、TVM 版本、原始/分析用 TIR 的全文与 SHA256。
- `semantic_values.definitions`：变量定义 ID、名称、表达式、所属操作、区域、循环域、引用及是否活跃。
- `source_work` 的工作量归属记录：未使用的纯定义记为 `unused_pure_definition`，不是未知工作量。
- 原有阶段成本与 TileSight 输入证据保持原接口；变量表不存储第二份成本。

独立调用的参数计算由该调用计费；例如 `t=atomic_add(ptr,a+b)+1` 中，atomic 操作包含参数 `a+b`，
定义 t 只计外围 `+1`，消费者引用 t 不再重算两者。原子冲突模型不属于本轮新增能力。

## 3. 模型测例和实测来源

在 183 的独立目录运行正式 `profile_source_primfunc()`。TileOps 版本
`95ba6cae78856ec2f610535fde3d44df198d39e8`，TileSight 版本
`48e4158459bee5df830ae4ab7dda541edaa3dc4d`，TileLang v0.1.12。

测例仍通过原来的 TileOps Python 构造入口取得 PrimFunc。对外原始 PrimFunc 摘要与此前 CUPTI 的
源码身份相匹配；内部 Simplify 的不同摘要单独记录，不伪装成原始输入。

本轮没有重新采集 CUPTI。对比复用 2026-09-09 的三个稳定会话，每会话 20 次 launch：H200 GPU 1，
SM 1500 MHz，显存 3201 MHz，GPU UUID `GPU-3a3112ff-837c-3b87-38d1-cb203d656589`。
实测归档 SHA256 为 `0f40c699208771f754357018dd86bae570209741ade3ed2bcaf22b574d12c667`。
计时来自 CUPTI kernel activity，不是 CUDA event；CUPTI 数值不传给模型。

Attention 与 GQA 均为 TileOps `GQAPrefillDenseFwdKernel`，不是独立 FA3 库。
B=1、Hq=16、Hkv=16 或 4、D=64、noncausal、tile=64×64、stages=2、threads=128。
GEMM tile=128×128×64、stages=3、FP16；Add 为 FP16、256 threads、每线程 4 个元素。

## 4. 数值解释边界

模型比较使用官方搜索返回的最佳 kernel-body 预测。搜索未穷尽时继续明确报告，不宣称全局最优；
同时保留最差搜索结果，不能把最佳预测的误差结论套用于整个范围。

8K/16K noncausal Attention 的满 tile 越界 mask 由 TIR Simplify 化简，避免把恒假判断的计算当作
运行期计算。尾块、causal 和数据相关条件必须保留，已有针对性测试。

Add 的 `idx=i*4+j` 经 Simplify 内联进读写地址后，残留 idx 定义不再活跃，因此不再单独计费。
访问地址与字节数保留。当前模型沿用“地址表达式供访问分析、不单列地址 ALU 时间”的粒度；
这不是证明实际 GPU 没有地址指令。Add 的误差仍单独报告，不以此宣称访存模型问题已经解决。

16384³ GEMM 仍检查能否得到模型时间，但原有 CUPTI 不稳定，不纳入精度通过数量。

## 5. 审阅与已知边界

设计先经独立 session `review_variable_table_plan` 审阅通过，再实施。
代码复审检查了控制条件/同步 token/工作分派的变量引用、纯调用 effect、调用参数的唯一计算归属，
以及表达式级 Let 的不完整标记。

当前固定 TIRX 版本提供 Bind，但没有 LetStmt 构造器；实际 Bind 的作用域与同名不同 Var 已测。
LetStmt 访问器按统一路径实现，但此版本的构造测试明确跳过。任意表达式级 Let 暂不解释为完整工作量，
保留 unknown。复杂表达式跨循环提升、地址 ALU 独立计费与 buffer SSA 留待后续实际需求，不继续无限扩张。

## 6. 验证结果与未通过项目

| 验证 | 结果 | 说明 |
|---|---|---|
| 本地变量表、source binding、cache、Phase 3 schedule | 78 passed、7 skipped、4 subtests passed | 7 项真实 TIR 测试转到 183 运行 |
| 本地补充变量表与 R4 work | 21 passed、18 skipped、7 subtests passed | 包含 atomic 表达式/语句/空参数；跳过项需要 TileLang |
| 183 变量表与官方 H200 capability | 36 passed、1 skipped、19 subtests passed、1 failed | failed 为既有 persistent 依赖顺序问题 |
| 183 最终变量表与 R4 work | 39 passed、1 skipped、19 subtests passed、2 failed | skipped 为本版本无 LetStmt；failed 为两条既有广播流量断言 |
| wheel 构建、隔离安装与导入 | 通过 | `python -I` 导入新模块、结构版本 1.36 |
| wheel 内容核对 | 通过 | 156 个 Python 文件与最终 src 逐字节一致，无额外/缺失 Python 文件 |
| 最终源码九点模型重跑 | 9/9 得到有限 kernel-body latency | 源码 SHA、原始 PrimFunc SHA 和报告 SHA 已冻结 |

这里按每次有明确范围的运行分别报告，不把重复测试相加冒充覆盖数量。代码修复后的 atomic 和新增条件
保留测试在最终变量表组中通过；没有重复执行整仓扫描。

三个既有失败都由独立 session 用 `/home/ang.gao/tilesight-cache-axis-fix-hkFeEe/src` 作为实际导入路径，
与当前目录中的同一 fixture 作对照确认：

1. persistent Attention：新旧都出现相同 23 条访问顺序诊断及 3 个未解决 periodic loop。
   22 条涉及控制访问缺失所属区域，另 1 条需要并行线程分区写入的地址不相交证明。
2. `test_attention_pointwise_bytes_use_unique_address_projection`：新旧都无法证明该测试期望的广播。
3. `test_attention_pointwise_work_matches_independent_manual_formulas` 的 `operation:0101`：
   新旧访问字节数均为 98304，测试预期均为 65792；计算工作量断言通过。

这些项目没有被删除、改为跳过或修改期望。它们是需要后续统一处理的访问证明/计数问题，
不是本轮“引用导致重复计算”修复的一部分。**本轮复审通过不表示全部既有测试全绿。**

wheel SHA256：`41b86d4607e704557a3d8fbaa953fa6354c7eb432211023973fc1af39753ec07`。

## 7. 最终九点结果

单位为毫秒；误差为 `(模型最佳预测 / CUPTI - 1) × 100%`。

| 测例 | 模型最佳预测 | CUPTI | 误差 |
|---|---:|---:|---:|
| GEMM 8192³ | 2.417244 | 2.418751 | −0.0623% |
| GEMM 16384×4096×8192 | 2.417244 | 2.414159 | +0.1278% |
| MHA 8K | 0.851599 | 0.868106 | −1.9015% |
| MHA 16K | 3.385087 | 3.355848 | +0.8713% |
| GQA 8K | 0.851599 | 0.874394 | −2.6070% |
| GQA 16K | 3.385087 | 3.379096 | +0.1773% |
| Add 67,108,864 元素 | 0.108143 | 0.097855 | +10.5135% |
| Add 134,217,728 元素 | 0.216068 | 0.193199 | +11.8372% |
| GEMM 16384³ | 23.687438 | 不稳定，不参与精度判定 | — |

本轮六个精度目标全部小于 10%。Add 仍超线，由上轮 +15.45% / +16.83% 降至上表数值，原因见第 4 节；
没有新增访存修正系数。GEMM 几乎不变，Attention/GQA 不再重复计算被化简掉的条件和引用定义。

完整机器记录包含 TileSight 最好/最差搜索结果、阶段时间、比较身份、参数和源文件摘要：

- [九点比较清单](../manifests/large-kernel-variable-table-cupti-20260909.json)
- [九份原始模型报告](../manifests/large-kernel-variable-table-reports-20260909.tar.gz)
- [独立审阅与严格基线对照](semantic-variable-table-independent-review-20260909-cn.md)

原始报告归档 SHA256：`0aea5f16d59f411ce74d8754309feb7ed00d67b7b6003a79b70ccdcd9f2b74b0`。
比较清单按最终 src 的逐文件 SHA256 核对每份报告；不接受旧源码报告混入。

复算命令（环境需能导入所记录的 TileOps、TileLang，并通过 `TILESIGHT_SOURCE_ROOT` 指向对应 TileSight）：

```powershell
python tools/compare_corrected_large_kernel_model.py --manifest docs/manifests/large-kernel-cupti-freeze-20260909.json --output MODEL_DIR
python tools/summarize_corrected_large_kernel_comparison.py --models MODEL_DIR --captures CUPTI_CAPTURE_DIR --source-reference current --output SUMMARY.json
```

CUPTI 使用经过设备与冻结条件补充确认的三个稳定会话，完整身份核对来自比较清单；不重新采集或拟合。
