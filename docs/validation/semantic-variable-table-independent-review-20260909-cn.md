# 变量定义与引用表独立代码审阅记录

日期：2026-09-09。审阅方式：独立会话有限复审；先只读诊断，获授权后仅写入本记录。

## 结论与边界

**CODE PASS：针对本轮变量定义、引用与唯一计费迁移，未发现剩余阻塞问题。**

这一结论不代表全套测试全绿，也不代替正式九个测例、官方 capability、打包安装等交付证据。
本审阅实际执行了六个针对性检查，并对 persistent Attention 的 source DAG 阻断进行了严格的本轮前 baseline 对照。
该 persistent 问题在 baseline 和本轮代码中具有完全相同的诊断，列为本轮前已有的非阻塞 open question；不修改测试期望，也不在变量表任务内新增地址别名分析来追求全绿。随后补查的两条 R4 广播访问字节断言也在同一 baseline 中原样失败，详见下文。

## 本轮代码复审

审阅覆盖 `semantic_values.py`、`source_normalization.py`，以及抽取、schema、语义求值、work 投影、source DAG 和报告接线。重点检查定义身份、词法作用域、死定义、调用计算归属及旧表达式表的处置。

确认的实现边界：

- `KernelPlan.expressions` 仍是唯一表达式节点表；新增定义事实只引用现有事实 ID。
- 引用保留 `operand_ids → 定义根` 的语义追溯边，使用 `definition_id` 确立身份及计费边界。
- 局部定义求值优先于同名外部参数；局部常量不再注入全局名字字典。
- 正式 source DAG 入口统一执行 TVM Simplify，保存原始及分析 script 和摘要；不引入 GPU 编译产物或修改官方 cost。
- 地址 ALU 不单独计时仍是现有 work 粒度边界。GQA 地址中的 floor-div 不得因死 Bind 被省略而从访问语义中丢失；另用活跃 INT32 值计算检查官方容量。

初次代码审阅提出的问题及最终核查结果：

| 问题 | 最终修复与核查 |
| --- | --- |
| 控制独占引用未全部进入活跃根 | condition、token、work assignment 三类表达式统一进入 `control_roots`；活跃性和定义到控制的 typed dependency 共用此查询。 |
| 纯调用 effect 集合不匹配实际 schema | 抽取器和索引共用 `PURE_VALUE_EFFECTS = {pure_arithmetic, conversion, sfu}`；未知或有副作用调用仍保守处理。 |
| 表达式 Let 落入普通字段 fallback，忽略 body | 显式标为 unknown，保留未支持边界；本轮不要求完整实现表达式 Let。 |
| 包裹定义停在 call owner 后丢失 atomic 参数算术 | atomic 投影使用统一 histogram 计入自己拥有的参数计算，wrapper 不重复收费。语句形式从 payload 参数取 roots；空参数直接使用空 histogram。 |

## 实际执行的六个针对性检查

本地工作目录：`C:/Users/AG/新建文件夹/tilesight-for-tilelang-ir-python`。

实际命令：

```powershell
python -c "import sys; sys.path.insert(0,'src'); import pytest; raise SystemExit(pytest.main(['-q','tests/test_semantic_values.py','tests/test_dag_lowering_stage4_work.py','-k','atomic or control_only_use or exact_pure_sfu']))"
```

最终结果：`6 passed, 35 deselected in 0.71s`。

这六个 pytest 实例为：

1. `test_control_only_use_keeps_definition_live[condition_expr_id]`。
2. `test_control_only_use_keeps_definition_live[token_expr_ids]`。
3. `test_control_only_use_keeps_definition_live[work_assignment_expr_id]`。
4. `test_exact_pure_sfu_call_can_be_unused`。
5. `test_atomic_arguments_and_wrapper_are_charged_exactly_once`，其中同时检查表达式调用、wrapper 和语句 payload 参数。
6. `PointwiseAddressProjectionContractTest.test_atomic_is_projected_as_explicit_ideal_issue_work`，覆盖既有空参数 atomic 合同。

此前对相同修复范围的有限运行曾出现 `5 passed, 1 failed`，失败栈为无参数 atomic 仍调用 histogram，继而对旧空语义 stub 构造 `SemanticValueIndex`。最终上述六个检查通过，确认该回归已消除。

本地六个检查不需要 TileLang；未据此声称 TVM 节点合同或全套官方 capability 已全部通过。

## Persistent Attention 严格 baseline 对照

### 输入与环境

两组对照复用新目录中的同一 manifest 与 fixture 构造入口：

- 工作目录：`/home/ang.gao/tilesight-variable-table-T6m5l0`。
- manifest：`docs/manifests/dag-lowering-anchor-manifest-v2.json`。
- case：`attention_persistent_b1_h32_s2048_d128_fp16`。
- fixture helper：`experiments.reproducers.gate_dag_lowering_stage1_semantics.py` 的 `_resolve_symbol`、`_primfunc`。
- 按 manifest 的 `factory_symbol`、`factory_args`、`factory_kwargs` 构造 builder，再调用 `builder.get_tir(**get_tir_kwargs)`。
- 最后调用 `build_source_dag(prim_func, kernel_id='review-persistent')`。
- Python：`/home/ang.gao/miniforge3/envs/tilesight-tl012/bin/python`。
- TileOPs source：`/home/ang.gao/tileops-verified-z8Crl8/TileOPs/src`。

这复用了 `test_persistent_attention_reaches_official_native_dag_path` 的 PrimFunc 构造过程，并在其 source DAG 阻断位置进行比较；本审阅没有将这一诊断运行描述为完整官方 profile 测试通过。

| 对照 | 优先使用的 source 路径 |
| --- | --- |
| 本轮前 baseline | `/home/ang.gao/tilesight-cache-axis-fix-hkFeEe/src` |
| 本轮实现 | `/home/ang.gao/tilesight-variable-table-T6m5l0/src` |

baseline 运行显式打印并确认了实际导入路径：

```text
IMPORT /home/ang.gao/tilesight-cache-axis-fix-hkFeEe/src/tilesight_for_tilelang/__init__.py
```

baseline 使用如下环境顺序，复用新目录中的 fixture，而不导入新实现：

```text
cwd=/home/ang.gao/tilesight-variable-table-T6m5l0
PYTHONPATH=/home/ang.gao/tilesight-cache-axis-fix-hkFeEe/src:/home/ang.gao/tileops-verified-z8Crl8/TileOPs/src
```

### 对照结果

两者均返回：

```text
ASSESS partial ('unresolved_dependency_order',)
VNEXT_ACCESS_ORDER_UNRESOLVED: 23 个相同的 (buffer, action, action) 三元组
VNEXT_PERIODIC_PROJECTION_UNRESOLVED:
    ('loop:0006', 'loop:0009', 'loop:0032')
VNEXT_RESOLVED_SCHEDULE_PARTIAL reasons:
    ('physical_overlay_absent', 'unresolved_dependency_order', 'unresolved_periodic_loop')
```

此前还执行了两个较窄的诊断对照：在本轮代码中仅于内存移除全部 `producer_id` 以 `tilelang.variable` 开头的派生依赖后重投影；以及跳过规范化，直接抽取原始 PrimFunc。两者均保留相同 23 个 hazard。它们只能分别排除新增 typed 边与 Simplify；最终采用上面的真实 baseline 对照，才确认此失败在本轮之前已存在。

没有发现 typed dependency cycle；本轮诊断中的 `unresolved_dependency_evidence_ids` 为空。

### 已定位的既有缺口

22 个 hazard 涉及 `gi_*` scalar state 的初始化和控制访问。访问所属 region 的映射只从 semantic operations 填充，control 独占访问未登记，导致 generic prologue 到线程分区控制的顺序证明落入保守 fallback。具体已验证 `semantic_region_precedes(region:0011, region:0044)` 为 True。后续可依据控制本身拥有的访问补足精确 region，并复用既有结构顺序证明；不能把所有跨 actor 动作强行排序。

剩余一个是 output 两个不同线程分区的写入：

- `action:0076 / region:0203` 位于 `control:0016 (tx < 256)` 的 true 子树 `region:0072`。
- `action:0128 / region:0332` 位于其 false 子树 `region:0073`。
- 二者均处于外层 `control:0001 (tx < 128)` 的 false 子树 `region:0021`。
- 两个访问的 `region_shape` 都是 `(1, 64, 1, 128)`，序列起点分别为 `R` 与 `R + 64`；已检查的 `R` 表达式各项均带有因子 128。

这是并行线程分区，不能仅因位于不同分支就忽略 hazard，也不能把不同循环中的同名 `w/sub_idx` 当作同一实例。后续若扩展能力，可采用通用静态 tile 或模区间不相交证明：模 128 的写入余数分别为 `[0,63]` 与 `[64,127]`。这一新增能力不属于本轮变量表交付的阻塞要求。

## 补充：两条 R4 访问字节断言的 baseline 对照

按主执行会话报告的新代码失败信息，独立审阅使用上述相同 baseline source 优先路径、同一新目录测试文件，仅运行这两个目标测试。再次打印并确认实际导入的是 `/home/ang.gao/tilesight-cache-axis-fix-hkFeEe/src/tilesight_for_tilelang/__init__.py`。

实际 pytest 选择参数：

```text
-q tests/test_dag_lowering_stage4_work.py
-k 'test_attention_pointwise_bytes_use_unique_address_projection or test_attention_pointwise_work_matches_independent_manual_formulas'
--tb=short
```

baseline 结果：

| 测试 | 实际 baseline 失败 |
| --- | --- |
| `DagLoweringStage4WorkTest.test_attention_pointwise_bytes_use_unique_address_projection` | `self.assertTrue(proved_broadcast)` 失败，值为 False。 |
| `DagLoweringStage4WorkTest.test_attention_pointwise_work_matches_independent_manual_formulas` | `operation:0101` 子测试访问字节实际 98304，期望 65792。 |

工具输出汇总为 `2 failed, 1 passed, 17 deselected, 3 subtests passed in 12.76s`，其中第二项按 pytest 的 SUBFAILED 报告。这两种失败与主执行会话报告的新代码症状一致，证明均在本轮前已经存在。此补查不声称全面验证了广播地址模型，只将这两个确切断言归入既有非阻塞问题；未修改断言或实现。

## 最终交付证据指引

主执行会话提供了以下最终证据，作为本独立有限复审之外的交付材料：

- [九个正式源模型与 CUPTI 对照汇总](../manifests/large-kernel-variable-table-cupti-20260909.json)。主执行会话报告九个测例均产生报告，其中八个有身份匹配的 CUPTI，六个误差小于 10%；两个 Add 误差约为 10.51% 和 11.84%。
- [九个测例的原始报告归档](../manifests/large-kernel-variable-table-reports-20260909.tar.gz)。主执行会话报告汇总时逐文件核对当前 source hash 一致。
- wheel 隔离安装验证由主执行会话执行：导入 schema 1.36，156 个 Python 文件与 source 逐字节一致；wheel SHA-256 为 `41b86d4607e704557a3d8fbaa953fa6354c7eb432211023973fc1af39753ec07`。

本审阅没有重新运行以上九点模型或 wheel 验证，不能把主执行会话提供的结果写作独立重复验证。CODE PASS 与上述 persistent、两条 R4 字节断言的既有失败同时成立；本记录不声称全套全绿。

## 附录：前后完全相同的 23 个 hazard

以下列表来自已执行对照的工具输出，记录时没有为此重新运行模型。

```text
('buffer:0003', 'action:0076', 'action:0128')
('buffer:0032', 'action:0000', 'action:0135')
('buffer:0032', 'action:0000', 'action:0136')
('buffer:0033', 'action:0001', 'action:0139')
('buffer:0033', 'action:0001', 'action:0140')
('buffer:0033', 'action:0001', 'action:0142')
('buffer:0033', 'action:0001', 'action:0143')
('buffer:0034', 'action:0002', 'action:0153')
('buffer:0034', 'action:0002', 'action:0156')
('buffer:0034', 'action:0002', 'action:0162')
('buffer:0035', 'action:0003', 'action:0163')
('buffer:0035', 'action:0003', 'action:0164')
('buffer:0035', 'action:0003', 'action:0173')
('buffer:0035', 'action:0003', 'action:0174')
('buffer:0036', 'action:0004', 'action:0186')
('buffer:0036', 'action:0004', 'action:0189')
('buffer:0036', 'action:0004', 'action:0195')
('buffer:0037', 'action:0005', 'action:0196')
('buffer:0037', 'action:0005', 'action:0197')
('buffer:0037', 'action:0005', 'action:0206')
('buffer:0037', 'action:0005', 'action:0207')
('buffer:0038', 'action:0006', 'action:0152')
('buffer:0039', 'action:0007', 'action:0185')
```
