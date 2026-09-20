# Stage C：Work 测试迁移与旧 multiplicity helper 调查

日期：2026-09-20。范围：S4 六项 persistent 测试及旧 helper 调用盘点。产品代码不在本次修改范围；旧 helper 的问题仍未关闭。

后续状态更新：用户随后批准退出两个旧 helper，按[统一账本方案](../plans/work-accounting-unification-20260920-cn.md)实施。旧问题通过移除无正式消费者的旧合同、迁移有效测试责任处理，不是修好了旧算法。本文保留 Stage C 当时的调查事实；当前状态及替代覆盖见[新验证记录](work-accounting-unification-20260920-cn.md)。

实施依据：[Stage C 方案](../plans/contextual-loop-stage-c-test-migration-20260920-cn.md)。正式最大计算量代表路径的结果见[一次正式入口验证](max-compute-cta-20260920-cn.md)，本文的测试不会另跑成本绑定或 GPU。

## 1. 先记录原测试失败

在 183 的 `max-compute-checkout` 使用完整 TileLang/TileSight 依赖、禁用 GPU 可见性，迁移前单独运行 `tests/test_dag_lowering_stage4_work.py`：

- 9 条 failure records、16 passed、17 subtests passed，11.14 秒；failure records 来自六个函数，四公式函数有四条子项失败。
- XML：`/home/ang.gao/tilesight-preview-20260920-r29R3c/stage-c-s4-before.xml`。
- TMA 单次 expected 为 16384/32768 B，旧 raw 路径得到 65536/131072 B；不能把四倍输出改写为正确预期。
- 四个 pointwise 公式的旧 raw Work 为 symbolic；histogram 因而没有完整的 SFU 项。
- 旧 multiplicity validator 对 persistent raw 输入有十项因子闭合错误：pointwise `operation:0037/0038/0039/0089/0090/0091`；contraction `operation:0071/0072/0123/0124`。这些是本次冻结原输入的定位号，不用于新测试或产品分类。

复现命令（从 checkout 根目录）：

```sh
CUDA_VISIBLE_DEVICES= \
PYTHONPATH=src:runtime/src:/home/ang.gao/tilesight-preview-20260920-r29R3c/tileops-95ba-anchor/src \
TILESIGHT_SOURCE_ROOT=/home/ang.gao/tilesight-official-clean-48e4158-sw7etf/TileSight_author \
V2P_NUM_SMS=132 TILELANG_DISABLE_CACHE=1 PYTHONDONTWRITEBYTECODE=1 \
/home/ang.gao/tilesight-source-venv-final-gvyoKK/bin/python -m pytest -q \
tests/test_dag_lowering_stage4_work.py --tb=short
```

## 2. 六项测试改为监测什么

S3/S4 共用 `tests/persistent_source_fixture.py` 的缓存结果：一次高层 TIR、一份准备好的 source、一次单次 Work、132 条轻量 CTA 统计，以及唯一选中 CTA 的同步/覆盖/data 证明。不为其它 CTA 建图，不绑定官方成本。旧 raw setup 仍保留，用于未迁出的 helper/owner 检查；persistent PrimFunc 复用共享 fixture，不重复调用 builder。

| 测试 | 新检查，及保留的独立依据 |
| --- | --- |
| 四个支持目标 Work 完整 | persistent 使用正式 source Work，操作完整、phase 集合/覆盖完整、data 完整；其余 GEMM/reduce/conv 原断言不变。 |
| TMA、矩阵乘、reduction 手算 | 单次 16384/32768 B、2097152 FLOPs、8128 combines；全域由源公式 4352 KV 轮次核对 17408 次矩阵乘及 Q/K/V 总搬运量。 |
| pointwise histogram | 保留 typed 四元组及 `FLOPs = histogram 合计 - assignment`，包括 SFU。 |
| pointwise 访问量 | 保留 access footprint 求和、读写量和 compute `bytes=0`；广播仍是每个逻辑点的请求，不把唯一地址量混入逻辑请求量。旧函数名暂保留，docstring 明确当前口径。 |
| 四个独立 pointwise 公式 | 按 first 分支、目标/输入 buffer 和源表达式定位，要求唯一，不锁 normalized operation 序号；保留 64/256/32768/128 FLOPs 与 512/768/98304/1024 B 的手算。 |
| multiplicity 边界 | 正式轴表每轴唯一 owner；所有时间轴外置、不再次进入单次 Work；operation→phase 不重复；选中 CTA 的真实 workload-owner 发生次数与它自己的 census 行一致。GEMM 32 轮及 mutation 检查不变。 |

移除的是旧 persistent class/固定 ordinal 表达要求，不是支持成功要求。不存在新增 skip/xfail，也没有减少其余 anchor 的检查。

## 3. 旧 helper：调用者和承诺分开看

用 `rg` 搜索 `src runtime tools experiments docs examples tests`，范围为本次工作树；不声称能发现仓库外调用者。

| 对象/范围 | 当前发现 | 本轮处置 |
| --- | --- | --- |
| `build_work_multiplicity` / `validate_work_multiplicity` 产品调用 | `src/runtime/tools` 中没有调用；定义在 `model/lowering/work.py`。正式 source 用 `build_source_multiplicity_ledger`，不是旧 operation-factor ledger。 | 不删除，不修改实现。 |
| helper 导出面 | builder 由 `model.lowering.__init__`、兼容 `lowering.__init__` 导出；builder 和 validator 在 `model.lowering.work.__all__`，`lowering/work.py` 为模块兼容别名。 | 有可访问的 API 表面，不能因内部无调用即认定无承诺。 |
| helper 测试调用 | S4 raw setup、真实 scalar identity fixture 和 GEMM mirror/domain/grid/owner mutations；当前仍执行。 | 保留。persistent raw 十项错误另案记录，不通过迁测声称已修复。 |
| helper 示例/reproducer | 当前 examples、tools、runtime、experiments 没有直接 builder/validator 调用。 | 无需迁移脚本，但不是删除授权。 |
| helper 文档 | 现有 anchor disposition、Stage C 方案、scalar identity 验证文档描述这些接口；历史 refactor patch 也保留相关代码文本。 | 区分历史说明与正式 source 路径。 |
| `SemanticStructuralDeriver.derive` | S3/S4、single-iteration carry 测试；`gate_dag_lowering_stage3_topology.py` 和 `inspect_generic_loop_projection.py` reproducer 仍调用。 | 不能随 helper 一并删除。 |
| `SemanticStructuralDeriver.prove_branches` | 正式 `model/backends/tilesight/native.py` 仍消费。 | 正式路径仍需维护。 |
| `TileLangSemanticInterpreter` | 正式 `model/work/source.py`、多项 atomic/shuffle/copy/Work/semantic-value 测试仍消费；另有包导出。 | 正式 Work 核心，绝不能视作旧代码整体退役。 |

## 4. 十项旧错误的具体边界

旧 builder 从 intrinsic domain 的 `axis_ids/shape` 构造 Work 因子；validator 同样只用这些因子的乘积，比较 pointwise logical elements 或 contraction FLOPs。

与此同时，`TileLangSemanticInterpreter._with_execution_count` 会把 domain 之外、未由 ownership 外置的祖先执行轴计入 Work，并记录 `tl.work.execution_factors` / `tl.work.execution_multiplier`。旧 raw topology 在该 persistent 写法上没有形成正式的上下文迭代归属，所以这部分执行量仍留在 Work。旧 ledger 与 validator 没有将这些 execution factors 纳入其闭合口径，导致上面的十项不一致。

这不应靠给 expected 乘 4 或过滤 validator 错误解决；也不能改变正式 interpreter 的执行次数逻辑，因为它还有真实消费者。正式 source 的策略是所有时间轴由轻量计数/选中 CTA 实例持有，单次 Work 不乘它们，这只是另一份明确合同，不自动修好旧 helper。

后续需要独立决定：修旧 helper 以完整表达其 execution factors，还是在核对外部 API 承诺后退出整条无正式消费者的 legacy ledger 流程。本轮未批准两者中的任何一个。十项旧错误作为 open question 保留；本轮定向测试迁移通过不等于该 helper 全面正确。

## 5. 本轮验证状态

本地无 TileLang：S4 9 passed、11 dependency skips、9 subtests passed，0.61 秒。完整依赖下的 S3/S4 共享运行及独立代码审阅由主 session 汇总；此版本文档不提前宣称远端迁移已通过。

独立审阅随后指出 S3 九项 mutation 不能只验证旧证据摘要失效。按主 session 分工，本文件作者新增 `tests/test_contextual_migration_mutations.py` 三个小样例：

- 修改真实循环 bound 2→3，重新展开得到工作坐标 `[0,1]`→`[0,1,2]` 和实际 visits 2→3。
- 修改真正包围 break 的条件阈值 2→3，重新展开得到工作次数 2→3、退出坐标 2→3、进入次数 3→4；退出那一轮不伪造工作，另一个 actor 仍执行。
- 先确认合法小树无结构错误，再损坏 parent-child 一致性，正式 `validate_no_topology_duplication` 返回具体 region 的 `VNEXT_REGION_PARENT_MISMATCH`。

三项加现有 contextual-loop/coverage 共 27 passed，4.11 秒；没有大图、成本绑定或产品修改。其它 mutation 的消费覆盖、slot/data 检查及完整职责表由主 session 汇总，不能把这三项说成九项已全部审阅通过。

后续 183 `contextual-c-consumers-02.xml` 已覆盖修正版 S4（含 raw-bits selector）及这三项新增测试，均通过、无依赖 skip。整批 81 passed、29 subtests passed、1 failed，86.58 秒；唯一失败为另一文件 S3 mutation 构造，之后单项修正复测通过。完整九类消费映射和独立 CODE REVIEW PASS 见 [Stage C 汇总](contextual-loop-stage-c-20260920-cn.md)。这里没有改变旧 helper 十项问题仍未关闭的结论。
