# C 组依赖闭合实施摘要

状态：实现、101定向合同及[独立代码审阅](source-dependency-closure-code-review-20260914-cn.md)通过，公共四示例最终回归不变；TopK完整profile通过，BMM完整profile暴露独立异步投影缺口。本文不将依赖闭合等同全链路完成，不宣称4/4完整延迟。本组与 shuffle 修复一起独立发布，不包含 runtime 修改。

基线 `474b45b`，分支 `fix/source-shuffle-dependencies-20260914`。设计已由独立审阅者通过：`../design/source-dependency-closure-review-20260914-cn.md`。

## 实施内容

- `model/graph/access_relations.py`：统一直接 index/predicate load 的执行 owner，递归嵌套地址但不穿透 definition 引用；多个 role 按 owner ID 去重。关系查询统一消费私有分支与整数同余证明。
- `model/semantics/extract.py`：本组只修改 `_actions`，将唯一归属的地址 load 放入实际 operation action；不修改 SemanticOperationFact 的 tile src/dst 列表，不增加计算操作或访问事实。该文件另有 shuffle 组独立改动。
- `model/graph/dependency_proofs.py`：仅源事实的有界证明。local_allocation 且 scope=local 才允许不变条件相反两臂排除；fragment/shared/global/scalar_state 不借用此规则。单位循环还要求常量 minimum。整数余数限制在显式整数位宽的二次幂模数；不对齐 actor/迭代，仅证明不相交，不给 overwrite covers。精确 address.from_value 单子节点包装透明。
- local 标量地址只读取唯一支配 store 的表达式结构，要求同一 loop 上下文、精确常量元素、无条件/谓词歧义、无介入可能写、无存储别名或未知 effect；使用 load 本身的执行 owner，拒绝用用户所在位置回填旧 load；完全不调用 WorkloadValueResolver。exact memory_write/atomic 调用还须有唯一 operation owner 和进入 call 参数事实的 typed 写集合，不能仅凭 exact 名义视为透明；pure/control/sync 不全局禁用证明。
- `model/backends/tilesight/memory_costs.py`：附属访问继续独立投影一次，访存 service 与 disposition 共享 owner accounting。predicate_disabled 可继承，unused_local_work 要补证附属读取纯性，主 structural_zero 不消除实际地址 service。附属访问本身零 footprint 与 no-global-service 选择保持守恒。

没有修改 cost 表、dependency_projector 或 phase/validation 消费者，没有按 kernel 名字或冻结数量特判，没有寄存器细化。显式 typed dependency/carry 路径未改动。

## 本地验证

命令：`python -m pytest tests/test_source_dependency_closure.py tests/test_access_relations.py -q`

结果：41 passed，其中 C 新合同 30 项，既有关系合同 11 项。包含 action 无孤儿、地址/谓词多 role、嵌套地址、附属 service 及 disposition 同步、主零投影、local 与 fragment/shared/global 边界、单位 loop 起点反例、存储别名/条件 store、包装地址同余、回绕区间与禁止数值 resolver，以及没有写集合的 exact effect 调用反例。

额外运行 `tests/test_source_observable_work.py` 在当前本地环境需真实 TIR，因此跳过。旧 `tests/test_memory_analysis_contracts.py` 有 10 项在未改动的 CacheHierarchyReport fixture 构造阶段出现 evidence digest mismatch；2 项通过。没有将该既有 fixture 问题扩大为本轮修复范围，也没有将这次额外运行描述为全绿。

## 101 最终合同与真实输入

101 最终 C 合同 `tests/test_source_dependency_closure.py`：30/30 passed，无 skip。最终 JUnit：隔离目录下 `revision2/dependency-tests-final.xml`。另一次 `source-tests-r4` 的 21 项（当时旧 20 项 C 合同及 1 项修正后的 shuffle 负例）全部通过；这是独立的较早测试组，不与最终 30 项去重相加冒充新增覆盖。

最终真实 BMM source DAG 依赖 complete，79 phases / 63 dependencies / 8 carries / 5 pipeline buffers，原 64 条 unresolved hazard 归零。此前源事实证据位于外部冻结目录 `bmm-dependency-r2.json`，含完整 semantic/actions/uses；最终官方 profile、Work 和 compute 导出位于远程 `revision2/replay-bmm-final/`。

| 输入 | 最终完整 profile | 延迟（µs） | 边界 |
| --- | --- | --- | --- |
| BMM FP8 | `projection_unsupported` | `null` | DAG 依赖已闭合；异步周期投影未支持 |
| TopK | `complete` | 1.4309079365079361 | C 组完整延迟通过 |
| 两个 shuffle 输入 | 均 `complete` | 均 4902.381104761904 | 独立 shuffle 组结果，非 C 组规则 |

BMM reason 包含 `async_projection_pending`，具体阻断为 `nonuniform_cta_pipeline_branch:control:0002`。这是依赖顺序闭合后暴露的 async periodic projection 缺口，不是残留的 unresolved_dependency_order。本轮只记录原因与证据，不修改异步投影，不伪造 latency 或强制 complete。因此合并的四个真实输入只有三个具有完整延迟，不能写成 4/4 全链路完成。

101 隔离目录：`/home/ang.gao/codex_runs/tileops-full-101-20260911-Hk7Av5/shuffle-dependency-YwZuUucF`。上述 `revision2/` 路径均相对该目录。

## 集成验证与证据

冻结BMM输入：batch=8、M=N=K=8192、float8_e4m3fn输入/float16输出；tile=(128,256,128)、stages=3、threads=384、132个CTA；TIR SHA256 `7495bbfa8dd8688f13be1f6dc1999e2baeaa2332fd7e9ffe30de07be447d8699`。TopK输入：8192 tokens、8 experts、top_k=2、sigmoid、renormalize及correction bias均启用、16 tokens/block；SHA256 `727864d78e1c59c42e357f8851a4ffa4c596698c54332338617c6c6019d08ffd`。两个SHA均与原冻结输入相同。

原64+4条未定hazard逐项核对，而非只检查总数归零：BMM的51对由私有固定分支证明排除、12对恢复真实owner后存在依赖路径、1对由整数余数矩形不相交证明排除；TopK的4对均由私有固定分支排除。每项保留旧hazard、access IDs、新action IDs、关系原因及证据。BMM的12个孤立地址action合入实际操作，access身份集合完全不变，未把local地址读新增为DDR流量。

BMM全部49项operation的compute/access Work均complete；成本导出保留有计算工作的官方绑定和无计算工作的not_applicable，不将后者当缺失。完整时间仍被异步尾部投影条件拒绝。

101使用既有Python3.12/TileLang0.1.12，固定TileOps `7435f7411ec797075a9f08c3b6d08f41feb01071` 和官方TileSight `48e4158459bee5df830ae4ab7dda541edaa3dc4d`。`CUDA_VISIBLE_DEVICES=''`，只取高层TIR并进行模型分析，没有nvcc、GPU执行或CUPTI测量。

| 公开示例 | 最终预测µs | results / semantic_summary / execution_region_plan |
| --- | ---: | --- |
| GEMM | 2671.7558313185392 | 与冻结基线逐字段相等 |
| GQA | 502.6986365502127 | 与冻结基线逐字段相等 |
| Sum | 36.62140952380952 | 与冻结基线逐字段相等 |
| GELU | 71.23139047619047 | 与冻结基线逐字段相等 |

定向验证的JUnit `source-tests-r2.xml`、`source-tests-r3.xml`、`source-tests-r4.xml`、`dependency-tests-final.xml`按classname/name去重并取最后结果，共**162项通过，无最终失败或skip**；这不是单次全仓测试，也不把同一测试的重跑相加。首次同步不齐及shuffle负例夹具/断言错误的日志保留，修正与原因见shuffle验证记录。

额外核对旧`test_memory_analysis_contracts.py`：同一101环境中的基线代码和本轮代码均为10 failed/2 passed，完全相同的10项在fixture构造时出现`cache hierarchy evidence digest disagrees with its content`。这不是本轮引入的回归，仍需后续整理旧fixture；本轮没有重录它们，不能宣称全仓测试全绿。

远程最终证据为上述隔离目录的`replay-r1/`与`revision2/replay-bmm-final/`；后者包含最终BMM和四示例。分别保留input/config、TIR、profile、semantic/actions/graph、AccessUse/关系、Work、compute及shuffle逐路径断言。`replay-r1`中BMM使用地址wrapper修复前的代码，失败结果保留；以最终目录中的BMM为准。

本地副本位于仓库外`../tilesight-scan-101-20260911/incomplete-diagnosis/`：

- `shuffle-r1-evidence.tgz`，SHA256 `63e5362c657284a4ce44f6abeea963088ac82fdb830b7e95bd3c4715c22faf9d`；
- `dependency-final-evidence.tgz`，SHA256 `05a66c5c35f4a6d7c579982aaeb75fd9910dbd4aa342e556a94496d84e881977`；
- `0da827b99fd6fcc9.hazard-ledger.json`、`161b04a0e2630a1c.hazard-ledger.json`及生成脚本`audit_dependency_hazards.py`；原基线actions另存，没有覆盖原始全仓结果。

最后只格式化四个新Python文件，不改语义。后续BMM异步尾部的设计/审阅应独立推进，本轮不增加kernel特例或绕过投影拒绝。

## 与已发布报告功能的集成复核

发布前将本组提交接到 `5a8e2c3`（Perfetto 及 README）之后，无冲突。
在该组合代码上运行 shuffle、数学调用、表达式图、依赖闭合、访问关系及 Perfetto/
source 报告测试，共 **110 passed、20 skipped**；跳过项需要本地未安装的 TileLang
或官方 TileSight，沿用上文 101 证据，不计作本次通过。Perfetto 官方导入测试实际运行，
没有跳过。未重新采集 GPU/CUPTI，也未包含独立 runtime 分支。
