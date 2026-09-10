# 第 4 步官方成本与正式入口：独立代码审阅

日期：2026-09-10。独立 session：`review_gqa_stage4_code`。

最终结论：**CODE PASS（第 4 步官方成本与正式入口）。** 两项初审阻断已经修复，更新后的正式矩阵、成本身份与五例回归已独立复核。

本结论允许进入全目标最终审计；不声称已证明逐轮缓存命中、跨 CTA 精确排程、全局最优或真实硬件可达时间。

## 范围与已经独立验证的部分

完整阅读第 4 步设计及设计审阅（含第 7/8 节公开入口补充）。以
`artifacts/gqa-dense-ws-20260910/stage3-src-final.tar.gz` 为源码基线，核对新增成本/grid 模块、
periodic/native/source_profile 路由和 workload_values 输入补充；未把工作区旧改动归入本阶段。
成本使用固定官方 TileSight `48e4158459bee5df830ae4ab7dda541edaa3dc4d`。

独立 Python 3.14 进程运行 `test_source_pipeline_cost_entry.py` 与 `test_workload_values.py`：
初审版本 **25 passed、3 skipped**。skip 为本机无 TileLang 的真实 TIR 测试，不是官方后端接口测试。

代码确认同一 SourceWork 传给现有 op/memory binder；合并沿用官方 OpGroup，保留资源 owner 检查。
source-topological ordering 通过官方 extra_orderings 提交，未变为固定依赖；完整 finite 使用官方 helper。
grid 摘要显式采用 native wave、phase_timing、resource_bound、零 launch/host；没有复制 grid 数值算法。
Stage 3 基线比较确认旧 periodic/native 数值公式未改。

独立复算 `stage4-official-schedule/{costs,schedule}.json`：

- 16 个 metadata phase 无 SourceWork operations，两个 binder complete/not_applicable，合并 Timing 严格零。
- 4,255 个实例中 1,812 个工作实例各有唯一 Timing；72 个静态 phase 的出现次数为 44×1、4×64、24×63。
- 每个 finite 资源顺序与实际 Timing 资源用户集合相等且无重复；服务总量均不超过 makespan。
- 两个已找到的 witness 均为组合周期 II 1.8811257964115952 µs、finite CTA 61.22050233196445 µs。
  `all_work_complete` 等于 makespan，首个完整重复窗口为 6.028851856002474 µs。
- `search_complete=False`，不能据 best=worst 声称全局最优或所有合法排程相同。

另从初版 `stage4-formal-16384/profile.json` 读取 CTA 摘要，用独立进程直接调用官方 model_native，
两候选均复现 0.001357964582737815 s。grid=2048、residency=2、7 个完整 wave 加 200 CTA tail，
源 shared 声明和为 98,376 bytes。该证据验证 grid 接口，修复后的正式 gate 仍需更新。

## 初审阻断 1：静态成本身份不能冒充逐轮缓存不变证明

初版 `bind_official_pipeline_costs` 对周期节点对应的静态 SourceWorkPhase 做 digest。
同一 source phase 的实例天然取得同一对象；这只能检查复用身份，不能证明每轮实际 cache/service 上下文相同。
真实 cache 输出为 approximate，但输出假设尚未说明首/中/尾复用静态 phase 平均服务。

独立审阅同意以下设计澄清（**DESIGN PASS**）：固定 tile/domain 工作量必须有确切证据，
每个周期节点保存 Work、quantity ownership、op/memory evidence、官方 Timing 身份及代表/全部实例。
现有官方静态 nominal/approximate cache Timing 在首/中/尾复用是显式建模假设；未证明逐轮真实缓存命中不变。
该假设须与数值同处的 scope/assumptions 一起输出，并同步修正设计第 3 节过强的缓存不变表述。
不要求新增动态 cache 模型，不允许把数量非均匀降格为假设。

修复复核：新 static_cost_contexts 保存 Work/domain/op/memory/Timing/cache 身份和完整实例集合，
代表实例可从同一 periodic nodes 关联；cost payload 与 native assumptions 都明确静态成本复用边界。
设计文档也同步澄清。本项已关闭，不把 context hash 当作动态缓存轨迹证明。

## 初审阻断 2：正式入口的数量绑定使非均匀 CTA 检查失效

`prepare_source_values` 会将 loop.trip_count_expr_id 清为 None，同时把 range 的最大工作量写入 trip_count。
初版 `_require_uniform_time_counts` 只检查仍存在的 trip_count_expr_id，因此在正式入口之后可能完全失效。

独立最小复现：两个 CTA，serial 次数为 blockIdx.x+1。raw guard 正确报
`nonuniform_cta_pipeline:L`；运行真实 quantity 绑定逻辑后，resolution 为
`maximum_workload`、范围 [1,2]，loop 变成 trip_count=2/trip_count_expr_id=None；同一 guard 接受。
该复现仅 mock 下游 schedule/assessment 以隔离 fixture，未替代数量解析或 guard。
同样需要处理 Parallel/access 工作量上界和 block 相关分支，不能只检查时间循环。

独立同意修复设计（**DESIGN PASS**）：在 SourceDAG 上增加可选运行时 quantity_context，
保留原/model semantic digest 与完整 QuantityResolution。新流水核验 model digest 并拒绝参与数量的
maximum_workload；已有 workload_value_schema 但缺此上下文时明确拒绝。旧简单路径不消费该字段，
不改旧 bundle 根和旧公式。raw 路径仍需核验原始数量表达式。block 相关条件必须证明跨 CTA 不变，
线程分区谓词继续由既有 actor 证明处理。新流水输出完整上下文，重放由原 bundle 与 prepare_source_values 重建。

修复复核：实现复用 WorkloadValueAnalysis 作为运行时 quantity_context，model_digest 实际绑定完整编码 bundle，
精度比只绑定 semantic digest 更严格；旧 JSON 没有新增运行时字段。新 guard 拒绝 maximum_workload、
缺失/过期 context、raw 非确切时间/空间/访问数量以及跨 CTA 变化分支。
独立新增 `tests/test_source_pipeline_quantity_context.py`，**6 passed**，覆盖 serial/Parallel 数量上界、
访问范围上界、exact/missing/stale context、CTA 变化/恒定分支。测试执行真实 parser/resolver/quantity normalization
和编码/hash；仅隔离 quantity-only fixture 的下游图重建/assessment 及完整 bundle validation，
不冒充正式 Python/TIR 入口验收。本项实现缺陷已关闭，真实 causal gate 仍需确认拒绝理由。

## 最终矩阵与独立复算

正式矩阵位于 `artifacts/gqa-dense-ws-20260910/stage4-reviewed-final/`。独立比较确认当前全部
`src/**/*.py` 与执行远端 gate 的 `stage4-src-reviewed-working.tar.gz` 逐字节一致。
gate 调用原始 Python 文件的公开 `profile_source_file` 与 get_tir，显式传入 kernel source_root
和固定官方 backend root；driver 禁止 tilelang.compile/lower。8192/16384 的未绑定 TIR 相同是预期行为，
两个长度通过已注册 shape 身份单独绑定，而非修改 kernel 源码。

| 正式场景 | 工作 Timing owner 数 | 静态周期成本上下文数 | 两逻辑轮 II（µs） | 有限 CTA（µs） | kernel body（µs） |
|---|---:|---:|---:|---:|---:|
| 8192，softcap=0，非 causal | 1812 | 56 | 1.8811257964115952 | 61.22050233196445 | 339.4911456844518 |
| 16384，softcap=0，非 causal | 3604 | 56 | 1.8811257964115952 | 121.3188093371039 | 1357.964582737815 |
| 8192，softcap=50，非 causal | 2068 | 64 | 3.1984732415860573 | 103.53929565041098 | 603.4485546440474 |

上述各场景只有已找到候选的相同 best/worst 端点，均 `search_complete=False`。表中 II 是两轮组合周期，
公开结果中的每逻辑轮 II 为其一半。finite 数值来自完整有限 DAG，不是 II 乘次数。

独立重新计算并断言：

- 保存 TIR 的 SHA256 与 gate 一致；gate results 与完整 profile results 相同。
- quantity_context 的 original/model digest 分别等于保存的 original-bundle/bundle，且与公开 value_analysis 相同；
  数量选择全部为 exact/inactive_region。
- 所有 static_cost_contexts 的 Work/domain/op/memory/Timing digest 可从公开 JSON 原记录复算，
  实例集合精确等于对应周期节点的工作实例，cache 状态与问题 digest 一致。
- 三例各 16 项 metadata 均无 Work 且严格零 Timing；每个工作实例恰好一个 Timing，phase 资源 owner 无重复。
- 每个 finite 资源顺序覆盖全部实际用户且无重复；服务合计不超过 makespan，all_work_complete 等于 makespan。
- grid 摘要的 finite-result、实例 Timing 和 periodic-schedule digest 一致；摘要 latency 等于 finite makespan，
  各资源服务等于所有实例合计。独立进程直接调用固定官方 model_native，三例两候选均复现表中 kernel body。
- native assumptions 明确首/中/尾复用静态成本、动态 cache 未证明、寄存器未知、尾波未重新绑定带宽，
  resource_bound 不等于已构造跨 CTA 精确排程。

causal=true、8192 的正式入口保留 `SOURCE_VALUE_UNSUPPORTED`：`loop origin must be exact`，
具体为 `axis:0058` / `expr:0377`。它在原数量解析阶段明确失败，没有返回延迟，也没有转 serial/FA3。
这是本版本的支持边界；不能写成 causal 已完成分析。

最终独立执行入口与数量上下文两个测试文件：**17 passed**。包含成本缺失、metadata 工作/服务非零、
重复资源 owner、无可行官方候选失败保真，以及前述数量反例。
另逐个解码比较 `stage4-regression-final` 与 Stage 2 冻结结果：五例的完整 periodic/native 对象全部一致，
不只是延迟字段或 manifest 声称一致。

为避免重复 gate，最终审阅未重跑完整大图搜索；独立复算使用保存的全部 JSON，并实际重跑官方轻量 grid 组合。
本审阅未运行 kernel、编译器、CUPTI 或定标，未读取 kernel CUDA/PTX/SASS/二进制。没有遗留 Stage 4 阻断项。
