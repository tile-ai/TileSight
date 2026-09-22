# 中间 IR 主路径与高级 IR 回退：入口、联合分析及报告

日期：2026-09-22。状态：设计草案，待独立审阅；没有修改实现。
基线：bd19a9e。用户确认增加高级IR回退，并要求一并设计报告、联合路径、入口及目录结构。
本方案不替代54项中间IR修复；主路径能力和回退能力分别验收。

## 1. 两个独立选择

分析模式是 model / runtime / joint；IR路径是 auto / middle-ir / high-ir。两者不能混成六套工具。

| IR路径 | 行为 |
|---|---|
| middle-ir | 当前正式路径：编译流水处理后的中间IR负责语义，device证据可选增强；不回退。 |
| high-ir | 直接以get_tir得到的高级IR构图，不要求先成功完成lowering；仍使用现有TileSight成本和DAG/native接口。 |
| auto | 先完整尝试middle-ir；遇到允许回退的能力缺口或分析超时，再完整尝试high-ir。 |

API增加统一 `analysis_path` 参数，CLI/四examples/扫描工具统一 `--analysis-path`。
新入口在全部验收后默认auto；实施期间保持现有默认middle-ir。旧v1请求/旧报告缺少字段，
明确解释为原middle-ir，不因升级悄悄改变行为。显式middle-ir可复现当前验证。
runtime独立报告不需要IR路径；仅其附带模型manifest或joint入口消费此选择，不能让NCU采集器自己挑IR。

成功条件沿用正式native结果：完整工作量与执行结构、有限正kernel-body latency；
有限非周期kernel不要求有II。不能以只建树或periodic成功冒充完整latency。

## 2. 路由与失败边界

```text
同一kernel + specialization + 输入 + 目标平台
  → 原始高级IR事实（先保留，不受后续编译器原地修改影响）
  → middle-ir prepare + profile
      → 完整成功：选中middle-ir
      → 已分类的能力缺口/超时：high-ir prepare + profile
      → 非法输入、明确容量超限、内部错误：保留失败，不自动换路径做成成功
  → 选中路径及全部尝试记录
  → model报告；或在同一选中路径上做runtime回灌并生成joint报告
```

回退是整条语义/工作量/依赖/缓存/Timing的重建，不混合两层phase ID或拼接不同路径的图。
共享底层能力库，不恢复旧成本provider，不复制历史整套pipeline。
可关联到同一kernel的device线程/shared等事实可以保留；需要为选中的高级IR重新建立kernel级身份关系，
不能直接将middle bundle的selection记录挂到high bundle。确认的容量错误和执行矛盾不能因换层消失。
不可证明关联的device事实标为未采用；高级路径按源码意图估计，不能宣称代表已确认的编译执行。

用结构化错误类型/原因码分类，不解析错误文本。未知异常记录为内部错误，不捕获所有Exception后吞掉。
超时依赖有边界的可终止工作进程；复用现有扫描进程机制，但正式API同样需要明确的预算/终止行为，
不能启动不可终止线程并在后台继续lowering。首次实施若未完成正式API超时机制，只对已返回的能力失败回退，
报告清楚这一边界，不声称扫描工具的超时已经覆盖所有入口。

高级IR应在lowering之前留存。当前capture已证明JSON快照适合作证据，不适合作编译输入；
高级路径可从未经lowering的原对象或经验证可供语义遍历的快照构图，不将JSON复制品再交编译器。
两次尝试使用相同显式输入，不能为了回退重跑一个可能有状态/随机性的builder得到另一份kernel。

## 3. 中央合同与已有接线缺口

实际检查到：`model/api.py::prepare_source_primfunc` 当前固定capture.middle_prim_func；
`model/preparation.py` 当前验证prepared与capture/device selection一致；runtime joint通过同一正式入口重建，
`prepared_manifest_snapshot`要求v4编译身份；`report/joint.py`从baseline复制事实并替换全部timing。
因此不能只给profile外层加try/except，高级路径的prepare合同、manifest和报告也必须接通。

在contracts中唯一维护以下拟议记录，名称待审阅确认，报告层不再自行发明字段：

```text
AnalysisPathPolicy: auto | middle-ir | high-ir
AnalysisPathSelection:
  requested_path, selected_path, policy_version
  attempts: path, status, stage, reason_code, reason, wall_seconds, artifact_digest
  selected_semantic_digest, selected_analysis_digest
  evidence_sources, assumptions, runtime_eligibility
```

请求选择字段在`contracts/analysis.py`版本化；路径枚举与selection的唯一格式放
`contracts/analysis_path.py`。PreparedAnalysis、模型结果、manifest、联合结果和报告均引用同一格式。
请求摘要包括用户路径策略；结果摘要另外包括实际选择、分析事实及尝试记录。二者不能混为一份摘要。
只含耗时等审计字段的变动不能改变kernel/config身份或影响模型结果缓存；身份投影明确排除这些字段。

模型及联合的缓存键包含IR层级、选中事实摘要、目标/输入及有关编译/分析版本，禁止两层同名kernel互撞。
现有v4记录按旧规则只用于原路径；新manifest应显式版本化，不把旧middle分析摘要改写成high摘要。
旧原始观测不删除，也不凭kernel名字自动转成新联合输入。

## 4. 联合分析：先选路径，再回灌

纯模型结果确定所选prepared/graph后，joint在这份相同事实及工作量上应用观测，再调用TileSight。
不能baseline用middle、joint偷偷用high，然后把差异解释成runtime修正的效果。
joint重算失败时保留baseline、原始观测和失败原因；不再暗中切路径。显式更换路径时重新生成对应baseline。

必须区分两个身份：实际采集的是哪个编译kernel/config；所分析的是哪层IR/哪份图。
两者都匹配才能回灌。首版保留现有可靠的编译关联要求；只有高级IR成功而缺少可靠runtime归属时，
模型报告可交付、runtime独立报告可交付，joint明确not_eligible，不假装完整联合成功。

kernel级观测按现有同口径需求比例分配到选中路径的phase，重新生成对应权重和来源记录；
不能沿用另一层的phase/operation ID或比例。无法归因、spill或口径不匹配仍只进报告。
输入缺失的观测不填0；每项标明applied / report_only / rejected及原因，保持资源cost不重复归属。
NCU kernel duration仍是比较基准，不作为phase cost倒推系数，也不变成“实测phase流水”。

## 5. 报告与输出目录

HTML摘要、Perfetto元信息/诊断轨、JSON、CSV均读同一selection，不各做一次路由。
首页清楚显示“中间IR分析”或“高级IR回退估计”，以及joint采用的是哪条baseline；回退原因可点击展开。
fallback本身不是性能问题，不把六类诊断全标红或全标证据不足；逐指标按实际来源及适用范围判断。
高级IR报告的操作归因只追溯到实际取证层，不伪装成device验证。确切device矛盾单独保留。
Perfetto只展示选中路径的模型调度；失败尝试保留诊断，不画成另一段kernel执行时间。
无可分析循环时沿用现有明确说明，不为了报告完整捏造流水。

尽量保持现有文件名/链接，只按模式组织：

```text
<output>/
  model/      # 所选模型结果、HTML、Perfetto、tables
  runtime/    # 原始观测与独立诊断
  joint/      # 选中baseline + 观测回灌后的结果与报告
```

同一模式默认只发布所选结果；另存失败尝试的结构化原因及证据引用，不把完整大文件重复复制三份。
覆盖台账分别统计主路径成功、回退成功、两者失败；执行失败/内部错误仍单列。原54项主路径账本不被覆盖。

## 6. 源码目录：按职责分层，不复制两套系统

拟议增量布局（不是立即大规模移动现有文件）：

```text
src/tilesight_for_tilelang/
  contracts/
    analysis.py           # 唯一用户请求
    analysis_path.py      # 路径策略、选择和尝试记录
    runtime/              # 原始观测、manifest及反馈合同
    results/              # 模型/报告结果合同
  model/
    api.py                # 统一公开入口
    routing.py            # 选择、失败分类、回退；不实现建图
    preparation.py        # 选中分析的prepared及身份验证
    frontend/
      high_ir.py          # 高级IR入口
      middle_ir.py        # 中间IR入口
      capture.py          # 既有官方lowering取证
      device_execution.py # 既有可选device事实
    semantics/ values/ graph/ work/ backends/  # 两路径共用
  report/                 # 共用HTML/Perfetto/表单，不按IR层复制
runtime/src/tilesight_tilelang_runtime/
  joint.py                # 在选中模型事实之上回灌，不能重新挑IR
  associate.py            # 观测归属及应用资格
examples/                 # 原四代表例，统一参数入口
tools/                    # 扫描与中央测例表，不拥有另一套路由
tests/analysis_paths/     # 新增路径选择、联合绑定及报告集成测试
```

不新增legacy/high_model/middle_model两棵完整代码树，不为美观搬迁所有现有测试。
接口与格式进contracts，执行逻辑进model/runtime，展示进report；目录不能通过循环import打破这些边界。
正式说明进现有docs技术文档，设计与审阅仍放docs/plans、docs/validation。

## 7. 实施与验收顺序

1. 确认高级IR复用现有semantic/work/native可行，统一输入快照及路径合同；不改默认行为。
2. 接通high-ir显式入口，再接auto选择，typed失败分类；主路径成功值不回退。
3. 接通prepared/manifest及joint：同路径baseline、身份匹配、跨层观测不能误用、未采纳观测公开。
4. 接通四examples、CLI/扫描参数以及HTML/Perfetto/JSON/CSV；同一selection贯穿所有输出。
5. 独立代码审阅、最终验证后才将新入口默认改auto，并更新使用文档。

验证只测这些改动真正影响的合同，不重复搭建全部历史gate：

- 路由矩阵：主路径成功不执行备用；能力失败可退；两边失败保留双原因；非法输入/容量/内部错误不静默回退。
- 两层源对象隔离、输入相同、路径/结果摘要往返、缓存不串；旧请求仍按原middle行为。
- joint的同baseline重算、不同配置/phase身份拒绝、无runtime关联时not_eligible，独立runtime不受影响。
- 四公开examples现有配置主路径回归；选择真实主路径失败但高级IR可完成的case验证auto，不人为制造成功。
- 原54项一次双路径对照：两条路径各自结果与最终选择分别记录，不用fallback数字宣称主路径缺口修好了。
- HTML与Perfetto使用同一latency、来源、模式、失败原因；无循环提示保持；复用合格的已有观测，不默认重采NCU。

未审阅通过前不实施此方案，不与独立GEMM周期归组修改混成一次提交。
