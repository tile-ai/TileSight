# 独立重构调研计划（待实施审批）

基线：`819369d898c8ea0786e608f249dca7aa8a32e3dd`。独立 clone：`tilesight-for-tilelang-refactor-study-20260910`；实验分支：`study/central-contracts-20260910`。不修改主工作目录，不拉取主线新提交，不 push。本文设计与原型不构成全面重构或 GitLab 发布。

## 调研阶段与停止条件

1. S1：盘点调用、事实所有权、重复及兼容路径；确定职责、契约与迁移次序。产物为本文及 mapping.md、contracts.md。完成后由独立 agent/session 审阅并处理阻断问题。
2. S2：在 `study/` 中建立独立安装的纯 Python 契约与 report 原型；注册行为与 schema 分离；用既有 source report fixture 验证数值、状态和原始 JSON 不改变，并让现有 HTML/CSV 用例通过。运行小范围 wheel 安装/无 GPU 依赖/旧输出检查。完成后另开独立 session 审阅并修正。
3. S3：整理证据、限制、GitLab 协作方式与实际迁移 MR 顺序；独立 session 最终检查交付。调研在上述交付完成即停止；不实施 GPU runtime、不迁移所有旧服务接口、不遍历全部历史测试。

## 目标职责和依赖

一个 GitLab monorepo、一个首期发布版本，按能力职责划分，禁止 kernel family 路由。

```text
tools / CLI ──> model ──> contracts
           ├─> runtime ─> contracts    （仅合同，未来实现）
           └─> report ──> contracts
model.backends.tilesight ──> 外部 TileSight
model.frontend.tilelang ──> 外部 TileLang/TVM
```

`model` 接受 Python factory/kernel 或 PrimFunc，经 TIR 规范化、语义提取、值绑定、phase/schedule、work/cost/input lowering 调用 TileSight，产出 ModelResult。它不负责 HTML、CUPTI 测量或扫描测试。Python factory 求值可能有上游副作用；source 建模本身不主动 CUDA 编译，不能把这一点误写为任意 factory 的无副作用保证。

`report` 接受版本化 ModelResult / RuntimeResult，通过统一 ReportDocument/Table 转成表单、CSV、HTML；转换不推测语义、不重新计算成本、不执行模型。比较模型与实测前核对 kernel/特化/输入证据/设备/计时范围，缺失或不匹配时保留各自值并标记不可比较，禁止填零。文件发布工具在 report.io 或底层通用 io，不依赖 CLI。

`runtime` 未来接受 RuntimeRequest，负责指定单 kernel 的构建/执行/计时、环境与 launch 身份、原始样本和结果状态，输出 RuntimeResult。当前只写合同；已有 CUPTI tools 属于实验采集设施，不因换目录就宣称生产 runtime 已完成。

`tools` 负责 TileOps inventory、测试拦截、case manifest、批量执行、采集调度、实验与比较；通过 model/runtime/report 的公开边界，不能被产品库反向 import。产品 `_tileops/entry_provider.py` 是 frontend 的入口适配器，不能整体丢进 tools。

`contracts` 是独立纯 Python 叶子包：所有跨模块事实/图/结果/报告 schema 只有一份类型与 codec；按语义域拆文件，注册执行、TIR 访问、调度算法和模型调用不放这里。语义 mapping 的权威注册数据属于 `model/semantics/catalog/`，其 schema 属于 contracts；二者一起版本化，以注册清单 digest 关联结果，绝不复制一份给 report/runtime。

## 真实现状与值得先拆的点

- `api.py` 同时导出 `source_profile` 与 `vnext_api`；`source_dag.build_source_dag` 仍调用 `vnext_api.analyze_semantic_primfunc_vnext`。先抽取语义公共函数，不能因 vnext 文件名把此依赖当废代码删除。
- 正式 source 路径复用 `AnalysisPlanBundle.semantic` / `resolved_schedule`。`SourceDAG` 是 assessment/view，不是第二份 fact owner；`SemanticValueIndex`、`PhaseFacts` 同样是只读索引。
- `vnext_schema.py` 超过 9 千行，包含 semantic、physical、schedule、bundle，以及大型跨引用验证；中心化已有基础，但文件粒度妨碍多人协作。拆分类型与 validation，保持原 ID、序列化字段与顺序含义。
- `semantic_callees.py` 已声明唯一 callee→effect 表；`semantic_handler_registry.py` 管实际 decoder handler；`call_semantics.py` 有 descriptor 和匹配规则；catalog/inventory 是能力与覆盖审计。四者并非完全重复，迁移必须保留权威层级，不能新建平行效果表。
- `source_profile.py` 的 payload/digest 与 orchestration 绑在一起，`source_report_view.py` 重复 schema 字符串并校验模型时间。应把 schema/codec/结果一致性规则集中，report 只投影字段。
- `report_view.py` 同时声明表格类型并依赖旧 AdapterProfileReport；`report_renderers.py` 反向导入 `cli_contracts.atomic_write_bytes/canonical_json`。这两点使独立 report 安装不干净。
- 当前 pyproject 一个 distribution，默认导出 API 会同时导入报告与模型模块；未声明 TileLang/TileSight 依赖，多数通过运行时加载。移动目录本身不能证明 report 无模型 import，必须用独立 wheel 安装验证。
- `vnext_schema` import `models.Diagnostic/FactSource/_FrozenJsonMap` 及 `semantic_order` 的三种纯 region 关系函数。这些基础结构和关系校验必须一并进入 contracts，不能把整个 semantic_order 搬 model 后留下 contracts→model 回边。
- 现有 `contracts.py` 与目标 `contracts/` 同名，M1 必须原子替换模块为包并通过包 `__init__` 临时重导出旧纯函数；`git_source_commit` 等环境探测搬 model/provenance，避免让纯数据叶子承担进程查询。
- `vnext_schema` 的函数内还调用实际 phase/region/actor/dependency/state/hint 等 projector；不能把 validators 整体搬进 contracts。纯类型/引用/单位/无环与结果内部一致性留 contracts；重跑推导算法的 conservation/completeness/canonical projection 后置条件归 model/validation；model 聚合调用两者。

## S2 原型方法与通过含义

生成器读取冻结 revision `819369d` 的源码，逐文件验证 canonical SHA-256（UTF-8、换行统一 LF）与 git blob 内容一致；每个提取定义记录 AST 名称、原 source span、源文件 hash、生成文件 hash 与机械 import 改写。生成清单纳入证据。生成源码、wheel、隔离环境和结果全部放 `study/`（构建目录 ignored），绝不被生产 src import；这些是一次性边界实验，不是第二套生产 schema。

从原定义机械提取 ReportTable/ViewModel、source schema/validator、source view/HTML/CSV，以及 SemanticHandlerRegistration。两个 wheel 分别为 study-contracts 和 study-report；registry 行为保留在独立 study model 模块。schema 内无注册行为。semantic catalog 权威收敛先按 contracts.md 的来源表冻结，S2 只作机械 split 与现有 surface→descriptor reconciliation 检查，不宣称已完成生产收敛。

隔离安装后 study report 禁止导入 TileLang、TVM、TileSight、原 tilesight_for_tilelang 包；contracts 进一步禁止 import model/report/runtime/tools（包含函数内 import）。用冻结完整、选择最坏场景、缺失/unsupported、failed payload，逐一比较 canonical JSON、完整 view、每个 CSV 字节、HTML 字节；覆盖代表性非法时间/冲突结果拒绝行为。既有 source rendering 测试保持通过。注册检查包含重复注册拒绝、snapshot与真实行为绑定、schema无handler副作用。

已知旧输出问题：source_report_view 的“默认采用最短周期”文字与 source_profile 的 maximum_workload_scenario 选择存在不一致。S2 原样保留并登记，不借搬迁改文字或数值。通过只说明独立打包/消费者边界可行，不代表正式类已迁移，不替代 M1 旧新 import 同一 class 对象与生产重放的验收。S2 不提供 runtime 执行器，不证明 GPU 模型精度。

## 包装方式决策

首期正式实施推荐继续单 distribution `tilesight-for-tilelang`，内部改为 `tilesight_for_tilelang/{contracts,model,report,runtime}`，只公开明确 facade，import 初始化保持惰性。contracts 和 report 必须可在无 TileLang/TVM/CUDA 的环境使用；模型外部依赖版本通过 constraints/已验证 revision 明示，不猜测未验证的 PyPI extra。

为什么首期不拆四个独立版本：当前事实/codec/消费者同仓紧密演化，一次 MR 可原子修改生产者和消费者，减少版本矩阵。若团队后来需要独立报告部署，可从这两个叶子目录拆成 `tilesight-contracts` / `tilesight-report` 独立 wheel；保持每个 import package 只有一个 distribution owner，不让不同 wheel 覆盖同名模块。S2 的两个 `tilesight-study-*` wheel 仅验证隔离能力，不是宣布生产包已拆分。

校准数据如仍有保留路径必须做 wheel 资源读验，优先 `importlib.resources` 与版本化数据包；旧 calibration-only backend 不因历史存在全部进入新 source facade。远程 TileSight/TileLang revision、Python 版本和配置进入结果 provenance。

## 实施阶段（尚未执行，需用户另批）

| MR | 改动与责任方 | 验收门槛与独立审阅 | 回退 |
|---|---|---|---|
| M0 | contracts owner + model/report owners 确认本文映射、保留入口白名单、冻结代表 fixture | source 完整/缺输入/不支持、有限与周期图、选择场景、报告 fixtures；独立 session 审批计划 | 只撤设计文档 |
| M1 | contracts owner 从现有定义搬 semantic/graph/results/report schema 与 codecs；保持同一 class 对象临时重导出 | payload/digest 不变，引用完整，旧新 import 身份相同；无模型外部 import；独立 review | revert 本 MR |
| M2 | model frontend/semantics owners 抽 `analyze_semantic_primfunc_vnext` 实质公共逻辑，搬映射数据/handler 注册 | 固定注册表 digest/冲突测试，旧 fixture 的事实 ID 与诊断不变；独立 review | facade 指回原实现 |
| M3 | model graph/backend owners 拆 source orchestration、值绑定、phase/pipeline、TileSight input/result 边界 | 同一捕获 bundle 重放输出一致；经审批环境再跑少量结构代表 GPU/TIR 验证；独立 review | 前一 model facade |
| M4 | report owner 接 ModelResult/RuntimeResult，移动共享表单/HTML/IO，tools owner 改公开调用 | 空值/失败/不可比较保留；现有 HTML/CSV 行为不变，纯 report wheel smoke；独立 review | 原 renderer facade |
| M5 | tools owner 整理扫描/实验入口；runtime owner 发布合同文档，无执行器 | 必须保留全仓扫描编排稳定入口、8K+清单约束、冻结扫描不hotfix、单 kernel case/PrimFunc/特化/输入与CUPTI launch身份、样本质量门槛、模型与实测差异统计；tools 无生产反向依赖；独立 review | 工具入口重导出 |
| M6 | maintainers 整理 README、安装说明、CODEOWNERS、GitLab CI 后做发布候选 | 对最终 MR 列表逐个独立 review 记录；已批准保留入口/轮子资源/结构 smoke 全过 | 不发布或回退候选 |

每个 MR 完成独立 session review 才进入下一 MR；阻断问题修完由原审阅者复核。无需迁移历史所有兼容服务 API：首先保留 source_file/source_primfunc、source JSON、tables/HTML 及所依赖的语义/图内部逻辑；旧 compiled/calibration/public v0.3 facade 默认冻结于旧发布，是否兼容只按 M0 白名单决定。不能在 S2 原型中私自删除任何生产代码。

GitLab 协作建议：contracts/model/report/runtime/tools 各设一名责任人与备份（由团队填写具体账号）；contracts MR 必须由至少一个生产者 owner 和一个消费者 owner 审阅；模型数值改动与纯搬迁分 MR；CODEOWNERS 指定目录和 cross-reference validators，MR 模板含 schema 版本影响、migration 示例、数值变化说明、验证和独立审阅记录。CPU CI 分 contract/registry、report、模型离线重放、wheel 四组；GPU job 手动/按需在已授权 runner 执行，不因文档自动启动。

主线 GQA 后续修改登记为迁移注意事项：同步/有限实例/周期覆盖与 native 模型修正可能影响 M3 fixture，真正开始迁移前在另一个迁移基线汇入并重新冻结；本调研始终保留 819369d，不拉取覆盖实验。

已收到的主线待同步事项：typed-copy FP32→FP16 转换 work 漏计，将补通用 copy semantic compute/access 分面；不改变 Phase schema、不引入 kernel 分类。它会影响 M2/M3 的 work 与结果 fixture，调研原型不包含该修复。

主线下一轮任务将于 GQA 修复后重扫全仓 kernel 并按 latency/CUPTI 差异系统分析问题。M5 必须保持这一能力，扫描期间的冻结版本与“不 hotfix”原则作为 manifest 合同。现有 `tools/tileops_cupti_validation.py` 的 trace canonical 样本、单 kernel/launch 相关性核验和 identity seal 是未来 RuntimeResult 的来源；当前工具能采集，不等于产品 runtime 已实现。
