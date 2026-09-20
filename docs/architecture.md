# 架构与工作流程

当前系统从 Python kernel 构造 TIR，提取语义事实、phase 与依赖，再将工作量和资源需求交给固定版本 TileSight 模型。模型推导与 GPU 实测是不同的数据来源，不能把模型结果当作已经测量的 latency。

本页维护实现目录与接口边界。完整技术路线、TileSight 流水和缓存接口说明在[公开文档仓库](https://github.com/superAngGao/tilelang4tilesight-doc)维护；本仓库不复制其正文。

## 目录与依赖

| 部分 | 职责与依赖 | 当前状态 |
|---|---|---|
| contracts | 类型、格式、摘要和纯结构校验；只依赖标准库和本层 | 数据按子域集中定义 |
| model | Python/TIR、语义、phase、Work、TileSight 调用与完整模型校验；消费 contracts | 现场对象和推导行为由model拥有 |
| report | 消费结果数据，生成统一视图、HTML 与 CSV | 可显示模型或runtime数据，不执行分析或采集 |
| 仓库顶层 runtime | 独立 NCU 采集、导入和报告；可选回灌后重跑模型 | observation v2；独立 wheel，根包不依赖它。旧根包内 CUPTI v1 仍为 not_run 占位 |
| tools | 固定 kernel 测例、扫描及实验编排；调用稳定入口 | 新测试使用 tileops_cases；cases/scan/capture/compare 保留旧批次入口，不随 wheel 安装 |

模型与共享报告发布为 `tilesight-for-tilelang`；仓库顶层 `runtime/` 单独发布为 `tilesight-tilelang-runtime`。其采集、导入与报告仅依赖标准库，源信息准备和联合分析才调用根包。其余目录表示代码职责，不是独立安装包。模块不按 kernel family 分类；同一种操作、依赖或资源规则应由同一通用实现处理。

数据流为：Python kernel → TIR → 语义事实与 phase 图 → 架构无关 Work → TileSight 输入与模型结果 → 报告视图/HTML/CSV。现有实验工具另行采集 CUPTI 等观测，必须保留 kernel 身份、输入与环境来源后才能与模型结果对比。

运行时路径由独立 `runtime/` 包执行采集或导入，生成 observation 和独立报告。联合分析先匹配源身份、执行条件及统计口径，再通过 `contracts/model_observation.py` 的输入采用容量或访存需求，重新调用同一模型路径。原模型、原观测、采用记录和联合结果分别保留；duration 不作为 Phase 成本。

## 当前可用入口

Python 顶层 API 和 `tilesight-tilelang-source` 命令保持原调用约定。顶层 API 采用惰性导入，单独读取 contracts 不会加载模型或 GPU 相关依赖。旧模块只是兼容引用，新的类型定义见[数据格式指南](data-contracts.md)。

模型前端的真实路径在 `model/frontend/`，语义生产与注册在 `model/semantics/`。callee映射数据、格式和注册执行的分工及扩展方式见[语义映射指南](semantic-mapping.md)。

模型编排入口是 `model/api.py`；`model/analysis.py`承载现场SourceDAG，`model/queries/`只从权威事实构建查询索引。`model/graph/`生成phase/依赖/有限或周期实例，`model/values/`绑定输入数量，`model/work/`组织source工作量。`model/lowering/`包含既有工作量解释与模型输入适配；`model/backends/tilesight/`调用固定版本官方能力和调度器。图、工作量和成本保持各自职责，不通过报告数据反推模型输入。

工作量次数的统一规则在 `model/work/accounting.py`：同一轴归属决策产生解释器 ownership 和报告 ledger；正式 Work 返回前对照源事实核验数量与 phase 归属。解释器的执行因子选择被对账共用，不另写循环求解器。旧 operation-domain multiplicity builder/validator 已退出，仍保留当前 Work 解释器。接口与边界见[数据格式](data-contracts.md#工作量次数与归属)。

semantic snapshot/census/extract 在 `model/frontend/semantic.py`；`model/bundle_api.py`只保留这一纯语义函数的兼容导入。旧编译和自测成本执行器已经删除。官方成本只在 `model/backends/tilesight/` 绑定：计算调用官方 Work 吞吐，访存调用官方 cache 与带宽，结果组装为 Timing 后交给官方 DAG/native 分析。`model/lowering/`保留当前 Work/cache 投影与报告解码所需纯数据合同，不再提供自测 oracle。

`model/validation/profile.py`仍支持已有报告的严格校验，读取旧报告的 calibration 字段不等于运行旧定标模型。原顶层与backend/lowering的存活模块保留共享引用，避免Python把一个子模块加载两次。删除对象、恢复提交与验证见[清理计划](design/history-cleanup-plan-20260914-cn.md)。

M0–M6结构迁移不修改模型数值、已有报告文案或历史错误行为。随后单独整合的功能改动见[实验功能整合记录](refactor-20260911/experimental-integration.md)，不可把两轮的数值基线混用。部分 kernel 可以形成完整语义图，但仍可能缺少数量、同步或成本模型所需证据，返回 partial/unsupported；扫描到 kernel 不能推导出它已经支持完整 latency。

当前正式source路径还包含三条通用规则：

- CTA驻留估计由线程、warp、shared memory与硬件容量统一计算，并交给TileSight的`resource_bound`组合。H200上有明确source WGMMA策略证据时，采用1 CTA/SM的简化假设；它不是硬件定律，也不是读取寄存器编译结果。
- 工作量统计在单个操作内部复用完全相同的纯表达式，保留原始语义出现位置；不跨操作消除访存，不做代数变换。
- 正式DAG访存成本调用TileSight缓存分析时使用`sample_budget=None`，遍历模型中的全部请求，避免抽样位置改变估计。缓存、成本与调度公式仍由TileSight提供；取消抽样不等于模拟真实硬件的每次访问。

Typed copy 的请求 tile 与有效 global 载荷分开处理：`model/work/valid_region.py` 使用同一个语义值求解器，将请求矩形与 buffer 范围相交；能够证明各次访问的有效大小相同时，Work 使用有效字节数，cache 和 streaming 共同消费这一结果。局部补零、fragment 大小和后续计算域不缩小。未能证明的尾块或符号地址保留请求量，并公开标为近似。零 global 载荷不会删除整条 copy 或 shared 服务。当前不估算编译后 spill。

显式异步流水保留源线程分区、有限本地标量前态、提交/完成端点及读取版本。源 `clear_accum` 等控制表达式按实例求值；WGMMA 有序累加访问由独立访问关系表达，并由最终 Tensor 资源顺序消费，不强行变成逐条等待。完整有限实例可以独立于周期折叠提交官方分析；没有周期证明时 II 为空，结果仅称有限源顺序候选。

当前同步解释还保留子集 `mbarrier_arrive` 的实际参与坐标和每个参与者的通知代次；`async_scope` 与操作的关联供候选完成、同步及覆盖检查共享。两者都属于源层结构规则，不按 kernel 类型分派。完整同步不代替访问范围与读版本证明，详见[最近验证](validation/source-dependency-control-closure-20260916-cn.md)。

不同 CTA 的源条件可形成执行分组，分组与 Work/cache 上下文复用分别证明。首版空间组合限定单 CTA/SM、单波、无 cluster 和跨 CTA 存储冲突；各组保留完整次数，共用官方名义 per-SM 成本，整体取各组完成时间的最大值，不按组成员数重新分配带宽。runtime 的有限访问次数来自真实 workload owner 实例；cache 报告展开因子不替代执行次数，单次 payload 必须与唯一 Source Work 对应。一般非均匀组的观测反馈仍未接通。设计、验证状态和接口见[有限流水方案](design/nonuniform-finite-pipeline-20260914-cn.md)。

## 文档边界

报告数据入口、兼容边界和文件输出方式见[报告指南](reporting.md)。新 `report` 包只消费数据并执行结构校验；旧顶层报告入口另外保留现场对象适配及完整模型校验，不能把两种入口的校验强度混为一谈。

扫描工具的真实目录、稳定命令和来源清单见[工具指南](tools.md)；NCU 采集和联合分析见[runtime 使用说明](../runtime/README.md)。旧 CUPTI 合同及未执行占位单列在[兼容说明](runtime.md)，不代表 NCU 执行器。已有批次采集脚本仍是实验工具。

本文件和[数据格式指南](data-contracts.md)描述当前代码。中文README、用户指南和[团队迁移指南](development.md)已重写；安装验收记录单独存放。执行证据在 `docs/refactor-20260911/`；已退役的初始原型从Git历史恢复，见[清理记录](internal/repository-cleanup-20260911-cn.md)。历史记录不能代替当前用户接口说明。
