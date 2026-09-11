# 架构与工作流程

当前系统从 Python kernel 构造 TIR，提取语义事实、phase 与依赖，再将工作量和资源需求交给固定版本 TileSight 模型。模型推导与 GPU 实测是不同的数据来源，不能把模型结果当作已经测量的 latency。

## 正式迁移中的职责

| 部分 | 职责与依赖 | 当前状态 |
|---|---|---|
| contracts | 类型、格式、摘要和纯结构校验；只依赖标准库和本层 | M1 已落地，独立审阅通过 |
| model | Python/TIR、语义、phase、Work、TileSight 调用与完整模型校验；消费 contracts | 已迁入model各子域，M3独立通过 |
| report | 消费结果数据，生成统一视图、HTML 与 CSV | M4 独立通过；M5新增runtime数据分派，原模型输出不变 |
| runtime | 接收执行请求并返回实测结果 | M5合同、Protocol与not_run占位独立通过；不实现执行器 |
| tools | kernel 枚举、扫描、测例与实验编排；调用稳定入口 | M5按cases/scan/capture/compare迁移并独立通过，固定实验路径保留 |

包仍只有一个 distribution：`tilesight-for-tilelang`。上述名称表示代码职责，不表示需要分别发布多个 Python 包。模块不按 kernel family 分类；同一种操作、依赖或资源规则应由同一通用实现处理。

数据流为：Python kernel → TIR → 语义事实与 phase 图 → 架构无关 Work → TileSight 输入与模型结果 → 报告视图/HTML/CSV。现有实验工具另行采集 CUPTI 等观测，必须保留 kernel 身份、输入与环境来源后才能与模型结果对比。

## 当前可用入口

Python 顶层 API 和 `tilesight-tilelang-source` 命令保持原调用约定。顶层 API 采用惰性导入，单独读取 contracts 不会加载模型或 GPU 相关依赖。旧模块只是兼容引用，新的类型定义见[数据格式指南](data-contracts.md)。

模型前端的真实路径在 `model/frontend/`，语义生产与注册在 `model/semantics/`。callee映射数据、格式和注册执行的分工及扩展方式见[语义映射指南](semantic-mapping.md)。

模型编排入口是 `model/api.py`；`model/analysis.py`承载现场SourceDAG，`model/queries/`只从权威事实构建查询索引。`model/graph/`生成phase/依赖/有限或周期实例，`model/values/`绑定输入数量，`model/work/`组织source工作量。`model/lowering/`包含既有工作量解释与模型输入适配；`model/backends/tilesight/`调用固定版本官方能力和调度器。图、工作量和成本保持各自职责，不通过报告数据反推模型输入。

旧编译入口仍由 `model/bundle_api.py`兼容；其模型输出组装和完整artifact校验在 `model/result_adapter.py`、`model/validation/profile.py`，不是HTML渲染。未进入当前source路径的历史服务不扩充功能。原顶层与backend/lowering模块保留兼容引用，旧package目录不直接替换为新package别名，以免Python把一个子模块加载两次。

这一轮结构迁移不修改模型数值、已有报告文案或历史错误行为。部分 kernel 可以形成完整语义图，但仍可能缺少数量、同步或成本模型所需证据，返回 partial/unsupported；扫描到 kernel 不能推导出它已经支持完整 latency。

## 文档边界

报告数据入口、兼容边界和文件输出方式见[报告指南](reporting.md)。新 `report` 包只消费数据并执行结构校验；旧顶层报告入口另外保留现场对象适配及完整模型校验，不能把两种入口的校验强度混为一谈。

扫描工具的真实目录、稳定命令和来源清单见[工具指南](tools.md)；runtime合同及未执行占位见[runtime指南](runtime.md)。已有采集脚本仍是实验工具，不能通过调用占位runtime来执行它们。

本文件和[数据格式指南](data-contracts.md)描述当前代码，随阶段更新。执行证据单独放在 `docs/refactor-20260911/`，旧设计研究在 `docs/archive/refactor-study-20260910/`；这些历史记录不能代替当前用户接口说明。README 的完整中文重写和安装命令验收将在后续正式阶段完成。
