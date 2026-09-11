# M4 独立审阅：PASS

审阅日期：2026-09-11。独立审阅 session 在工作副本
`tilesight-for-tilelang-refactor-20260911`、分支
`refactor/central-contracts-20260911` 上完成；对照 HEAD `7df87e51`
审阅 M4 未提交实现、新文件及中文用户文档。审阅期间父任务只暂存了这些文件，
未改变被审生产内容；本审阅不创建提交。

结论：**PASS，无阻断修改项**。允许交付的是报告目录迁移、结果数据边界与兼容入口，
不代表整个重构完成。runtime 实测结果接入尚未实现，其接口与 M5 合同一起验收；
当前用户文档已明确这一范围，没有把已有 CUPTI/NCU 工具宣称为 runtime 产品。

## 审阅范围与发现

- 新 `report` 包消费中心合同与标准库。静态导入检查、冷进程实际渲染均通过；
  没有引入模型计算、CLI 控制、TileLang/TVM/TileSight/Torch 依赖。
- 原 HTML、CSV、终端及共享视图实现迁入唯一位置。旧 `report_view` 和
  `report_renderers` 先执行兼容输入校验，再委托共享实现；旧顶层 API 仍指向这些入口。
  现场 `SourceTileSightProfile.payload()` 适配及编译结果严格验证保留。
- `contracts.results.validation` 持有纯字段、容器、数值与交叉引用规则；
  `model.validation.profile` 只组织共享规则及原模型解码。
  严格顺序仍为 envelope → semantic shape/decode → readiness shape/decode → numeric tail。
  结构入口跳过两处模型解码，且没有 contracts 回调 model 或重复定义字段规则。
- `public_contracts` 与 `contracts.results.legacy` 是同一个模块对象。
  对 Git 中旧 facade 的内存执行结果核对：67 个非双下划线名称对象身份保留，
  40 项 `__all__` 顺序不变，完整反射 namespace 可用。
- `SourceProfilePayload` 根字段与实际 `SourceTileSightProfile.payload()` 逐项匹配；
  同时阅读了 semantic summary、results、可空证据与 CLI digest 扩展。
  类型说明没有收紧原 source payload 读取条件。
- `cli_contracts` 的原子写入转发至 `report.io`；文档 JSON 归入
  `contracts.codec.documents`，缩进、Unicode、排序、非有限数拒绝及末尾换行不变。
  紧凑身份摘要 JSON 没有被替换。
- 核对了 `reporting.md`、`architecture.md`、`data-contracts.md` 与阶段证据。
  新报告入口接受结果数据并只做结构/展示数值校验，旧入口保留严格语义验证，
  两者的差异、输出 Path、overwrite 默认值、离线 HTML 与 CSV 目录内容均与实现一致。

## 独立验证

在 `PYTHONPATH=src`、`TILESIGHT_SOURCE_ROOT=../TileSight_author` 下重新执行：

```text
python -X utf8 -m pytest -q tests/test_refactor_report_boundaries.py tests/test_refactor_report_validation.py tests/test_source_report_rendering.py tests/test_report_renderers.py tests/test_cli_contracts.py tests/test_model_performance_report_contracts.py tests/test_refactor_contract_boundaries.py tests/test_error_contracts.py --tb=short
90 passed, 20 subtests passed in 6.14s

python -X utf8 tools/refactor/check_baseline.py
PASS：8 组冻结 oracle；gqa_roundtrip=false
```

以上测试包含冷进程实际生成 5 份冻结 source 结果的 HTML 与 CSV 集合，
对比 M0 的完整视图、HTML 和全部 CSV 文件摘要，同时核对原始 report JSON；
该进程中没有加载 model、CLI 或外部模型框架。结构/严格校验测试覆盖
语义解码先于 readiness shape、readiness 解码先于 numeric tail，以及 envelope 优先拒绝。

另外直接从 `git show 7df87e51` 读取旧源码，在内存中做 AST 对比：

- 排除迁移所需 import 路径变化后，HTML 的 27 个函数/类、renderers 的 8 个、
  terminal 的 8 个、source adapter 的 1 个和 view 的 4 个定义体一致。
- 24 个纯校验 helper/独立入口 AST 完全一致；提取的 envelope、两处 shape、
  numeric tail 与原语句片段一致，两处严格 decoder try/except 也完全一致。
- 旧 `_validated_payload` 现场对象/严格输入适配 AST 完全一致。
- 两个原子写入函数及文档 JSON 函数（仅统一函数名）AST 完全一致。

本审阅没有重跑大型 GQA/cache 或全仓扫描，没有运行 GPU 或访问网络；
没有修改实现、fixture、固定 NCU 工具、主工作树或共享 CTA 实验分支。
唯一写入文件是本审阅记录。实现者额外报告的 11 组旧新错误实证未在本 session
重复执行，因此不将其计入以上独立重跑证据。
