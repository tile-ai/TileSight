# M6 最终独立审阅：PASS

日期：2026-09-11。独立会话：`/root/review_refactor_m6_final`。审阅对象为独立副本 `tilesight-for-tilelang-refactor-20260911`、分支 `refactor/central-contracts-20260911`，M5 HEAD `d51a409faf28e34a4cc9a3846a240ec5a041fcf8` 上的 M6 暂存候选。行为基线仍为 `2357b7691f130e8fe62515c1b67d3db6470d9521`。

结论：**PASS；未发现必须修复的阻断问题。** 可以将本阶段审阅状态更新后提交 M6。本文只验收本阶段文档、历史资料处置和现有本地安装证据；不扩大为真实 kernel、完整模型精度、全仓覆盖或 GPU 发布验收。未创建提交、push、GitLab 资源，也未修改实现或其他文档；本审阅只新增本文。

## 审查范围与边界

- 完整阅读本轮实施计划、progress、M6 实施与 wheel 证据、handoff；核对 README、用户指南、架构、数据格式、团队开发、支持边界、路线图、归档处置与当前导航，并交叉检查语义映射、runtime 指南及 M3/M5 独立审阅记录。
- 审阅 M6 暂存的 29 个文件。生产 `src`、`pyproject.toml`、校准包、冻结 `tests/fixtures` 和固定 `tools/ncu_gqa_fa3_20260911` 相对 M5 HEAD 均无差异。M0–M5 提交链存在；没有在本阶段混入独立 CTA/GELU 算法实验。
- README 以项目用途、安装和真实 Python/CLI 入口为主；明确 source 入口与旧编译路径不同，可信 builder 不是沙箱。固定 TileSight 提交、外部 TileLang/TVM 依赖、单 distribution、报告独立导入和 runtime 尚未实现等说明与代码和既有阶段证据一致。
- 数据合同、语义映射与执行注册分别有唯一权威位置；文档没有把 JSON 类型表、语义处理器表和维护 catalog 混为一谈。新 report 的结构校验与旧严格模型校验的差别明确披露，未把接口迁移描述为所有旧调用的无条件替换。
- runtime 仅有协议、数据合同和 `not_run` 占位；已有 CUPTI/NCU 工具不被包装成已交付的 runtime 执行器。已知历史摘要门槛及 M3 未完成的大图 cache 对照仍明确保留，没有借重构宣称精度或全仓测试通过。

## 独立执行的最小检查

本机 Python 3.14，显式使用本副本 `src`：

```text
python -X utf8 -m pytest -q tests/test_refactor_documentation.py
6 passed in 0.83s
```

检查覆盖当前文档本地链接、Python 示例语法和真实 API 关键字、完整 source CLI 参数清单、README 的三个例子文件、七份归档摘要、历史专题索引完整性。没有运行全仓、GPU、大图或重新构建 wheel。

另以只读方式独立复核已保存的 `C:/Users/AG/AppData/Local/Temp/m6-qm6fh7nm/`：

| 核查 | 结果 |
|---|---|
| `result.json` | `status=pass`；8 条命令退出码为 `0,0,0,0,0,0,2,2` |
| wheel | 1,029,090 字节；SHA256 `733d530955d737f52ee9206533032828c0596b71a16a4d345a2b3c8f090aecf4` |
| wheel 中包代码与当前源码 | 336 个 Python 文件逐项比较；仅规范换行，0 差异；当前源码数量也为 336 |
| README / pyproject | 当前字节摘要与构建输入一致 |
| 实际安装探针脚本 | 保存副本与当前 `tools/refactor/check_wheel.py` 规范换行后相同 |
| 冻结输入副本 | `oracle.json` 和 `source-reports.json` 与仓库原件字节相同 |
| 实际报告文件 | 5 HTML + 51 CSV 共 56 个文件，逐文件 SHA256 与冻结 oracle 相同 |
| 归档来源 | 七份归档均与 disposition 中 M5 source commit 的 Git 原文在规范换行后相同；原始字节摘要另由文档测试验证 |

以上不是单纯读取实施方的 PASS 文本：代码、运行脚本、构建输入和实际输出文件都做了独立对账。复用了真实安装运行的既有证据，没有重新声称独立执行过那 8 条安装命令。

`check_wheel.py` 实际使用新临时目录、离线无依赖构建、新 venv 安装以及 `-I` 探针；检查 package 导入来源、新旧引用身份、数据报告冷导入、默认安装资源定位、runtime 未执行行为和 CLI 错误出口。其报告预期来自冻结 oracle，不由当前代码重新生成。安装验证不需要 TileLang、TileSight、Torch 或 GPU，因此其 PASS 不表示那些后端已运行。

## 资料保留与交付范围

七份被替换指南保存原文及摘要；42 份历史专题保留原路径但与当前指南分开索引。带工具引用的 manifest、实验和验证资料没有为整理目录而重写。中文维护指南解释了新旧模块迁移、版本与单位变化、职责边界和按改动范围选择测试；GitLab 只给组织建议，不隐式创建 runner 或启动 GPU 工作。

本阶段完成后可以总结为：结构迁移已有 M0–M5 分阶段独立证据，M6 的当前文档和本地 wheel 安装已通过。仍不能据此承诺 Linux/GPU 发布、Python 全版本组合、runtime 采集实现或 TileOps 全仓 latency/精度。

## 非阻断事项与后续建议

1. `git diff --cached --check` 指出 `docs/archive/legacy-documents.md:47` 末尾多一个空行。这是排版清理项，不影响文档或实现；提交前可删除。
2. 安装探针依赖 `assert`，当前正常 Python 执行证据有效。将来把脚本纳入 CI 时可显式拒绝 `python -O`，避免优化模式跳过检查；本轮不扩充 gate。
3. 原始 wheel、安装结果与报告证据目前保存在本机临时目录。团队接收或发布时应按现有 SHA 保存到选定的制品存储，而不是仅依赖临时路径；这不要求本次新建远端或重跑安装。
4. 本 PASS 后将 progress/handoff 的“待审”状态改为已审，再记录实际 M6 commit；不得预先虚构提交 ID。后续迁移 CTA/GELU 功能仍需独立对账，不属于本次行为保持重构。

这些事项不改变本阶段 PASS，也不隐去原有未完成的验证。审阅没有扩大用户授权范围。
