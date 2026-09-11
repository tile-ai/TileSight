# M6：当前文档与安装验收

当前状态：文档、归档与安装验收已完成，等待独立review；未提交，不将dirty改动算作交付。

## 当前文档

README重写为中文项目介绍、安装、Python/CLI、只生成报告及代码职责；不以历史扫描数字承诺全仓latency，也不写成测试报告。当前用户指南、支持边界、路线图和文档导航一并重写；架构、数据格式、语义扩展、report/runtime/tools指南与实际代码对应。新增 `docs/development.md` 描述角色分工、依赖、兼容映射、版本政策和针对性验证。

GitLab部分只有组织建议：没有创建真实仓库、runner、CI变量、权限或远端发布。README明确运行kernel还需要兼容TileLang/TVM与固定TileSight checkout，当前runtime执行器未实现。

## 旧文档处置

七份被替换指南在重写前逐字节保存到 `docs/archive/pre-refactor-20260911/`；原路径、去向、原始SHA见 `document-disposition.json`。新文档有两处保留旧链接入口转向现行指南。其余42份旧专题按原路径保留，单列 `docs/archive/legacy-documents.md`，不混入当前规范导航。

固定manifest、验证及实验路径可能参与工具引用和来源摘要，因此没有为了整理目录而重命名或重写它们。具体说明见 `docs/archive/document-disposition.md`。原研究副本和旧原型证据没有覆盖。

## 验证

`python -X utf8 -m pytest -q tests/test_refactor_documentation.py`：6 passed。检查当前文档链接、Python示例语法及真实函数关键字、CLI参数表、README三个实际example路径、七份归档摘要和42份专题索引完整性。

真实离线wheel构建/新venv安装PASS，详见[m6-wheel-evidence.md](m6-wheel-evidence.md)。复用本次已保存产物和输入摘要，不因中断再次构建或重跑5报告。安装包5 HTML/51 CSV与冻结oracle逐摘要一致；CLI两个help和缺依赖/坏输入JSON行为、纯导入边界、兼容对象及share资源定位通过。

恢复后再次核对README SHA和wheel SHA与原证据完全相同，result.status仍为pass；wheel中336个包Python文件逐项与当前src规范化换行比较，0差异。当前src相对M5提交无diff，因此现有安装产物确实对应待交付代码，不只是沿用旧测试结论。额外复跑文档6 tests PASS（0.69s），未重建wheel。

未验收：本机无TileLang/TVM/Torch，不运行真实kernel、GPU、远端或全仓扫描；不承诺Python所有声明版本的平台组合。独立GELU/CTA实验未合并。历史快照失败与M3未完成的完整cache大图对照仍按各阶段原记录保留，没有掩盖为PASS。
