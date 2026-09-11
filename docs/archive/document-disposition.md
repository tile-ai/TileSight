# 旧文档处置清单

当前规范只由[文档导航](../README.md)列出的现行指南定义。历史文档的旧路径、数字、待办和“已完成”判断都必须结合当时的代码、输入和实验分母阅读。

## 已归档后重写

| 原路径 | 原文保存位置 | 当前入口 |
|---|---|---|
| 根 `README.md` | `pre-refactor-20260911/project-README.md` | 新中文项目首页 |
| `docs/README.md` | `pre-refactor-20260911/docs-README.md` | 现行指南与历史证据分开的导航 |
| `docs/cli-user-guide-cn.md` | `pre-refactor-20260911/cli-user-guide-cn.md` | 当前source Python/CLI指南 |
| `docs/support-status-cn.md` | `pre-refactor-20260911/support-status-cn.md` | 不夸大全仓支持的边界说明 |
| `docs/roadmap-cn.md` | `pre-refactor-20260911/roadmap-cn.md` | 当前未实现工作 |
| `docs/architecture-workflow-cn.md` | `pre-refactor-20260911/architecture-workflow-cn.md` | 指向新的 `architecture.md` |
| `docs/runtime-observation-contract-cn.md` | `pre-refactor-20260911/runtime-observation-contract-cn.md` | 指向实际v1合同 `runtime.md` |

七个原文均未删除，字节摘要记录在[机器清单](../refactor-20260911/document-disposition.json)。一次性归档脚本拒绝覆盖已有目录，不用于常规开发。

## 原路径保留的历史资料

`docs/manifests/`、`docs/validation/`、`experiments/` 和固定NCU目录含有工具引用、来源摘要或实验路径，因此不改名、不搬动、不刷新内容。其他旧专题计划/实施报告保留原路径以避免破坏这些固定引用，但只作为历史资料，不在当前规范导航中宣传为新接口或当前支持承诺。

例如GQA流水/typed-copy计划、TileOps扫描与缓存阶段报告、旧定标/工作量设计、技术协议及过去的模型误差讨论，均应按历史上下文阅读。详见[历史专题索引](legacy-documents.md)。其中仍有可用背景知识，不代表全部内容过时；采用接口时应回到新的权威指南和代码签名核对。

`docs/archive/refactor-study-20260910/` 保存最初仅研究阶段；`docs/refactor-20260911/` 保存正式实施的冻结、阶段证据与独立review。研究原型不是正式迁移完成证据。原研究副本未覆盖；其中平台不允许清理的临时审阅目录仍保留在原研究副本，没有绕过删除限制。

## 新文档

当前架构、数据格式、语义映射、report、runtime、tools和团队开发文档均随实际实现重写。安装结果单独记录在阶段证据中，不把README写成测试日志。GitLab只给组织建议，不创建真实远端或runner。
