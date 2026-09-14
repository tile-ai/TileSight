# 正式重构交付入口

> 后续状态：最新功能和四个用户示例已发布到GitLab main（30fd232）。下文M0–M6限制与证据按历史阶段阅读；当前接口以docs正式指南为准。一次性迁移脚本和顶层artifacts已完成清理，见../internal/repository-cleanup-20260911-cn.md。

M0–M6结构重构已完成，文档与wheel验收已获独立review PASS，并补充183环境中的三组fresh source端到端验证。恢复点为`e9a6a39`。后续CTA驻留、表达式复用、取消缓存抽样的功能合入单独记录在[实验功能整合记录](experimental-integration.md)，不混入下方原始重构证据。

## 代码与来源

- 独立副本：`C:/Users/AG/新建文件夹/tilesight-for-tilelang-refactor-20260911`。
- 本地分支：`refactor/central-contracts-20260911`。
- 行为基线：`2357b7691f130e8fe62515c1b67d3db6470d9521`，tag `refactor-baseline-20260911`。
- M0真实采用原主目录819369d之上的13 tracked改动和27 untracked文本文件，逐项来源与排除见[冻结清单](baseline-manifest.json)。不是只取旧HEAD，也没有复制凭据或大实验二进制。

| 阶段 | 本地提交 | 独立审阅 |
|---|---|---|
| M0 真实工作树冻结 | `2357b769` | [PASS](review-m0.md) |
| M1 contracts及两层校验 | `b650b440` | [PASS](review-m1.md) |
| M2 前端/语义映射与注册 | `b4e34d9d` | [PASS](review-m2.md) |
| M3 model图/工作量/后端 | `d32eb3be`；随后 `7df87e51` 仅规范文件结尾 | [PASS](review-m3.md) |
| M4 纯数据report | `f033ff09` | [PASS](review-m4.md) |
| M5 tools/runtime合同 | `d51a409f` | [PASS](review-m5.md) |
| M6 文档和安装 | 本次提交 `docs: finalize reviewed refactor handoff and installation evidence` | [PASS](review-m6.md) |

主工作目录未修改；未push、未创建GitLab远端或runner，未操作GPU/活动扫描/NCU部署。共享Git对象库中的GELU/CTA实验没有合入。

## 现在从哪里读

[项目README](../../README.md) → [用户与开发文档导航](../README.md)。

当前职责和流程见[架构](../architecture.md)，中心数据定义见[数据格式](../data-contracts.md)，callee/context/descriptor/handler的权威位置与扩展方法见[语义映射](../semantic-mapping.md)。[团队指南](../development.md)包含旧新模块映射和按领域验证建议；[工具指南](../tools.md)列出保持不变的扫描启动路径。

数据schema集中在contracts各子域，注册和推导逻辑在model。model拥有Python/TIR、事实、phase、Work与TileSight调用；report消费数据并统一生成HTML/CSV。runtime只有Protocol和not_run占位，真实采集仍待同事实现。旧import作为轻量兼容引用保留，不要求迁移所有历史服务接口。

新report与旧顶层严格接口的校验强度不同，迁移调用方时请先读[报告指南](../reporting.md)。既有source输出、HTML/CSV和模型数值保持冻结行为；runtime使用新独立版本，未伪装成旧source格式。

## 验证与安装产物

逐阶段结果见[进度表](progress.md)，不同测试集合有重叠，不累加为全仓覆盖率。M1–M3验证了类型/codec、schema及语义映射、真实172-phase GQA roundtrip和Work/operation输出；M4–M5验证报告、工具身份、runtime占位和旧新接口边界。

M6离线wheel安装证据见[m6-wheel-evidence.md](m6-wheel-evidence.md)。实际产物在 `C:/Users/AG/AppData/Local/Temp/m6-qm6fh7nm/`，wheel为 `wheels/tilesight_for_tilelang-0.3.0-py3-none-any.whl`，SHA256为 `733d530955d737f52ee9206533032828c0596b71a16a4d345a2b3c8f090aecf4`。

新venv中的5份HTML/51份CSV与冻结oracle逐摘要一致，CLI、纯导入、兼容对象和share资源定位通过；336个包Python文件与当前源码无差异。产物及两次脚本调试失败目录保留，没有覆盖或删除历史证据。

2026-09-11另在183的独立Python环境安装同一wheel，验证了GEMM 8192³、softcap Attention（序列8192）和elementwise/reduction示例：从Python重新取得TIR，经正式source CLI生成完整模型结果、3份HTML和36份CSV。见[输入、结果及复现方式](fresh-source-evidence.md)。这项是模型路径验证，不是GPU实测或CUPTI精度验证。

## 明确没有完成的验证或功能

- 已在Linux上验证真实Python→TIR→TileSight→报告；未运行GPU kernel或全仓扫描，未进行CUPTI对比。本机没有TileLang/TVM/Torch，仍不声明所有Python版本兼容性。
- runtime执行器未实现；当前只能接收显式已有测量数据，或返回真实not_run。
- 没有借结构重构修模型误差、报告旧文案或引入GELU/CTA实验。主线后续改动需单独对账、迁移和审阅。
- M3完整大图cache对照曾因耗时停止，未宣称PASS；保留的是定向Work/operation一致性证据。
- 历史source/cache digest、Stage-F registry及P3 producer快照门槛仍按原阶段记录列出；不更新fixture或放宽校验做绿。Stage-F代表失败已在2357b769复现。

七份旧指南原文已归档；42份历史专题及固定manifest/实验路径保留，和现行指南分开索引，见[文档处置清单 (frozen history)](https://aisw.aigcic.com/aisw/infra/kt-tilelang/kt-tilesight/-/blob/5fe53208f260e3da1734a34519745f552832474b/docs/archive/document-disposition.md)。原研究副本中的平台限制临时目录仍保留，未绕过清理限制。

后续由团队owner选择接收/合并目标并配置GitLab。当前授权范围的交付只在独立副本和本地历史，不自动替换主工作目录或发布远端。
