# 实验功能整合到重构版本

日期：2026-09-11。结构重构恢复点为 `e9a6a39`，实验来源为 `experiment/cta-dependency-composition` 在 `2357b76` 之上的已验证工作区。此记录与M0–M6的行为保持验证分开：本轮明确包含功能和数值变化。

## 合入内容

| 功能 | 重构后的唯一实现 | 边界 |
|---|---|---|
| CTA驻留与TileSight接线 | `model/backends/tilesight/source_pipeline_grid.py`、`native.py` | 使用source容量估计；明确H200 WGMMA 1 CTA/SM假设，不读取寄存器编译结果 |
| 纯表达式复用 | `model/work/expressions.py`、`model/lowering/work.py` | 单操作内精确复用，不重写语义树或重新计算访存流量 |
| 表达式图数据格式 | `contracts/work/expressions.py` | 唯一类型定义；旧模块只作兼容引用 |
| 取消正式DAG缓存抽样 | `model/backends/tilesight/memory_costs.py` | `sample_budget=None`；使用TileSight原有缓存与成本模型 |

所有正式入口继续调用`model/api.py`，未增加GEMM/Attention专用产品入口。迁入的复现脚本放在`tools/`，不随wheel安装；诊断用CUDA/NCU实验记录不属于source模型输入。旧专用模型对照工具自己的抽样设置没有替代正式DAG路径。

## 验证范围

- 既有表达式复用、CTA驻留、重构目录与文档合同测试。
- 离线wheel构建、隔离环境安装、CLI错误行为和HTML/CSV报告回归。
- 183固定环境，重新执行Python builder取得TIR，再运行正式source入口；禁止JIT compile并隐藏GPU，验证模型不依赖CUDA编译产物。
- 保留历史CUPTI对比，不重新执行全仓扫描或CUPTI采集，不改变模型系数。

复现环境：TileLang v0.1.12源码环境；官方TileSight `48e4158459bee5df830ae4ab7dda541edaa3dc4d`；新GQA使用TileOps `7435f7411ec797075a9f08c3b6d08f41feb01071`。远端本轮目录：`/home/ang.gao/refactor-integrated-20260911-0JvdZ2`。

验证结果：

- 本地首组测试最终58 passed、7 dependency skips（其中2项为本轮新增模块/类型身份检查）；其余重构测试54 passed、87 subtests passed。文档导航新增条目后单独6项复核通过。
- 183首组58项全部通过，无依赖跳过。第一次远端上传遗漏calibration_packs导致1项资源定位测试失败；补齐原有数据文件后原测试通过，没有修改实现来绕过检查。
- 离线wheel构建与隔离安装通过；wheel SHA256为`90e8281ab323225227b8c2e2dad32fe4de814debe4f635ba29e67682f3a5e1e1`。新环境生成5份HTML和51份CSV，通过冻结报告比较。证据位于本机`C:/Users/AG/AppData/Local/Temp/m6-b25am7f9/result.json`。
- 迁入的native、source_pipeline_grid、work和表达式算法，去掉导入路径差异后的顶层函数AST与实验源完全相同。数据类型单独迁到contracts，已验证旧新入口引用同一对象。

| 重新构建的测例 | 本轮预测 kernel body（µs） | 与最新实验结果比较 |
|---|---:|---|
| 仓库GEMM 8192³ | 2677.400641 | 一致 |
| TileOps显式WS GEMM FP16 NT 8192³ | 2671.755831 | 一致 |
| softcap Attention，序列8192 | 1176.696156 | 一致 |
| GQADenseWsKernel，序列8192 | 502.698637 | 一致 |
| GELU | 71.231390 | 一致 |
| ReLU | 71.096252 | 一致 |
| Sum 8192×8192 | 36.621410 | 一致 |
| Sum 16384×8192 | 72.098400 | 一致 |
| elementwise/reduction示例128×128 | 2.941681 | 一致 |

完整输入、TIR摘要、Work、提交给TileSight的数据与预测结果保留在本地`artifacts/refactor-integration-20260911/`和上述远端目录。GEMM比较脚本另外检查原TIR与循环拓扑不变，并确认正式缓存请求的sample_budget确为None。TileOps GEMM使用旧固定版本`95ba6cae78856ec2f610535fde3d44df198d39e8`，与新版GQA来源区分；不是声称当前TileOps所有入口均已验证。

上述数字均为模型结果，未新增CUPTI采集。当前examples中的GEMM没有显式warp-specialized分支，GQA只有配置；表内显式WS GEMM和GQA由tools调用外部固定TileOps源码，还不是仓库自包含示例。

## 历史审阅与仍然存在的问题

- [CTA接线审阅](../validation/cta-residency-formal-independent-review-20260911-cn.md)、[表达式复用审阅](../validation/cta-expression-reuse-independent-review-20260911-cn.md)保留原文，是实验实现的审阅，不冒充本轮迁移的新独立审阅。
- [WGMMA驻留假设 (frozen history)](https://aisw.aigcic.com/aisw/infra/kt-tilelang/kt-tilesight/-/blob/5fe53208f260e3da1734a34519745f552832474b/docs/validation/h200-wgmma-residency-policy-20260911-cn.md)与[缓存抽样实验](../validation/gemm-periodic-difference-20260911-cn.md)解释数值改变的原因。
- GQA取消抽样后预测仍低于历史CUPTI约31.3%；本轮只是迁移，不宣称已经消除误差。
- 1 CTA/SM是当前H200建模假设，不是WGMMA硬件限制。source容量不等于实际寄存器约束下的驻留数。
- 取消抽样会增加缓存分析时间；遍历的是模型请求，不是真实执行跟踪。
- GitLab发布状态以实际push结果为准；本地commit或wheel通过不表示已经上传。
