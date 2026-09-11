# TileSight 重构调研交付入口

调研结论：推荐一个 GitLab monorepo、首期一个 distribution，内部按 `contracts / model / report / runtime / tools` 划分。中心契约按语义域拆文件，注册行为与schema分开；runtime只冻结合同。正式生产迁移与GitLab发布尚未执行，需另行批准。

隔离副本：`C:\Users\AG\新建文件夹\tilesight-for-tilelang-refactor-study-20260910`。分支：`study/central-contracts-20260910`。冻结提交：`819369d898c8ea0786e608f249dca7aa8a32e3dd`。原主目录、生产src、原pyproject和tests未改；没有push、GPU实验或全仓重扫。

## 交付物

| 文档 | 内容 |
|---|---|
| [plan.md](plan.md) | 当前职责/依赖、包装方式、S1–S3研究边界、M0–M6实施顺序与GitLab协作 |
| [mapping.md](mapping.md) | 真实source/兼容调用、现有文件→目标职责、pure validator/model后置条件、CUPTI字段迁移 |
| [contracts.md](contracts.md) | semantic mapping/facts/PhaseGraph/ModelInput/ModelResult/RuntimeRequest/RuntimeResult/ReportDocument权威来源、版本、identity与registry对账 |
| [prototype-results.md](prototype-results.md) | 独立wheel/注册与报告等价验证、命令、限制与产物位置 |
| [prototype-manifest.json](prototype-manifest.json) | 168份输入（167生产源+1fixture）、31个AST提取、17个生成文件、脚本和wheel的hash绑定 |
| [prototype-result.json](prototype-result.json) | 5个payload、51张CSV与完整view/HTML等价、6拒绝case、67条surface等结果 |
| [review-s1.md](review-s1.md) | 独立计划审阅：4项阻断修改后DESIGN PASS |
| [review-s2.md](review-s2.md) | 独立原型审阅：CODE PASS，另一次干净安装复现 |

原型脚本：[build_prototype.py](../../study/build_prototype.py)、[verify_isolated.py](../../study/verify_isolated.py)。所有构建源码/环境在ignored的`study/build/`，不由生产包import。

## 实际得到的结论

既有source报告可拆出纯contracts/report包：两个wheel在无TileLang/TVM/TileSight/原产品包的干净环境离线安装；5种状态的完整JSON、view、HTML和51张CSV逐字节一致，原8个source报告测试仍通过。handler registration数据类与注册运行逻辑也能分开。67条surface及descriptor、54条surface的match context沿用既有权威及派生规则。

这些结果不代表9483行vnext_schema已迁移，不代表全handler/maintenance闭包、runtime实现或GPU数值准确性已经完成。生产迁移必须使用已存档的独立fixture，并验证旧新facade指向同一class对象、顶层import惰性和wheel资源。现有模型算法和报告文字未改变。

## 团队接手时的关键决策

1. 指定contracts/model/report/runtime/tools责任人与备份，使用M0白名单决定保留的入口；source链依赖vnext语义核心，不能按旧文件名删除。
2. M1先拆纯合同；会重跑phase/region/dependency等projector的验证放model，避免contracts反向依赖模型。`contracts.py`换同名包必须原子处理。
3. M2收敛semantic catalog：surface规则、context证据、handler行为、maintenance覆盖各自拥有唯一字段；descriptor由版本化规则派生，对账gate拒绝漂移，不按kernel family分类。
4. M3拆模型边界；M4接统一报告；M5保留稳定扫描入口、8K+冻结manifest、不hotfix、单kernel/launch身份和模型/CUPTI差异比较。旧采集tools继续使用，runtime产品仍待独立实施。
5. M6由维护者准备GitLab CI/CODEOWNERS与发布候选；合同改动要求生产者和消费者共同review，每步完成独立session审阅再继续。

## 主线变化与后续限制

主线GQA的typed-copy FP32→FP16计算work修复不在冻结819369d中。真正启动迁移前，应在新的迁移副本汇入获准主线版本并重新冻结基线和fixtures，再核对copy compute/access分面、quantity与schedule行为；不能直接把本研究旧结果当修复后回归基线。原调研副本保持冻结，不拉取覆盖。

已知旧报告文字“默认采用最短周期”与maximum_workload_scenario选择不一致，原型保留；日后若修正文案应与纯搬迁分MR。当前静态import gate只覆盖原型实际包名，生产CI应按目标依赖图建立允许名单。hash清单用于可审阅复现，没有宣称带签名的供应链安全证明。仅在Python3.14/Windows验证过本原型，其他支持版本属于正式CI验收。

`prototype-cnod1xcx`为独立审阅重建目录，平台拒绝清理后已保留；`prototype-ge0r9s1u`为初轮实验；最终证据为`prototype-vae8mxj6`。全部属于ignored本地产物，没有绕过限制删除，没有发布。

S3交付索引与总结已完成。根会话已核对索引、S1/S2独立审阅、冻结基线及生产目录未改动的边界，
接受为重构调研交付；正式生产迁移与GitLab发布仍未开始。后续全仓扫描发现的新版TileOps入口兼容问题
也应纳入M5迁移前基线核对，不能把本原型视为这项兼容已完成。
