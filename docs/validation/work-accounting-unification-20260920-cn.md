# 工作量账本统一：实施与验证

日期：2026-09-20。状态：实施、完整产品测试、代表示例、隔离安装及独立代码审阅通过；未提交、未推送。

## 范围与实现

依据[已批准方案](../plans/work-accounting-unification-20260920-cn.md)。开始时间为北京时间 19:14:17。

- `model/work/accounting.py` 集中决定每个轴的次数归属，再生成解释器使用的 ownership 和报告使用的 ledger。二者是同一个决策的两种视图，不是两套计数算法。
- `project_source_work` 返回前核对源事实、实际 Work 和 phase 归属。复用同次参数绑定，不重新解释程序、展开循环或调用 TileSight。
- 计算量、逻辑访问量、循环次数、grid 次数分别保留各自范围。普通循环在 Work 内折叠、上下文循环将次数交给外层，两种方式都保留且不能重复计数。
- 原有 CTA census 和选中 CTA 实例计数继续使用，不给每个 CTA 重新建图。本轮不调整成本、cache、驻留数、CTA 选择或预测公式。

## 旧接口退出

已删除 `build_work_multiplicity`、`validate_work_multiplicity` 及包导出，没有同名兼容 wrapper。这是经用户批准的 API 退出；旧签名不能直接替换为新函数，调用者应取得正式 `SourceDAG` 并使用 `project_source_work`。

保留 `TileLangSemanticInterpreter`、`prove_branches`、仍有消费者的结构分析及公共合同。没有把整个 lowering 模块当作历史代码删除。

| 原监测责任 | 当前覆盖 |
| --- | --- |
| scalar identity、GEMM 单次/循环次数、轴 owner/mirror、domain/grid/thread 一致性 | `test_source_accounting_legacy_migration.py`，真实冻结 GEMM 和可观察 scalar 源事实 |
| 有效参与线程、tile atomic 不重复乘线程、零次数、未知维度、显式参数绑定、外置/内置冲突 | `test_source_accounting.py` |
| 原 GEMM/reduction/conv/attention 的独立 Work 公式 | `test_dag_lowering_stage4_work.py`，仅退出旧账本调用，不改公式预期 |
| 上下文循环、break、不均匀 CTA、最大计算量代表及选中实例对账 | 已有 contextual/CTA census 测试，不复制第二套 gate |

独立代码审阅首轮提出两个有效缺口：同步删掉执行因子并缩小 Work，或同步移动 operation 和 accounting 的 phase 归属，不能仅因内部自洽而通过。修正复用解释器原有的执行域选择，并对照源 phase 的直接语义归属；各增加一条反例。不增加另一套求值器。

## 验证记录

独立设计审阅通过；独立代码审阅第二轮为 CODE REVIEW PASS，两项首轮问题均关闭。独立定向复审 67 passed、2 个官方依赖 skip，21.99 秒；完整环境另行补齐。

- 本地新增账本与退出测试：41 passed，18.97 秒。
- 最终版 wheel 隔离安装：PASS；新账本模块可从安装目录导入，旧两个函数不再导出。证据 `m6-sx8wv7y8/result.json`，wheel SHA256 为 `40fcedbc056cb0945e15e1745bef05e6cc139b812f3ee4c2cb711f3e84fe8e91`。
- 审阅前全套快照已主动停止：435 passed、6 skipped、186 subtests passed，277.43 秒，KeyboardInterrupt。停止原因是独立审阅修正了代码，不能将此快照冒充最终验收；记录为 `accounting-full-01.xml/log`。
- 最终代码快照 `accounting-reviewed-source.tar.gz` 的 SHA256：`3387ffc94cc0412435e9b95f3c8185f37dfdcf8a5cda568965d0042c8a2c2598`。全套和代表 example 均使用该快照。

最终版四个公开 example 均 complete，预测值与冻结基线严格相等（单位 µs）：

| Example | 基线与本轮预测 |
| --- | ---: |
| WS GEMM | 2671.755831318539 |
| WS GQA | 502.6986365502127 |
| Sum | 36.62140952380952 |
| GELU | 71.23139047619047 |

执行 `examples/python_api.py`，关闭 TileLang 缓存、GPU 不可见，成本和调度仍由固定官方 TileSight 提供。逐项输出保存在远端 `accounting-examples-final/`；本地 `accounting-examples-final.json` 保存比较表。这里是模型预测不回退检查，不是新的 CUPTI 精度测量。

另对已有 `contextual-b2-examples-01` 的保存报告进行结构比较，不重新运行历史版本：四例 `results`、`execution_region_plan` 相等。GEMM/Sum/GELU 的 `tilesight_periodic` 与 `tilesight_native_latency` 整段相等；GQA 这两段仅有来源/派生摘要及 schedule identity 不同，数值、Timing 和其他执行内容相等。完整差异保留于 `accounting-examples-structure-diff.json`，并未将整份跨 checkout 报告宣称为字节相同。

183 最终完整产品测试 `pytest tests/ -q`：**1660 passed、321 subtests passed、7 skipped，0 failures/errors，790.48 秒**。JUnit 共 1988 条记录（包含子测试及 collection skip），文件 `accounting-full-final.xml`。不要将 1988 当成独立测试函数数量。

其中正式 persistent attention 入口 **328.512 秒**，不均匀 CTA 的真实 kernel 反例 **1.349 秒**；两个测试均通过。没有另跑一遍 persistent 入口。与前轮 persistent 测试的 334.379 秒相比未见耗时退化，但并非严格性能基准。

7 项 skip 的实际原因与处置：

| 项目 | 数量 | 原因/处置 |
| --- | ---: | --- |
| Perfetto 官方 importer | 1 个 collection skip | 没安装可选 `perfetto.trace_processor`；它不是产品依赖。本轮未安装或验证该外部 importer。普通报告/Perfetto 导出测试已执行。 |
| 官方接口合同 | 1 | 全套未设置 `TILESIGHT_PYTHON`；随后指定相同固定环境补测 **1 passed，1.46 秒**，记录 `accounting-official-contract.xml`。 |
| 四个公开 example opt-in tests | 4 | 全套不再重复开启昂贵模型测试；已独立执行相同四例的真实 `examples/python_api.py`，完整结果及回归对照见上表。这不是宣称四个 pytest 函数本身已执行。 |
| LetStmt 变体 | 1 | 固定 TileLang TIRX 使用 Bind、不提供该 LetStmt 写法，保留明确版本 skip。 |

全套另有两条 warning：测试枚举 `TestEvidenceKind` 不能作为测试类收集、`record_property` 与 xunit2 格式提示；不是 failure，不改变断言。没有新增 skip/xfail 掩盖错误。

固定环境：TileOps `95ba6cae78856ec2f610535fde3d44df198d39e8`；TileLang 0.1.12 开发环境；TileSight `48e4158459bee5df830ae4ab7dda541edaa3dc4d`；`CUDA_VISIBLE_DEVICES=`、`V2P_NUM_SMS=132`、`TILELANG_DISABLE_CACHE=1`，`PYTHONPATH` 显式指向最终 checkout 的 `src`、`runtime/src` 和固定 TileOps。

验证收口时间为北京时间 19:51，约 37 分钟（从 19:14:17 起，含设计细化、独立审阅修正、两次快照验证及文档）。产品测试通过不等于 TileOps 全仓 kernel 均已支持。

最终证据交给同一独立审阅 session 核对后，维持 CODE REVIEW PASS：跳过与补测说明、四例数值、persistent/uneven 入口及 wheel 源码一致性均已核对；审阅没有重复执行测试。

原始记录放在仓外 `../contextual-loop-validation-20260920/`，183 记录位于 `/home/ang.gao/tilesight-preview-20260920-r29R3c/`。本轮未采集 GPU、CUPTI 或 NCU。
