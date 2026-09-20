# 数据合同整理：阶段验证记录

日期：2026-09-20。基线 `95d0ab38980a1e486abeb60d3acd348198359cbd`。
分支 `refactor/contracts-20260920`。本记录随合同整理提交保存，不代表全仓零失败验收。
上游仍为 TileSight `48e4158459bee5df830ae4ab7dda541edaa3dc4d`，未混入预览接口升级。

## 已通过的独立审阅

- 第一批无消费者代码、影子类型、重复历史版本 fixture 清理：CODE PASS。
- 共享缓存字段、冻结旧报告的明确投影、PeriodicEstimate 权威定义：CODE PASS。
- 异常类型路由、结构验证顺序、catalog 身份及属性声明同步：CODE PASS。
- 第二批测试隔离/故障注入位置维护：限定 CODE PASS；旧 persistent 成功用例仍未通过。
- R0/R1 历史发布流程退出：CODE PASS，现行provider保留。
- wheel 验证改为源码与安装包一致性：CODE PASS。

审阅范围及具体结论见 [审阅记录](../plans/contracts-consolidation-review-20260920-cn.md)。

## 定向测试

以下是不同阶段的定向运行，存在重叠，不把数量累加为全仓通过数。

| 运行 | 结果 |
|---|---|
| 第一批清理、公开报告、fixture、合同边界 | 44 passed，4 subtests |
| 缓存报告、性能报告、合同边界、诊断 | 46 passed，11 subtests |
| NCU、NCU补充、联合访问反馈、报告边界 | 43 passed |
| 183 真实 Git checkout 的三项来源/历史检查 | 3 passed |

三项 Git 检查在 archive 中曾失败；换为含完整历史的 checkout 后，未改断言即通过。
第二批已处理不同 TileOps checkout 共用进程，以及已删除模块的旧故障注入位置。
对工作量或依赖断言的差异不直接改 expected，先检查正式入口和输入来源。

旧 Attention anchor 进一步确认了环境错配：manifest 声明 TileOps95ba6cae，环境实际导入3836e9ba。
实际 TIR 摘要34e86b84…与 manifest d636eb7b…不同，因此该回放不支持“原冻结输入已经回退”的结论。
主工作区的 TileOps Git 对象中找到了真实95ba6cae，已导出到183独立目录；再次get_tir的摘要精确匹配d636eb7b…。
真实冻结输入的 stage3/4 重验结果为14 failed、26 passed、24 subtests；
完整入口仍因非均匀时间数量返回 projection_unsupported。因此版本错配是实际问题，
但不是这组失败的全部原因。未修改旧成功预期或产品算法。

## 四个正式模型示例

183，Python 3.12 / TileLang 0.1.12，`CUDA_VISIBLE_DEVICES=`、
`TILELANG_DISABLE_CACHE=1`；从本次源码取得 TIR 并分析，没有执行 GPU kernel、
没有重采 CUPTI/NCU。每个输出使用新的目录，不复用旧报告结果。

| 测例 | 基线预测 µs | 候选预测 µs | 完整状态 |
|---|---:|---:|---|
| WS GEMM，8192³ | 2671.755831318539 | 2671.755831318539 | complete |
| WS GQA，sequence 8192 | 502.6986365502127 | 502.6986365502127 | complete |
| Sum，8192×8192 | 36.62140952380952 | 36.62140952380952 | complete |
| GELU，67108864 元素 | 71.23139047619047 | 71.23139047619047 | complete |

`results`、`semantic_summary`、phase 和 dependency 记录逐项完全相同。
`report_facts` 比较中除来源相关 `stable_id` 外没有其他变化；未通过放宽数值容差得到一致。
这证明四个示例未回退，不证明其它输入或与实测的精度。

183 原始结果位于任务目录
`/home/ang.gao/tilesight-preview-20260920-r29R3c/reports-contracts`；
基线为同目录 `reports-baseline`。比较脚本 `compare_contracts_examples.py` 留在该证据目录。

## wheel 验收通过

第一次已成功构建根包并离线安装到全新 venv，但报告检查失败于旧呈现快照：
当前新增了四张诊断/环境/内存表，而脚本仍要求历史 view/HTML/CSV 摘要及51张表。

已在未修改的95d0ab3基线复现：complete view 摘要
`7794f96e039e11203a80e391ccb7fdd70405adf86555c85a40797377d57b887f`，
历史 oracle 为 `8acd2354f7b73fbccb36bb30cc722948df447b72c2a9d3abfcc5013c7b37d4f9`。
该次运行没有被记为整体通过。

经独立设计审阅后改为同一冻结输入在本次源码与安装 wheel 两侧的完整输出一致性，
保留输入摘要、导入隔离及 CLI 行为检查，不改历史oracle或产品渲染代码。
完整运行及独立代码审阅均通过：5份payload/view/HTML、71张CSV及完整表集合相同；
源码origin在复制的s/src，安装origin在新venv/site-packages。针对性工具/报告测试14项通过。

本地证据：任务目录 `m6-rma7j0ki/result.json` 与 `source-reference.json`；
wheel SHA256为 `7a575a7df56b3709ce74d077376d15bd7e8e9024c39e097d04c4d48c09423195`，
大小805024 bytes。方案见 [wheel验证更新](../plans/contracts-wheel-check-update-20260920-cn.md)。

## 中间检查时尚待完成（最终分界见末节）

- 旧 stage3/4 工作量断言与正式 source 路径的逐项对账。
- 解决下述全仓验证的剩余失败，再做最终验收；不能把分批通过当整体通过。
- 模型/运行时/联合报告完整不回退检查和最终独立审阅。

当时尚未提交或推送，不宣称全仓通过。

下一批方案见[固定输入测试处置](../plans/contracts-anchor-test-disposition-20260920-cn.md)。
独立审阅指出：旧真实persistent Attention的成功断言改为不支持，是支持范围决策，
不能仅以测试维护名义实施。用户随后确认先提交整理、再修循环解析；成功断言保留，不改成不支持。无当前消费者的内部命名断言可以单独退役，
仍服务正式入口的`prove_branches`反例必须保留，不要求为每项历史断言重建旧流程。
本轮尚未实施该批测试处置。

## 本次全仓测试结果

Windows：`1286 passed, 211 skipped, 278 subtests passed`，285.36秒。没有失败。
211项跳过包括缺少TileLang/TVM、固定TileSight源码，以及可选集成开关；不将它们视为通过。

183：真实Git checkout，TileLang0.1.12、TileSight48e4158、明确优先导入TileOps95ba6cae，
`17 failed, 1517 passed, 7 skipped, 312 subtests passed`，384.71秒。
pytest的failure数包含子测试，不能称为17个独立kernel或17个独立test函数。

| 失败分组 | 失败记录数 | 处理状态 |
|---|---:|---|
| 旧stage3/4的结构、工作量与计数合同 | 14 | 独立审阅逐项处置；不能直接更新数值expected |
| 旧persistent Attention完整模型成功预期 | 1 | 固定输入也返回非均匀数量不支持，尚未解决 |
| GEMM成本绑定只预期tensor，漏掉copy类型转换的CUDA绑定 | 1 | 核对现行转换语义与回归依据后再决定测试变更 |
| 文档链接：远端候选漏同步未跟踪的plans文档 | 1 | 补齐候选文件后，文档测试4项通过；未修改断言 |

7项跳过逐项说明：

- Perfetto官方导入器测试文件未安装可选SDK；普通Perfetto导出合同测试已执行。未宣称完成官方导入器验证。
- 官方TileSight合同检查未设置`TILESIGHT_PYTHON`。随后用同一已固定Python显式补跑，1项通过。
- 四个正式示例测试为opt-in。已用正式example脚本完成同输入基线/候选回放，结果见上表；不是因缺依赖跳过后直接声称成功。
- 一项LetStmt变体：固定TileLang TIRX使用Bind而非LetStmt；相应Bind路径保留验证。

原始JUnit证据在仓库外任务目录：`contracts-candidate-windows.xml`、`contracts-candidate-full.xml`。
远端补齐文档与显式合同检查是定向复验，不篡改原全套结果为零失败。

按classname与test name对照基线JUnit，除已修正的候选文件同步遗漏外，剩余13个失败test函数均在基线失败列表中。
它们贡献16条失败记录（含子测试）；这排除了本次新增失败节点，但不能据此豁免现行功能缺口或宣称全部结果不回退。

## 本轮提交前最终检查

用户确认的发布顺序见[计划第 8 节](../plans/contracts-consolidation-20260920-cn.md#8-本次提交与后续任务的分界用户确认后补充)：先提交合同整理与测试维护，再单独修复上下文相关循环解析。本轮不调整模型公式，不把旧 persistent 的成功断言改为失败预期。

最后一次 183 全套仍使用上述固定 TileOps/TileLang/TileSight、真实 Git checkout、禁用缓存且不访问 GPU 的条件：

pytest 终端总结为 **1523 passed、13 failed、7 skipped、312 subtests passed，384.00 秒。**
JUnit 实际有 1538 个 testcase 节点（1521 个无失败/跳过、10 个失败、7 个跳过）；suite 的 tests=1855 含子测试统计。
子测试插件的终端 passed 口径与 XML 节点数不同，不把两者相加或声称一一对应。
JUnit 的 13 条失败记录归属 10 个测试函数；逐项按 classname/name 对照未修改基线，新增失败节点为 0。
不要将 JUnit 含子测试的总数解释成 kernel 数量。7 项跳过原因与上节相同。
证据保存在任务目录 `contracts-candidate-final.xml`，183 同名 `.log` 保留完整输出。

本轮三个测试维护项已全部实际通过：

- GEMM 保留 tensor 原断言，并证明额外 CUDA binding 是 K 循环外一次 128×128 的 FP32→FP16 copy conversion；semantic FLOPs 为 0，issue count 为 16384，明确使用已有 generic proxy。
- Scalar identity 使用零维加法事实和真实解释器/结构推导器/倍率构建器生成 identity=1；正例无错误，缺失及目标篡改两反例拒绝。旧大测例的其余 mirror 反例也通过。
- Conv 保留 distance=1 的 accumulator 语义 carry；官方有限一次展开没有第二轮实例，正式 native 的 8 个 phase 各出现一次。只修测试，未修改实现；详见[独立核实](contracts-conv-carry-20260920-cn.md)。

剩余失败全部来自旧 persistent Attention 测例及其 Stage3/4 断言，涉及首尾 guard、历史分组、工作量/倍率、字节口径和正式入口的非均匀循环数量准入。
其中既有当前解析缺口，也有待按现行职责核对的历史断言；不能将 13 条记录全部称为同一个 bug 或 13 个 kernel。
正式入口仍报告 `nonuniform_source_pipeline_quantity:axis:0008.extent`。这部分留到下一步，不删除监测、不调整 expected 做绿。

独立复审定向两组分别为 56 passed / 4 subtests、42 passed / 9 subtests；见[限定发布审阅](contracts-release-review-20260920-cn.md)。
最后暂存检查去除了 `cache/shared.py`、`results/timing.py` 各两行文件尾空行，无 Python token 变化；同步 183 后相关合同补验为 28 passed / 9 subtests。
全套 XML 对应清除空行前的同语义版本，不重复运行整套。

最终根 adapter wheel 使用清除空行后的源码重新构建并在新 venv 安装，验证通过：5 份报告、71 张 CSV 与源码输出精确一致。
证据：`m6-wnmp2gah/result.json`；wheel SHA256：
`7da89f3aa30abec18f9255fb5d33fb50652bc383fe3d9943c1605536476fd8c0`，805020 bytes。
此前 wheel 记录保留作为历史，不覆盖；本轮 `runtime/` 未改，没有新增独立 runtime wheel 验收声明。

四个正式示例的数值/结构不回退证据仍见上表。真实 runtime/joint 回放的数值与结构一致，但 fresh joint 全部身份字符串及渲染引用的派生证明尚未闭合，继续按[回放记录](contracts-runtime-replay-20260920-cn.md)披露。
因此本次是**限定范围的整理发布**，不是全仓零失败，也不是原计划 S4 全部验收通过。

已删除的旧扫描发布工具、历史清单和冗余 fixture 均可从本次提交的父版本恢复；没有删除原始外部测量文件。
