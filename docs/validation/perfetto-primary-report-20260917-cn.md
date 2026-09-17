# Perfetto 主报告验证（2026-09-17）

基线：`5d2041565ad5db02c06784e0111798f1307095d7`。本轮修改报告数据出口、诊断和展示，不修改 kernel、成本模型、缓存算法或 DAG 调度。前序 example runner 尚未提交的改动保留并继续接线。

## 交付

- `report/analysis.py` 集中管理模型诊断规则与可配置阈值，输出同一份带来源、范围及缺失原因的记录。
- `render_report_bundle()` 为推荐入口；source CLI 新增 `--report-dir` 和 `--diagnostic-thresholds`。
- Perfetto 包含官方周期排程、资源窗口、依赖、Phase 成本记录和问题分析；模型与联合明确区分。
- 联合导出使用实际 joint periodic/native 结果；NCU 指标和已有比较结果附在独立轨道，不能改变模型起点或耗时。
- HTML 只显示摘要、问题及 Perfetto 文件链接；CSV 保留操作、阶段、依赖、缓存与执行环境。
- 四个 examples 默认生成报告包。NCU 工具自动保留纯模型报告，不再仅给联合报告。

## 真实模型重跑

在 183 的独立目录 `/home/ang.gao/examples-report-20260917-WXYrXs/repo` 执行 `examples/run.py all --mode model`。环境为 Python 3.12 / TileLang v0.1.12 / 固定官方 TileSight `48e4158459bee5df830ae4ab7dda541edaa3dc4d`，`CUDA_VISIBLE_DEVICES` 为空、`TILELANG_DISABLE_CACHE=1`。本轮没有重新采集 GPU，也没有修改采集频率。

第一轮暴露新增操作明细中的 `_FrozenJsonMap` 不能直接 JSON 序列化；已在结果出口使用现有统一 canonical JSON 转换，不改内部事实对象。第二轮四项全部完成。

| 示例 | 模型时间 µs | 与原模型差异 | 最终 Perfetto 模型阶段区间（4 个周期） | HTML 字节数 |
|---|---:|---|---:|---:|
| GEMM 8192³ | 2671.755831318539 | 未改变 | 72 | 18636 |
| GQA 8192，H16/KV4/D64 | 502.6986365502127 | 未改变 | 528 | 142241 |
| Sum 8192×8192 | 36.62140952380952 | 浮点末位差异，< 1e-12 相对误差 | 0，无起点 | 13817 |
| GELU 67108864 元素 | 71.23139047619047 | 浮点末位差异，< 1e-12 相对误差 | 0，无起点 | 13766 |

Sum/GELU 的 trace 不是空文件：分别有 5/3 个源阶段成本记录、资源需求、缓存与网格诊断。没有有限排程起点，仍标 `metadata_only`，不会按阶段顺序累加伪造时间线。GQA 原 HTML 约 26 MB；新摘要约 142 KB。

最终本地报告目录：`C:/Users/AG/新建文件夹/perfetto-reports-20260917-final/`。每例分 `model/`、`runtime/`、`joint/`。runtime 与 joint 使用同日已经完成的 NCU 观测和联合重算结果重新渲染，不声称重新采集。

## 验证结果

- 相关合同、诊断、报告、example、文档及官方导入器测试：126 passed，11 skipped，18 subtests passed。跳过项为 4 个需要显式开启的真实 example 测试，以及 7 个需要另外指定历史外部证据目录的导入测试；本轮另行完成上述四例真实重跑和 16 份实际 trace 导入检查。
- 官方 Perfetto Trace Processor 检查四例的模型、runtime、联合共 16 份文件：无非零 warning/error 统计，导入后的模型阶段数量与 JSON 一致；独立 runtime 只有指标/诊断，不含伪造的 Phase duration。
- 两个 wheel 构建、隔离安装成功。仓库外 `python -I` 导出模型和联合报告，没有导入 TileLang、TVM、Torch、TileSight 后端或本项目 model 包。
- 新文件 Ruff 检查通过；`git diff --check` 通过。

全库 `pytest tests` 首轮为 1252 passed / 211 skipped / 20 failed。新 CLI 参数漏写用户指南导致其中 1 项失败，已补充并回归通过。其余 **19 项在基线 5d20415 的独立归档目录全部复现失败**，未通过本轮报告修改掩盖：

- catalog projector 引用闭合 1 项；
- 工作量合同消息、模拟事实对象缺字段 2 项；
- 已有异常字符串分支检查 1 项；
- 旧内存报告 fixture 的证据摘要及相关校验 10 项；
- 旧模型诊断合同 1 项；
- TileOps 扫描历史 manifest 摘要 1 项；
- vNext 非法表达式引用及历史 fixture 摘要 3 项。

根目录直接运行 `pytest` 还会收集 `tools/fixtures` 的 GPU 测例，本机缺 Torch 导致 7 个收集错误。因此上面的全库 CPU 合同结果限定为 `pytest tests`，不是全仓 GPU 测例通过。

旧重构测试要求 HTML/CSV 与旧版本逐字节相同；本轮有意改变报告形式，已改为保留冻结输入、验证数值对应、重复生成确定性、无模型导入，另加跨格式诊断一致性测试。没有改变旧模型预期 latency。

## 仍保留的边界

1. 周期资源服务压力和交叠是模型指标，不是 NCU 实测利用率，也不证明所有实际瓶颈。
2. 网格空槽规则不等于 achieved occupancy，不覆盖 CTA 内数据相关分歧的完整分析。
3. 缓存事务放大不覆盖 spill、bank conflict 或 lowering 新增的搬运。低命中率是阈值筛查，并不自动证明 kernel 实现错误。
4. 联合结果中的原缓存预测与回灌后的实际资源需求分开显示；没有重算缓存命中率就不能声称命中率已被修正。
5. 首轮未执行浏览器检查；下述追加验证检查了 HTML 截图。Perfetto UI 本身仍未进行浏览器交互验收，格式由官方 Trace Processor 导入验证。

## 追加：HTML 问题总览与 Perfetto 流水分工

根据用户确认的报告分工，`report.html` 现在是问题分析总览，Perfetto 专注流水、资源和依赖。没有修改模型、诊断阈值或采集配置。

- HTML 将六类问题按状态排列：触发项红色展开，缺失灰色折叠，未触发绿色折叠，中性与不适用分别标识。每类混合状态保留，不能把缺失覆盖成正常。
- 指标、判断依据及关联操作、假设与适用范围分别展开。顶部显示纯模型、NCU、联合时间与已验证比较记录；未比较不填零。
- 联合总览分别链接 NCU 诊断与重算模型诊断；实测结论不冒充模型判断。runtime 可独立导出 HTML，不依赖模型包。
- 模型 `analysis.json` 原样复用；runtime 新增 `analysis.json`，仅投影既有 questions，不另算规则。Perfetto 每条诊断单独轨道，零时刻不再互相遮挡，不更改执行事件。

追加验证：

1. 相关测试 123 passed、4 skipped、18 subtests passed。四个跳过项是需要显式开启的真实模型重跑，本轮展示修改使用已保存结果，不重复编译或采集。
2. GEMM、GQA、Sum、GELU 各生成模型、runtime、联合 HTML，另包含联合模型子报告；16 个 trace 全部通过官方 Trace Processor 导入，无错误统计。
3. 与上一版逐文件比较：原始模型 JSON、模型 analysis JSON、runtime report JSON 完全相同；阶段和资源区间、依赖事件完全相同。仅改变展示轨道和 HTML。
4. 使用本地 Edge headless 检查 GEMM 模型、联合总览截图；中文、红绿灰状态、时间摘要、折叠区域和入口正常显示。未声称已完成 Perfetto UI 交互检查。
5. 两个 wheel 重建并安装到独立目录；`python -I` 从 wheel 导出模型及联合报告成功，无 TileLang、TVM、Torch、TileSight 或模型实现导入。
6. 修改的展示模块 Ruff 与 `git diff --check` 通过。此前已复现的 19 项基线失败不属于本轮修改，没有再次重复运行整套全仓测试。

本地产物：`html-perfetto-reports-20260917/index.html` 是四个 example 的总入口。仍保留旧报告用于数值比对，没有覆盖旧文件。

## 第二版：主流水视图去除辅助空行

- GQA 的 152 条依赖端点轨道不再占据主分组。依赖端点和非工作量控制节点合并到独立辅助分组，合计 27 条轨道；同时间冲突仍分轨以保持端点身份。主分组有 73 条轨道（含工作、资源及报告说明）。
- 没有删除依赖边、控制节点或零耗时工作。除 pid/tid 展示分组外，四个 example 的所有阶段、资源、端点、依赖事件逐项相同；原始模型和诊断 JSON 完全相同。
- HTML 与 Perfetto 共用无周期入口提示；与已有周期结构但缺排程起点、整体分析失败分开处理。
- 89 项相关测试通过，5 项旧外部产物测试未配置而跳过。包含真实 GQA best/worst 的官方导入及依赖端点语义检查。16 份新 trace 全部通过官方导入；Sum HTML 已通过本地 Edge 截图检查。
- 新产物在 `html-perfetto-reports-20260917-r2/`，旧版保留。本轮不重新采集、不修改模型，不声称已得到 Sum 的阶段时间线。

## 提交前最终复查

- 扩大报告、runtime 身份、采集 driver、example、CLI 和文档相关测试范围：156 passed、9 skipped、18 subtests passed。9 项跳过为 4 项未开启 GPU 模型重跑和 5 项未配置旧外部产物检查；真实 GQA best/worst 导入已执行。
- 以最终源码重新构建两个 wheel，安装到新的独立目录。`python -I` 为四个 example 分别生成模型、runtime、联合报告，HTML 与 checkout 导出逐字节一致；没有导入模型实现、TileLang、TVM、Torch 或 TileSight。
- 新增报告模块与 example runner 的 Ruff 检查、暂存差异的空白检查通过。
- 发布范围限于报告、example 统一入口、相应测试及文档。历史研究文件、扫描 JSON 和其他未跟踪工具不随本次提交发布。
- 没有重跑全仓 GPU 采集，也没有把前述 19 项既有测试失败标记为解决。
