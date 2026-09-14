# Stage 4 source-pipeline Perfetto 验证

状态：独立最终 REVIEW PASS，真实导入及最终安装包验证完成，无剩余必要代码修订。

基线 `6fc4e0a`，官方 TileSight `48e4158459bee5df830ae4ab7dda541edaa3dc4d`。设计已独立审阅通过，见[设计及实施期量化说明](../design/perfetto-source-schedule-export-20260914-cn.md)。本轮只增加排程事实的结构化出口、报告消费和验证，不改变成本、同步、流水、finite/grid 求解器，不新增 joint envelope/HTML/CLI 入口。

## 正式 GQA 重放与来源

183 独立目录：`/home/ang.gao/perfetto-source-stage4-20260914-lqYNGdQ1`。复用 Stage 2 `run-04/case-01` 的原 entry 与 observation，在 Stage 3 最终代码加本次 exporter 的快照上执行现有 `run_joint`，没有重新采 NCU 或执行 kernel。`load_profile` 包装只捕获正式 `SourceTileSightProfile.payload()`，返回原对象继续运行，不替换模型结果。

本地证据目录：`C:/Users/AG/新建文件夹/stage4-perfetto-source-20260914`。

- `source.tar`：实际模型运行源码快照，SHA-256 `f7a1548d41c42d410bc8b8669409caf8cd60b964eb99b056b03f09b0af3588a4`。
- `gqa.formal-before-provenance-refresh.profile.json`：正式入口原样结果，SHA-256 `89c400178c08508c183d896c62bdc06630b32cddce3a34e47a7fe7da82926e93`，保留未改。
- `gqa.profile.json`：原样结果仅追加最终 review 的 `timing_source`、纠正非 owner 的 `timing_source_path=null`，同步 native schedule digest 后用于最终消费，SHA-256 `167773b31ad8c24b4ddaa932c63e06bd6751f9a8a59a8ac3127a9a515266ee60`。这一步是明确的离线出处元数据修订，不冒称又执行了一次正式入口；没有改任何节点 ID、Timing、start、II、依赖、native 秒数。
- `gqa-best.trace.json` / `gqa-worst.trace.json`：最终报告代码生成的可导入产物。
- `joint.replay.json`：同一次新联合模型结果；报告 API 未直接接受这个 envelope。
- `final-export-summary.json`：原样/最终 profile、模型快照、最终三个产品源码文件的 hash，以及图数量。

最终重新核对的 SHA-256：`gqa-best.trace.json` 为 `8f8021f0b4863e3911ef6051275b43eb77cfc20c0044ad4648977230b7f04300`；`gqa-worst.trace.json` 为 `211389d831c91531e1c251990478fc49f4e755784a94b85b44896fc3e95199b4`；`final-export-summary.json` 为 `92b4dea6c9876bedd03875d68d260fcc866815bfb9591551ad2f7f181316c3c0`；`replay-validation-summary.json` 为 `1289a2c54ed616b15c22c1a6d687392dee319e8b8b376e4175a71348b2defea2`。

联合模型总秒数与旧 Stage 3 replay 完全一致：baseline `0.0005026986365502127 s`、joint `0.0005039122450138402 s`。两分支的 native `periodic_best_order`、`periodic_worst_order`、全部 `phase_timings` 均逐字段全等。原脚本要求全部 pipeline 字段全等的强断言暴露了 proof identity 差异，已保留失败和 `replay-differences.json`；不把整份 payload 声称为字节一致，详见下面的差异核查。

## 图的数量与语义

GQA 每周期 132 节点：56 workload owners，其中 16 个 latency 为零；另有 76 无工作端点。节点仅对应 48 个不同 source phase，不能按 source phase 合并。每周期 68 资源预留、168 source 依赖（112 start、56 done；159 条 distance=0，9 条 distance=1）。

| 4 个 combined periods | best | worst |
| --- | --- | --- |
| 所有节点 occurrence | 528 | 528 |
| workload occurrence（含零时 owner） | 224 | 224 |
| 无工作端点 occurrence | 304 | 304 |
| resource slices | 272 | 272 |
| dependency flows | 663 | 663 |
| 辅助 start/done 锚点 | 747 | 747 |
| 窗后省略 flow | 9 | 9 |
| 与 native 所选候选一致 | true | false |

combined II 均为 `1.9297522841018454e-6 s`，每周期两个逻辑迭代；没有误用减半的 logical II。展示对应 verified windows 2..5 的局部重复示意，没有 finite 启动时刻、CTA/grid 或 kernel 总量的位置。finite-only 输出仍明确 unavailable；旧 loop 选择和输出行为兼容。

## 合同与官方解析器

最终测试命令（环境路径均为既有本地资源）：

```powershell
$env:PYTHONPATH='src;C:/Users/AG/AppData/Local/Temp/tilesight-perfetto-validation-2f1a_szt/sdk'
$env:TILESIGHT_SOURCE_ROOT='C:/Users/AG/新建文件夹/TileSight_author'
$env:TILESIGHT_PERFETTO_EVIDENCE='C:/Users/AG/新建文件夹/tilesight-scan-101-20260911/incomplete-diagnosis/shuffle-r1-evidence/replay-r1'
$env:TILESIGHT_PERFETTO_SOURCE_PROFILE='C:/Users/AG/新建文件夹/stage4-perfetto-source-20260914/gqa.profile.json'
python -m pytest tests/test_report_source_schedule.py tests/test_report_perfetto.py tests/test_report_perfetto_import.py tests/test_source_pipeline_finite_costs.py tests/test_source_pipeline_cost_entry.py tests/test_source_pipeline_quantity_context.py -q
```

结果：**68 passed，无 skip**。其中使用 Perfetto SDK 0.58.2 和既有 Windows Trace Processor 57.2，验证旧真实 GEMM best/worst、旧 GQA/Sum/GELU 的 metadata-only 兼容、新正式 GQA best/worst，以及 source start/done、有符号距离、零时 owner、半 ns 碰撞等合同。

真实图中全部 528 phase 与 272 resource 的导入时间逐项核对：导入整数 ns 必须精确等于声明的 display coordinates；相对原模型 start 误差不超过 0.501 ns，duration 误差不超过 1 ns。663 flows 的 source/target 节点、重复索引、start/done 类型和实际时间均由导入 SQL 检查。解析器无非 info 错误统计。

初次真实图发现 `periodic:0048` 的 `0.00037948925274577185 us` duration 被导入成 5 ns，独立轨道 depth=0 排除了叠加问题。修复只在新路径量化显示 start/end 到整数 ns；原始模型值完整留在 args，端点与 slice 完成边界一致。长小数及半 ns 反例加入回归，未放宽原时间断言。该实际失败不能由此前纯 JSON 数值检查替代。

初次 pytest 临时目录会由 pytest 自行轮换，持久失败证据保留在未改写的旧 wheel 输出 `wheel-export/best.trace.json`（SHA-256 `edf2e1ac3f0508eda71581d3f3b3ce8f051682a811c8c54d5848b0f3e4c8f700`），`preserved-import-failure.json` 再次记录该真实文件导入为 5 ns / depth 0 的结果。旧 wheel 存在 `stage3-finite-pipeline-20260914/perfetto-wheel`，不会被最终 wheel 覆盖。

JSON round-trip、确定性、malformed shape/unknown schema、成本/排程/witness identity、不支持/缺失数据、finite 无 II、两来源歧义、候选名称和 native 选择交换均覆盖。独立 `python -I` 检查报告不导入 model、TileSight、TileLang、TVM 或 Torch。

## proof identity 差异核查

旧 Stage 3 artifact 与本次重新构造的 source facts 的差异路径保存在 `replay-differences.json`：baseline 258 项、joint 276 项，仅 operation signature 和派生 digest。两个分支各有 248 个 `ordered_async_relations[*].operation_signature` 不同；另有 semantic/projection/context/consumption 等摘要，joint 另含 occurrence-proof 摘要。原始 `best/worst_periodic_witness`、资源 Timing 和 native 输出数值未改变。

签名原定义为 `digest((operation, call, operands, semantic.annotations))`；当前与旧快照的 `ordered_async.py` 源码逐字节一致。分别对旧、新源码执行前端-only `prepare_manifest`，捕获的 7 个 annotation 的差异仅为 `stable_id`，没有 annotation 顺序、key、literal、target/value 引用或 source 详情差异。12 个 WGMMA contract 的 operation/call/operand 逐叶差异也仅为 `stable_id`，以及消费这些 identity 后的 signature；数值、形状、类型、access 描述均相同。证据为 `old-semantic.json`、`new-semantic.json`、`semantic-difference-summary.json`。

例如 annotation:0000 的 stable_id 从 `vnext.annotation:17ecadbd6d08f04a` 变为 `vnext.annotation:4b9b52348595fd2d`；operation:0014 的 contract 仅 8 个 stable_id 叶字段及 signature 改变。这两次前端探针复现的是既有 stable identity 重建边界，不是复原旧已结束模型进程的内存对象；不声称其 signature 字节等于历史 artifact。当前 `_stable_id` 消费 occurrence/parent 的结构指纹，本文停在已定位的 identity 叶字段，不进一步修改该既有算法或推测具体 IR 对象顺序成因。

`replay-validation-summary.json` 另逐字段确认：两分支完整 best/worst witness、官方 operation cost、所有 timing instances、finite instances/edges、periodic nodes/edges/mapping、finite makespan/anchors/orders/计数、native orders/phase_timings 全等；全部剩余差异均为上述 proof identity 字段。身份差异被保留并披露，既不篡改新 digest 对齐旧值，也不以整包 hash 相等替代数字与结构核对。

## 交付边界

root 独立完成纳秒显示修复后的 wheel 安装和隔离导出：最终 wheel SHA-256 `b694a7ddf4b37d0be2ac55db7d21dcb457b659859aeadd1ee5e808ac47848f0c`，目录 `stage4-perfetto-source-20260914/wheel-final` / `installed-final`。317 个安装 Python 文件与最终源码逐字节一致。`python -I` 从仓库外导出同一真实 profile best/worst，数量、JSON round-trip、确定性和无模型/GPU imports 全部通过，摘要为 `wheel-final-export/summary.json`。独立 review 还实际导入两个最终 trace，确认没有 depth 嵌套、663 条 flow 端点和全部时间误差检查通过。

未进行浏览器 UI 目视检查；官方 Trace Processor 的真实导入是格式和端点绑定证据。修复前的 wheel 和失败数据保留，不能替代最终验证。提交、push 和全仓扫描由 root 处理。
