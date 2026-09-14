# NCU runtime 独立报告与联合模型验证

本页记录首轮历史验证。随后复核发现报告缺数值规则、无命中反馈、比较永久隐藏及CSV吞残行，
已另行修订；当前能力/审阅结论以[四项补充验证](ncu-runtime-amendment-20260914-cn.md)为准。
不能把本页前次PASS或六问题表头理解为上述能力当时已完成。

2026-09-14。基线 `474b45b1c8c027c8d722ebcc00cb7722a6d95fed`；独立分支
`feat/ncu-runtime-joint-20260914`。主工作树未提交修改、Perfetto分支均未修改或合并。
设计与实现分别经独立 session 审阅通过，见 [设计审阅](../design/ncu-runtime-joint-review-20260914-cn.md)
和 [实现审阅](ncu-runtime-joint-code-review-20260914-cn.md)。

## 结果

NCU采集/离线导入/六问题报告可独立安装运行。真实H200 GELU完成观测→A/B选择→正式
TileSight成本和native重算→联合JSON/HTML/CSV。本次没有新的CUPTI v1执行器，也没有
真实Phase时间线、实际重叠或逐CTA时间；这些项目显示证据不足，不宣称协议全部验收完成。

|验证|实际结果|
|---|---|
|runtime-only wheel隔离安装|根模型包不可导入；历史真实Sum CSV导入和报告成功；真实GELU联合结果也可在无模型包环境离线渲染|
|joint wheel隔离安装|两wheel从仓库外导入，Windows独立venv与183专属venv均使用site-packages|
|最终现场测试|65 passed、18 subtests passed；官方依赖完整，无skip|
|真实NCU导入|NCU2026.1.1 raw CSV，67项supported、1项missing，无invalid；缺失不填0|
|A实际采用|GELU NCU物理理论12 CTA/SM，官方实际提交/effective=12，resource_bound非构造性驻留调度|
|B实际采用|DRAM和L2读写4个集合均总量守恒；native实际消费memory projection的digest吻合结果|
|独立报告|六问题、单位/分母、tile/source索引、missing状态、原始来源均保留|
|联合误差|三时间并列；环境不匹配，不生成相对误差结论|

## 现场和证据

183 SSH配置既有 alias `tileops-dev`；专属目录
`/home/ang.gao/ncu-runtime-20260914-Bdlrmt2D`。只使用任务相关既有key，不更改驱动/权限/锁频。
现场 `RmProfilingAdminOnly=0`，没有遇到计数器权限阻塞。
GPU0 `GPU-a4b256c9-c56a-0ef5-19fa-482196cc3274`，NVIDIA H200、132SM，设备报告
SM1500/memory3201 MHz，驱动595.71.05，TileLang0.1.12。NCU2026.1.1.0。
官方TileSight干净checkout pin `48e4158459bee5df830ae4ab7dda541edaa3dc4d`。

GELU：67108864 BF16元素（8192×8192等规模）、threads128、每线程16元素、grid32768。
同源静态PrimFunc driver，零初始化显式buffer，预热5次，ProfilerStart/Stop范围内一次
`main_kernel`；application replay、cache none、clock none。未做数值正确性测试，
driver只证明源身份/配置和采集对象；不把这一点冒充数值验证。

|时间|微秒|用途|
|---|---:|---|
|纯模型|71.2313904762|原正式source/native结果|
|联合模型|71.2349229167|观测需求与资源条件进入同一正式模型后的结果|
|NCU kernel duration|83.648|仅对照，不进入成本|

NCU观测SM频率1.49187160192GHz，官方builtin配置1.73GHz；官方也没有暴露匹配的
cache/replay基准采集元数据。因此报告明确not_compared，频率不用于缩放官方能力。
GELU无合法periodic循环，II为not_applicable，不捏造II或Phase时间戳。

|采用集合|原预测总量/B|观测采用总量/B|
|---|---:|---:|
|DRAM/read/all|134217728|134238464|
|DRAM/write/all|134217728|134210304|
|L2/read/all|134217728|201589344|
|L2/write/all|134217728|201107232|

每组按同层级/方向源需求权重分配并除以完整发生次数32768；保存原sector计数、32B转换、
原bytes、采用bytes、Phase/access集合。local读写和atomic明确为0，未把spill指派给Phase。
cache hit分母不一致时不生成比率；普通L1/TEX不替换L1.5或TMA。

本地证据根：`C:/Users/AG/新建文件夹/tilesight-runtime-evidence-20260914/`，包括：

- `gelu-capture-r2/capture.ncu-rep`、`capture.csv`、request、日志及driver receipt；
- `gelu-observation-final.json`、`gelu-joint-verified.json`；
- `gelu-report-verified/report.html`、同源report.json、metrics/questions/tile_operations/memory_allocations CSV；
- `historical-sum-report/report.html`（2026-09-11真实Sum，仅离线导入，源身份不用于当前联合）；
- 两wheel和两个本地隔离安装环境。大artifacts不提交仓库。

NCU报告sha256：`902ac76337e5c3e07477d11bee00b807908edad62b8540e98a112ccf5db4ff1c`。
根wheel sha256：`c66ab60c3cbb43c1062fa42c2089675aa32e172416a94f1e4c07a6a168493218`。
runtime wheel sha256：`da759d8b1a0e55eb891e21fb14286618b00cd3bf8b7fb61768d8cabfc609353d`。

## 重现

安装及prepare/capture/import/joint/report命令见 [runtime README](../../runtime/README.md)。
本次远端新采集为 `gelu-capture-r2`；最终解析使用同一原始CSV，按NCU raw别名完善单位后
重导入，未重写原始采集值：

```sh
venv/bin/tilesight-tilelang-runtime import --csv gelu-capture-r2/capture.csv --request gelu-capture-r2/request.json --provenance gelu-capture-r2/observation.json --output gelu-observation-final.json
venv/bin/tilesight-tilelang-runtime joint --entry gelu-entry.json --observation gelu-observation-final.json --output gelu-joint-verified.json
venv/bin/tilesight-tilelang-runtime report --observation gelu-observation-final.json --joint gelu-joint-verified.json --output gelu-report-verified
```

输出已存在会拒绝覆盖；重现请使用新的输出名。

```sh
TILESIGHT_SOURCE_ROOT=/absolute/clean/TileSight venv/bin/python -m pytest tests/test_ncu_runtime.py tests/test_refactor_runtime_contracts.py tests/test_source_pipeline_cost_entry.py tests/test_source_synchronization.py tests/test_source_residency_grid.py -q
```

## 已知边界和本次覆盖

新真实采集与联合gate覆盖GELU；Sum使用已有真实NCU报告验证离线导入。GEMM/GQA/Sum
没有在本次新采集，不能由GELU gate推广为四case现场全部通过。代表source矩阵另记录原
正式模型和prepare身份一致性；它不代替NCU采集。

最终wheel的代表source矩阵四项均 native complete，且prepare与重新建模的稳定身份完全
一致（所有shape均8192或8192×8192等规模）：

|case|纯模型kernel/µs|prepare身份匹配|本次NCU范围|
|---|---:|---|---|
|GEMM|2671.7558313185|是|未新采集|
|GQA|502.6986365502|是|未新采集|
|Sum|36.6214095238|是|历史真实报告离线导入|
|GELU|71.2313904762|是|新采集及正式联合通过|

脚本和机器可读结果保存于证据目录 `validate_source_matrix.py` / `source-matrix.json`。

非单例cluster、改变grid/block但未重新提取的配置、persistent专项路径、异质上下文、
未知外部发生倍数、路径/单位不匹配、缺少权重均显式不采用。整体状态维度分开：
NCU partial可与计算路径完整且至少一个A/B正式采用的joint complete同时存在。
原CUPTI v1占位仍是not_run；历史文档中的全kernel时间比例折算Phase方案不是当前实现。
Perfetto接入点为v2 report JSON，本次没有合并或修改其独立工作树。
