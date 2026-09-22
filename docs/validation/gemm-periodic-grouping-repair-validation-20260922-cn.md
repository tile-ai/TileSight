# GEMM 周期归属修复：实施与待代码审阅交接

日期：2026-09-22。状态：**DESIGN PASS；实现和本轮定向验证完成；CODE REVIEW PENDING，尚未合入**。

独立目录 `tilesight-gemm-diagnosis-20260922`；分支 `feat/gemm-periodic-grouping-20260922`；基线 `e4f60976be09d8d7bc50c31002b8f8c889af6fa8` 加未提交补丁。官方 TileSight `7dd2179f0e8f89039cd1296b184750cde759fa5d`。没有 commit/push，没有修改主会话工作区或吸纳其 bd19a9e/cc51c9f 增量。

前置文档：`gemm-overestimate-diagnosis-20260922-cn.md`、`gemm-periodic-grouping-repair-plan-20260922-cn.md`（以 R1 收窄修订为准）、`gemm-periodic-grouping-design-review-20260922-cn.md`。

## 1. 实际实现边界

- `partition.py`：selector candidate 优先使用绑定 axis identity；只有明确 extractor-v1 旧格式允许词法唯一的名字兼容。quantity preparation 的 `workload_value_schema` 不是变量绑定格式升级，不能拿它误拒绝旧捕获。state 必须有唯一到达初始化、全部写入中仅一次无条件尾部 unit-step 更新；不接受隐藏的第二次写入、片段间更新、非直接 state modulo 或非线性递推。
- 新 `periodic_grouping.py`：每个真实 actor/semantic-loop 汇总有序成员，保留所有 proof；失败成员以 loop/control/reason 留在 rejection，不能过滤失败后拿剩余成员 complete。未知 candidate identity 的 modulo/domain 形状只能作为保守拒绝证据，不能作为成功绑定。联合候选仅支持既有同 control 的两个 producer/consumer actor、每方一个 loop、相同初始轮次/单位递推/slot family；不是按 trip_count/stages 合并。
- `periodic_projector.py`：按 loop group 只生成一次归属、汇总全部 evidence；GEMM 的 4+5 proof 保持完整，不再误作9个循环。不删除或移动 operation/control/state，也不复制 Work。
- 新 `selector_authorization.py`：复用完整 finite synchronization → event phases → coverage → data-version proof，检查实际完整有限范围内的发布同轮、复用距离 stages、bootstrap、槽坐标、shared read versions 及静态 RAW/token 对应；不靠 sync.complete 单独授权。失败为明确 unsupported，不回退两循环静默串行。
- 内部后端 `model/backends/tilesight/{periodic,native}.py`：仅加入该授权门；native 即使收到外带 periodic projection 仍按当前 source/参数/shape/scalar 上下文检查。没有改任何成本/缓存/grid/residency/组合公式。

没有改 `actor_execution.py`、`synchronization.py`、通用 `periodic_pipeline.py`、S2 访问集合、public API/CLI、manifest、auto fallback 或 kernel。if/else 与 sibling 的分类差异已审计但本轮未统一；不支持新的 sibling 联合/多 loop actor/任意轮次偏移。包含 blockIdx 条件的 selector 联合仍保守拒绝，没有扩展“全 CTA 一致 guard”能力。

## 2. 真实 CPU 正式入口结果

隔离远端：`/home/ang.gao/gemm-grouping-repair-20260922-UfGB81`，由冻结基线归档建立 `checkout` 后叠加独立修复。Python `/home/ang.gao/tilesight-source-venv-final-gvyoKK/bin/python`，TileSight `/home/ang.gao/tilesight-preview-20260920-r29R3c/upstream`。环境 `CUDA_VISIBLE_DEVICES=''`、`V2P_NUM_SMS=132`、`TILELANG_DISABLE_CACHE=1`、`PYTHONDONTWRITEBYTECODE=1`；`JITImpl.compile` 显式禁止。使用原 `examples/configs` 和 `prepare_source_file`→`profile_prepared_source`，无 mock、无 NVCC、无 GPU/NCU/CUPTI。

| 原例 | status | kernel body (µs) | 耗时 |
| --- | --- | ---: | ---: |
| GEMM 8192³、128×128×64、3 stages、256 threads | complete | 2671.962441143505 | 初版41.74s；严格状态检查后复验41.36s |
| GQA D64，原配置 | complete | 516.8973663419235 | 193.40s |
| GELU bf16 67108864 | complete | 71.23139047619047 | 3.45s |
| Sum 8192×8192、block_m2、128 threads | complete | 36.62140952380952 | 1.06s |

GQA 比较的是当前 middle 基线516.897366，不是旧 high 的502.698637；没有把固定 suite Sum 或5-stage GEMM混入。GEMM 新增高估630.464653 µs消失，恢复同新版 TileSight 的旧高层数值；剩余比9/17 NCU2404.832 µs高267.130441 µs没有被此次修复解释或消除。

初版四例产物与最终 GEMM 复验分开保存。最终拒绝成员识别补丁只补“绑定缺失不可静默忽略”的负路径；保存的真实 GQA/GELU/Sum bundle 在最终代码下均为0个 selector group、0 rejection，所以没有重跑耗时193秒的GQA。最终 GEMM保存9份完整proof、2个actor、1个periodic region。所有 snapshot/小幅补丁时序保留，不声称每次改一个拒绝分支都重新跑了四例。

## 3. 可机器核对的结构断言

`../gemm-diagnosis-artifacts-20260922/summarize_repair.py` 对未修复与真实修复 GEMM 产物执行了以下断言，全部通过：

- semantic facts 除 fresh capture 的 stable_id 外完全相同；
- `Work.interpreted_operations` 和 `Work.phases` 完全相同；
- resolved dependencies 与 pipeline_buffers 完全相同；
- 全部 periodic phase Timing/resource service 完全相同；
- 一个联合 annotation，两个真实 semantic loops；
- 官方 periodic 输出保留 A/B→MMA 两个 token，capacity均为3；best II为642.1829132939952ns。

这排除了通过删除操作、改Work/Timing或调参取得数值的情况。代码审阅仍须核查静态投影与有限证据的覆盖边界，不能仅凭上述 latency 相等给CODE PASS。

## 4. 测试结果与失败记录

| 批次 | 实际结果 | 说明 |
| --- | --- | --- |
| 初次从仓库根收集 pytest | 7 collection errors、4 skip | 误包含tools/fixtures硬件采集夹具，本机无torch；没有执行产品套件，原始日志保留 |
| 产品 `pytest tests` 全套快照 | 1629 passed、1 failed、289 skipped、281 subtests；381.33s | 唯一失败为旧extractor-v1经quantity preparation后失去selector，导致Work倍数变化；随后修复legacy provenance判定，不改expected |
| 最终聚焦集合 | 75 passed、3 skipped；21.92s | 新归属/授权、既有source binding、runtime selector occurrence、sibling/nested actor、workload values；包含全套唯一失败项复验 |
| 最末定向集合 | 23 passed；14.25s | 补齐绑定缺失拒绝路径及Work兼容回归后；无fail/error |

完整套件没有在最后小补丁后全部重跑，不把“已修复并定向复验”写成最终全套零失败。289 skip主要反映本地依赖/opt-in边界，详见JUnit；四个真实CPU examples由上节单独完成。

正/反例覆盖：单guard与多个等价guard的完整成员/操作/访问/倍数owner等价；不同比较谓词不得被丢弃；片段间状态更新；未列入carry的额外写入；相同slot总计数但不同初始轮次；轴显示名改动；新版绑定缺失不得退回名称；同trip/stages却无shared交换不联合；有限sync/data incomplete、错slot/bootstrap、错发布/复用轮次、缺RAW/token、错read版本；两个后端入口含native外带旧projection的拒绝。

授权门单元测试明确 stub 前置finite证明链，只用于隔离检查门消费的证据字段和失败分支，不冒充真实同步/数据验证。真实无mock证明链由四例中的GEMM正式profile运行。

另有一个测试夹具元数据修正：`test_runtime_periodic_branch_occurrences._case` 原先声明canonical但只补thread变量绑定，现在按唯一词法归属补齐所有axis引用，保留操作/条件/expected；独立设计reviewer明确认可。

## 5. 待独立代码审阅的交接

产品6文件：`partition.py`、`periodic_projector.py`、新增 `periodic_grouping.py`/`selector_authorization.py`、内部后端 `periodic.py`/`native.py`。测试3文件：新增 `test_selector_periodic_grouping.py`/`test_selector_authorization.py`，以及既有runtime occurrence fixture。

仓外证据根 `../gemm-diagnosis-artifacts-20260922/`：

- `repair/repair-summary.json`：冻结基线、分支、逐文件SHA256与补丁集合digest、实际四例和JUnit汇总、结构断言。
- `repair/tracked.patch`：tracked文件diff；新增产品/测试文件仍在独立clone且纳入sha清单/源码归档，不能只拿此patch遗漏新文件。
- `repair/current-*`：初版GEMM；`repair/final-gemm/current-*`：严格state/identity修订后的GEMM复验；`repair/example-{gqa,gelu,sum}/`：原三例model、bundle、Work；`repair/other-examples-summary.json`。
- `repair-local-{full,tests}.{log,xml}`：收集错误和产品全套真实失败记录；`repair-final-focused.{log,xml}`、`repair-last-directed.{log,xml}`：后续通过的修复回归。

接下来仅请求独立CODE REVIEW；如有finding按项修复并复验，由主session决定局部合入与最终集成全套。没有将未经CODE PASS的组件移入主分支。

产品/测试9文件集合digest：`edaf1d38be43f57b5a026fda146f3ec8407509892158f1ddedbbc46183b0bad3`。
`repair/review-source-files.tar.gz` SHA256：`de7d2562cac8d311077cfb8c2e48db1c6d765849961186101c6bd292d71fa4a8`。
