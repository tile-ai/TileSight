# R3 等价守卫 reaching-store：独立代码审阅

2026-09-21。最终结论：**等价 guard 子项限定 CODE PASS；未发现阻断，定向、真实保存事实、正式入口及共用四代表集成 gate 已闭合。** gate-up 恢复完整模型结果；down 的后续 native 访存范围阻断不在本次修复范围，不宣称两例均完整。

本次限定 `dependency_proofs.py` 的 `_guard_coverage`、`_reaching_store`、`_residue` 与 `tests/test_source_equivalent_guards.py`。同文件顶部 scalar 排除已另行审阅，不混入 guard 结论。未修改产品或测试、未调用 GPU/编译器、未重复六例集成或全套测试。

## 静态判断

- 原相同 control/condition/arm 子集路径保持；新路径逐个证明 store 的未匹配 guard 被 load 的同极性 guard 覆盖，不把整个控制出现位置合并，不把 guard 相等推广为 actor 顺序或 shared/global 分支互斥。
- 新路径逐节点验证 scalar bool/int8/16/32/64 与 uint 对应 dtype、拒绝 access leaf、unknown、所有 result call（包含 exact pure），限制 opcode 及 arity。literal 按实际类型、值、dtype 区分；变量使用合法 block/thread 轴身份或中央 external_scalar_id，不使用显示名。纯定义引用只在 value/reference dtype 相同后跟随，保留双方 definition 证据。
- 迭代式 DFS 与 query-local token 对紧凑 DAG 建立结构等价，不展开共享树；每个新检查节点消耗预算，循环/超限为未证明。部分失败查询缓存的都是已经验证完成的子节点；缓存不跨 semantic snapshot。相同 expression ID 不绕过新路径支持域。
- `_reaching_store` 仍检查 local/local_allocation、无 alias、读写类型、固定相同元素、无额外 predicate、访问归属、词法先后、相同 loop 上下文、其他 writer 顺序和完整效果。只替换候选处的 guard 子集检查；以 `is None` 区分失败和原快路径的空证据。
- 双方 control/predicate/axis/definition/输入表达式来源经 reaching-store 返回值进入 `_residue`，最后进入 AccessRelation.evidence_ids。未新增 residue 算法、没有执行 workload mutable solver，也未改变跨线程分区排序。

## 定向测试

审阅者独立运行 `python -m pytest tests/test_source_equivalent_guards.py -q`：**50 passed，1.10 秒**。完整读取测试：独立相同 guard、旧 control 快路径、不同边界/arm/axis、时间轴拒绝、中央输入身份、内层 float/vector 拒绝、True/1 区分、exact pure/effectful/opaque call 拒绝、相同表达式 ID 不绕过支持域、纯定义与重绑定、额外 load guard、共享 DAG 预算、reaching-store 前置条件、插入 writer/atomic/unknown effect、shared 不误排除、opcode 白名单、真实重叠与 snapshot 变化。

定义循环/缺引用的测试由已有公共索引先拒绝，不能误称新 guard 独自接收并修复 malformed semantic。另独立读取远端 `equivalent-guards-unit.txt`：四模块 **92 passed，1.71 秒**；没有重复运行该集合。

当前产品文件 SHA256 `0956c573d98459ff14a2b9d53c5f449bd66f7e75cfbc68b90ef0941b98b37272`；新增测试 SHA256 `ae1029b6cef685093c957480c3221a5a75c0012536a577976f23d5c4e8b31159`。最终闭合时须确认产品快照未变；文件同时包含独立 scalar 子项，hash 不代表将其重新归为 guard 修改。

## 真实保存事实核证

审阅者独立读取 `/home/ang.gao/r1-occurrence-20260921-fRF8zO/equivalent-guards-before.json`、`equivalent-guards-after.json`、`equivalent-guards-summary.json` 及两个查询/比较脚本，并另行逐字段比较原始 JSON，而非仅接受 summary 布尔结果。

两例均从 unknown/unaligned_or_unknown_coordinates 变为 disjoint/integer_residue_rectangles，comparison_scope 仍为 same_cta_unaligned_iterations，left_covers_right 为 false。最终证据包含两条 store/load 链及 control:0022/0025/0046/0049、axis:0000、各 predicate/definition。

| 冻结输入 | bundle SHA256 | 前后依赖 |
| --- | --- | --- |
| shared-expert-dense-down | `2619db4453bd767557797e901012aaea0f24401e5cb4b4f7a9164cd10915f2ae` | 76 条，完整列表精确相同 |
| shared-expert-dense-gate-up | `54c41dfbd48464662ad4e7160d4f009009d8134f63dc8523a8ea83228e44cee8` | 76 条，完整列表精确相同 |

各自 semantic SHA、operations/accesses/expressions/loops/axes/controls 数量、consumed_internal_evidence_ids/unresolved_evidence_ids 全部不变。前者计数与后者相同，均为 72/104/445/12/39/63。每例只删除原 `buffer:0002/action:0047/action:0071` 单个 hazard 的诊断；没有删改已有正式依赖。

已读取序列化探针：对 bundle 执行 encode → json.dumps/loads → decode，然后重新查询 AccessRelation，以完整 dataclass 相等断言覆盖 relation、reason、scope 和 evidence_ids。两例均通过，不只是比较关系标签。

本地、上述 R1 证据 checkout 与 `/home/ang.gao/r3-dependency-20260921-gm3eBN` 集成 checkout 的产品文件 SHA256 均为 `0956c573d98459ff14a2b9d53c5f449bd66f7e75cfbc68b90ef0941b98b37272`。

## 正式入口与共用集成 gate：已闭合

独立读取 R3 隔离 checkout 的 `r3-integration/results.json`、两目标完整 result、`r3-representative-comparison.json` 及比较脚本。脚本显式列出四个固定 case，不是静默过滤成功项。测试合流 XML `r3-integration-unit.xml` 为 **124 tests、0 errors、0 failures、0 skipped，5.155 秒**；主 session 本地为 123 passed / 1 skipped，未冒充跳过通过。

正式 shared-expert：

- gate-up：`complete / tilesight_native`，模型 kernel_body_seconds 为 `5.064383924932942e-06`；135 phases / 76 dependencies，partial compute/access 均为 0，process 51.994283 秒。
- down：assessment complete、135 phases / 76 dependencies、partial compute/access 均为 0，但 `unsupported / tilesight_native`，latency 为 null。后续原因包含 `cta_memory_unknown_or_out_of_bounds_buffer_extent:access:0067`，process 20.195121 秒。没有为该 128 列 buffer / 256 列 store tile 的后续边界放松检查。

四代表以 R1 的 `r1-fixed-representatives` 为 baseline，对比 R3 的 `r3-integration`。审阅者另外只读加载原始 gzip JSON，递归比较完整 profile 所有叶子，并逐份直接比较五个 IR；不只接受比较报告布尔值。

| 用例 | phase/dependency（不变） | 模型 latency 秒（精确不变） | profile 变化叶子 |
| --- | --- | --- | --- |
| GELU | 3/2 | `7.123139047619047e-05` | 38 |
| GEMM | 23/6 | `0.0023560859203220186` | 175 |
| GQA | 163/521 | `0.0008560179174004867` | 627 |
| Sum | 5/4 | `3.6049199999999994e-05` | 17 |

四例均 complete，source/middle/normalized/host/device 五份 IR 精确一致。profile 变化仅限 capture 耗时、既有 stable_id、派生 digest、operation_signature、schedule_id；该集合外变化均为 0，未出现工作量、依赖、驻留或时序数值变化。不声称 bundle/native/profile 文件逐字相同；既有跨进程身份不确定性仍按之前限定范围单列。GQA process 为 187.783381 秒。

六例 `gpu_execution=false`；本组是模型结果而非 GPU 实测。没有要求新增全套重跑或重跑上述六例。scalar 子项的共用四代表 gate 同时关闭，但其 FP8 后续 values_work 失败、down 后续范围问题、MLA 等剩余问题均未据此获准修复。
