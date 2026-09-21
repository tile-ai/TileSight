# R3 等价守卫：实施与定向验证

日期：2026-09-21。依据已通过限定 DESIGN PASS 的 `middle-device-r3-equivalent-guards-plan-20260921-cn.md`。本记录只覆盖等价守卫子项；同文件顶部 scalar_state 排除资格由主 session 独立实施、审阅。

## 实施边界

`dependency_proofs.py` 新增查询局部 `_guard_coverage`，保留原 control/expression/arm 子集快路径；仅对不同守卫事实使用有类型、绑定身份明确的 call-free 标量 int/bool 原生运算白名单结构比较。拒绝所有 result_calls（含 exact pure）、load、未知表达式、非白名单运算、浮点/向量、未绑定变量及循环定义。紧凑 DAG 查询预算默认 1024，超限返回未证明，不展开共享树，不跨 snapshot 缓存。

仅在 `_reaching_store` 候选处调用；原 private local、唯一存储无别名、同固定元素、无谓词 load/store、词法顺序、同 loop 上下文、其他 writers/atomic/未知效果检查均保持。新证据经 `_residue` 进入最终 AccessRelation，不产生跨 actor 顺序或 shared/global 普遍分支排除。`scalar_state` 仍不因此获得 reaching-store 资格。

产品冻结 SHA256（此完整文件包括主 session 独立 scalar 修改）：

- `src/tilesight_for_tilelang/model/graph/dependency_proofs.py`：`0956c573d98459ff14a2b9d53c5f449bd66f7e75cfbc68b90ef0941b98b37272`
- `tests/test_source_equivalent_guards.py`：`ae1029b6cef685093c957480c3221a5a75c0012536a577976f23d5c4e8b31159`

## 单元验证

新增测试文件覆盖等价/不等价守卫、双方证据、输入/axis 身份、内部 dtype、bool/int literal 区分、pure call 拒绝、Bind 追溯及重绑定、无效定义引用、共享 DAG 预算、旧快路径、额外 load 限制，以及 alias/循环/顺序/插入 writer/atomic/未知效果/重叠几何等反例。

本地及远端执行四模块：

```text
python -m pytest -q tests/test_source_equivalent_guards.py tests/test_source_dependency_closure.py tests/test_access_relations.py tests/test_semantic_order.py --disable-warnings --maxfail=3
```

本地 **92 passed，2.17s**；183 远端 **92 passed，1.71s**。远端 Python 为 `/home/ang.gao/tilesight-source-venv-final-gvyoKK/bin/python`，环境 `PYTHONPATH=src:.:runtime/src CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1`。`git diff --check` 无错误（只有既有 CRLF 提示）。最初远端一项 scalar_state 旧断言失败，同步主 session 已更新的 `test_source_dependency_closure.py` 后通过；未据此修改 guard 产品逻辑。

## 两份真实保存 bundle 的前后证明

只读取 R1 保存 bundle，未调用编译器/GPU/latency。远端根目录：`tileops-dev:/home/ang.gao/r1-occurrence-20260921-fRF8zO/`。

原始证据文件：

- `equivalent-guards-before.json`：旧实现查询，基线 proof 文件 SHA256 `4f7cf97aa41e64d4904d3025c205c0cc667c22e3fa61d4fb45aa1f258c49c4ba`。
- `equivalent-guards-after.json`：新实现查询及 encode → JSON → decode 后完整关系相等断言。
- `equivalent-guards-summary.json`：before/after 逐字段比较的断言结果，含完整前后关系与证据。
- `equivalent-guards-unit.txt`：远端 92 项原始测试日志。
- `snapshot_equivalent_guard_proofs.py`、`compare_equivalent_guard_proofs.py`：只读复现脚本。

输入为 `r1-semantic-replay/<case>/bundle.json.gz`。两例均为 access:0067/access:0103：

| case | 旧关系 | 新关系 | dependencies |
| --- | --- | --- | --- |
| shared-expert-dense-down | unknown / unaligned_or_unknown_coordinates | disjoint / integer_residue_rectangles | 76 条，全部字段精确不变 |
| shared-expert-dense-gate-up | unknown / unaligned_or_unknown_coordinates | disjoint / integer_residue_rectangles | 76 条，全部字段精确不变 |

仅移除 `VNEXT_ACCESS_ORDER_UNRESOLVED` 中 `buffer:0002/action:0047/action:0071` 单项 hazard。consumed_internal_evidence_ids、unresolved_evidence_ids 精确不变；两例各自原始 bundle hash、semantic 编码 hash 均不变。事实计数均保持 operations 72、accesses 104、expressions 445、loops 12、axes 39、controls 63。此处不声称仅凭计数验证所有事实：原始 semantic 编码 hash 相同另行锁定事实内容。

新守卫证据包含 control:0022/control:0025 及 control:0046/control:0049 两组双方谓词、内部表达式及 axis:0000；最终关系还保留原访问、definition 和 reaching-store 证据。完整 AccessRelation dataclass（包括 evidence_ids、比较范围及覆盖标志）在 encode_analysis_plan_bundle → JSON dumps/loads → decode_analysis_plan_bundle 后相等，非仅比较关系标签。

输入 SHA256：down `2619db4453bd767557797e901012aaea0f24401e5cb4b4f7a9164cd10915f2ae`；gate-up `54c41dfbd48464662ad4e7160d4f009009d8134f63dc8523a8ea83228e44cee8`。

## 未扩展范围与主 session 后续 gate

四代表和 fresh 两目标由主 session 统一跑，本子项未重复运行。gate-up 正式 complete（5.064383924932942 µs）；down 已越过原依赖阻断，进入 native 后停于 `cta_memory_unknown_or_out_of_bounds_buffer_extent:access0067`（128 列 buffer 与 256 store tile），属于后续边界问题，本子项不修复、不放宽检查。四代表五份IR及latency精确不变，六模块远端124 passed；见 [共用集成验证](middle-device-r3-integration-validation-20260921-cn.md)。独立等价守卫代码审阅已给限定 CODE PASS。本次未重跑全套，沿用前批全套基线及本次影响范围测试，不混淆两次产品快照。

MLA 数据版本/零距离环、FP8 scalar storage 合同及新的 values_work 阻断均不纳入等价守卫证明。
