# 源依赖闭合独立代码审阅

审阅基线 `474b45b1c8c027c8d722ebcc00cb7722a6d95fed`，对象为另一实施者编写的 C 组实现及 `source-dependency-closure-20260914-cn.md` 修订版。范围为 `model/graph/dependency_proofs.py`、`access_relations.py`、`model/backends/tilesight/memory_costs.py`、`extract.py::_actions` 和 `tests/test_source_dependency_closure.py`。本次只新增本报告；shuffle 修订复核记录在其单独报告中。

结论：**CODE REVIEW PASS：依赖修复通过；BMM 完整延迟尚未通过。** 已读取作者最新修订，复核并关闭下述两个原阻塞，定向回归通过。当前未发现剩余依赖修复代码阻塞。BMM 最新 source DAG 已从本地结果文件确认 complete，但最终 full projection 遇到独立的 CTA/tail 异步执行轮数缺口，见末节。本审阅不将旧 R1 的包装遗漏失败延续为当前代码结论，也不把 DAG complete 写成完整延迟通过。

## 1. 已关闭的 P1：exact 写效应并不保证写访问已完整建模

位置：`dependency_proofs.py::_reaching_store`，候选 store 接受前的 Call 检查。

原实现扫描 `semantic.accesses` 的 write/read_write/atomic，随后只拒绝 `call.resolution != 'exact'` 或包含 `opaque` 的 Call。精确签名的 `memory_write`/`atomic` Call 若没有完整对应访问集合，会被当作透明。这不符合设计的“无可能介入写入、未知别名/effect”前提。

真实提取器已经存在这种表示路径：`extract.py` 的 effectful expression Call 分支显式建立 `access_ids=()`，并把效应记录在 Call/operation 上；`resolution='exact'` 是签名与 effect 分类结论，不是所有潜在写地址都已进入访问表的证明。不能仅因为访问列表找不到 writer 就断言局部标量未被修改。

定向复现：在 `residue_fixture(True)` 的语义事实中加入 canonical `TL.CALL.ATOMIC_ADD_RET_ELEM_OP.V1` Call，effect_set 为 `('memory_read','memory_write','atomic')`、resolution 为 exact，且无可用写目标 footprint；当前 `compare('left','right')` 仍返回 `disjoint`。这是一项合成查询边界测试，不声称已运行该形状的 CUDA kernel。由于目标写集合没有被证明，保守结果应为 unknown。

修订要求：对可能影响候选 store 到 load 的写效应，证明该 Call/operation 的完整 typed 写集合可由访问事实覆盖且不别名目标；否则拒绝 reaching-store 证明。可以保守拒绝缺访问映射的精确写效应；纯计算及无内存写的控制/同步无需一律拒绝。已有 BMM tileop 的显式完整区域写可继续利用事实排除。增加 exact-write-without-footprint 负例及普通 opaque Call 负例。

最新复核：新增 `_effects_are_described` 拒绝 unknown access 与 opaque Call；精确写效应须有唯一 `call_occurrence_id` 对应的 operation、有 typed write 集合，且各 write 均由 `call.argument_fact_ids` 明确关联。atomic 还要求相应 atomic access。缺 owner/缺写集合不再透明；已描述的写访问继续由原 writer/alias/先后关系检查消费。新增五参数合同分别验证 memory_write/atomic 拒绝，以及 pure_arithmetic/control/sync 保留；本地通过。原问题已关闭。

## 2. 已关闭的 P2：未穿过实际提取的 address.from_value 包装

位置：`dependency_proofs.py::_residue` 的表达式分支。

`extract.py::_expression` 对 `root_kind='address'` 的直接 BufferLoad 先建 value load，再返回一个 `expression_class='reference'`、opcode 为 `address.from_value`、单 operand 指向该 load 的表达式。`_region_access` 对每个 minimum 正是使用这个入口。原 `_residue` 未识别该透明包装，最终将其退化为 `(modulus=1,residue=0)`。

因此，冻结 BMM 左侧直接 `ms[0]` minimum 无法追到本 actor 的 `ms = swz_m * 128`；右侧 `ms[0]+64` 的子表达式形状不同，即使能取得同余，公共模数仍退化。现有 `residue_fixture(True)` 把 `value:load` 直接填进 index root，没有覆盖真实提取形状。

本地复现：在该 fixture 上新增 reference `address.from_value(value:load)`，仅把 left 的 index root 换成此包装；结果为 `unknown / unaligned_or_unknown_coordinates`，而原 fixture 为 `disjoint / integer_residue_rectangles`。

修订要求：仅对已知、单 operand、同整数类型的透明地址引用递归；不能顺手将任意未知 reference/cast 视为保真。补该 fixture，并用 BMM 正式 source bundle 证明两侧表达式均到达正确 actor/loop 的 store。

最新复核：仅 opcode 为 `address.from_value`、reference 类且单 operand 的节点获得透传，仍受整数 dtype/位宽检查约束；普通 cast 和未知引用没有被泛化放行。load 仍通过直接 use region 查询本地 reaching store，不按输出端变量名字猜初始化。新增 wrapper 合同断言 disjoint 且 evidence 包含 store，本地通过。实际 BMM 的 R2 source DAG complete 文件也已确认，原问题已关闭。

## 3. 已核对的正确边界

- 直接地址/谓词 load walker 会沿访问事实 indices/predicate 递归，遇到 lexical definition 即停止；显式 operation owner 先建立，不会被附属引用覆盖。`owner_ids` 按执行 owner 去重，双 role 不产生双执行。
- `_actions` 只扩充 candidate access origins，没有修改 `SemanticOperationFact.access_ids` 的 tile operands；已归属 load 加入 assigned 集合，避免再建孤儿 action。多义 access 不选首个。
- local 排除限定规范化 `local` 加 `allocation_origin=local_allocation`、同一 conditional 两臂及不变条件。thread/block axis 按身份识别；单位 serial axis 还要求整数 minimum。可变 BufferLoad、unknown expression、变化 loop minimum 不会放行。fragment/scalar_state/global/shared 不套用私有实例规则。
- `_invariant` 已改用 canonical `PURE_VALUE_EFFECTS` 并要求 Call exact；仍由 opcode 白名单及 operand 不变性共同约束，没有仅凭纯性将任意输入变化当成不变。
- reaching store 要求同一 local 分配和字面量精确元素、store 在 load 前、相同 loop 上下文、store 的分支条件包含于 load 路径。无法定位的 writer、非支配 store 和可能介入的显式 writer 拒绝；同 storage_identity 的第二 buffer view 直接拒绝，未假装别名是独立标量。
- residue 运算基于整数位宽的二次幂模数；加减取共同约束，乘法取包含未知项的公共因子。拒绝 cast/非整数类型；未知整数只给模1，未将 thread/serial fact ID 当同步实例。区间绕回不证明，不相交结果不提供 covers，故不会借此删除仍有效的 frontier writer。
- 附属访问使用统一 `_supplemental_access_accounting` 决定 service 与 disposition。主 `structural_zero` 被恢复为附属访问自己的 work，真实 `predicate_disabled` 可抑制附属 body 读取；control/header owner 不在 operation accounting 中，不继承 body 禁用。`unused_local_work` 还检查附属 read-only/非volatile及无opaque Call。

## 4. 验证覆盖与当前限制

本地指定仓库 src 为 PYTHONPATH，定向运行 shuffle 非real、C新合同及旧 access relation 合同：`41 passed, 10 deselected`，其中 C 为19项新合同和11项旧合同。没有执行 fullsuite、全仓扫描或CUPTI。另有上文两项手工语义事实复现；这些未写入仓库测试。

现有测试名 `test_intervening_possible_write_prevents_reaching_store_proof` 实际只把原 store 改为带 predicate，没有插入第二个写。应补实际中途写和循环/支配负例，覆盖代码承诺的边界，不能用当前测试名视为已验证这些情况。设计还要求 offset=32、extent=65、scale=64、cast 等负例以及 typed carry 保持；当前新文件直接覆盖的集合较小，真实目标重放不能替代这些通用反例。

附属计数目前新测试只验证 disposition helper，没有端到端验证 global/shared load 只计一次及 disabled/structural-zero 对最终 service 的区别；正式验收应补足相应 projection/disposition 证据。这个要求不意味着恢复错误孤儿 phase ID/数量。

最新定向复核运行 `tests/test_source_dependency_closure.py` 与 `tests/test_access_relations.py`，结果 **41 passed**。该次只复查 C 及直接相关旧合同，未运行 fullsuite。

直接读取仓库外 `incomplete-diagnosis/bmm-dependency-r2.json`：SHA256 为 `7495bbfa8dd8688f13be1f6dc1999e2baeaa2332fd7e9ffe30de07be447d8699`，assessment complete、无 blocking reasons，79 phases / 63 dependencies / 8 carries / 5 pipeline buffers；文件同时保有 semantic/actions/graph/uses 明细。这是最新 source DAG 证据，不是官方完整时间证据。

主会话回传结果：TopK source DAG complete（40/61/10/0），完整时间约1.4309079365079361微秒；两个 shuffle 各约4.902381104761904毫秒、各三个shuffle均32 calls、六步中8条要求路径通过。此处明确记为主会话提供，未冒充本审阅者独立重放；shuffle 最终状态另记其报告。BMM R2 最终完整时间状态见第5节，R1 的旧包装失败不能代表新代码仍失败。

C 组原64+4 hazard逐项映射、访问 owner、source SHA/config 与语义/成本/时间记录已归档。上述代码问题已经关闭；最终抽查见第6节，无需为本次代码复核重跑全仓。

## 5. 最终全链路状态：BMM 的独立异步投影缺口

主会话已回传最后正式结果：

- BMM source DAG 为 complete，79 phases / 63 dependencies / 8 carries / 5 pipeline buffers；full status 为 **projection_unsupported**，reason 为 `nonuniform_cta_pipeline_branch:control:0002`。对应源条件 `132*w+bx<16384` 导致不同 block/tail 执行轮数不同，当前 async projection 不支持该分歧。依赖修复已闭合，完整延迟仍未得到支持；不在本轮临时修改异步投影。
- TopK full complete，完整时间 `1.4309079365079361 µs`。
- 最新101 C定向合同30项通过。此前本审阅者独立运行 C新合同与旧access关系合同为41项通过；两者为不同测试集合，分别记录。

四个公开示例回归与完整证据归档现已结束。本次代码审阅通过仅针对已审实现及其依赖证明边界，不将 BMM 的独立 projection 缺口隐藏或视为完整时间成功。

## 6. 最终本地证据抽查

仓库外 `tilesight-scan-101-20260911/incomplete-diagnosis/` 已保存 `shuffle-r1-evidence/`、`dependency-final-evidence/` 及对应 tgz。审阅者直接读取最终 `dependency-final-evidence/revision2/replay-bmm-final/` 下 GEMM/GQA/GELU/SUM 的四份 profile 与 comparison：四者 status 均为 complete，`results`、`semantic_summary`、`execution_region_plan` 三项基线逐字段比较全部 true。没有将早期 revision 的示例结果替代最终 revision2。

直接读取两份 `*.hazard-ledger.json` 并按 reason 汇总：BMM 的64项为51项 `private_invariant_opposite_branches`、12项 `owner_restored_with_dependency_path`、1项 `integer_residue_rectangles`；TopK 的4项全部为私有实例两臂排除。抽查 BMM 同余项，仍保留原 action 0032/0048、access 0060/0093、源表达式/load/store evidence，`left_covers_right=false`；TopK 项保留 control、buffer、access身份。该最终按原hazard分类的51+12+1取代早期诊断36/27的缺口来源拆分，两者统计目的不同。

最终 BMM summary 保留 `projection_unsupported`、空完整时间及 `nonuniform_cta_pipeline_branch:control:0002`，与第5节一致。另直接读取旧 memory contracts 的 baseline/current 日志，两者均 **10 failed, 2 passed**；这些是已记录的共同失败，不计作通过，也不以它们声称本轮产生新回归。

主会话已更新实施记录和支持状态。最后仅对四个新Python文件做格式化，没有语义修改；本次只更新报告，未重跑重复 gate。
