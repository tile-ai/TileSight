# R3 私有标量排除：独立设计审阅

2026-09-21。结论：**限定 DESIGN PASS**。批准按下述边界实施私有 `scalar_state` 的相反分支排除；不是 CODE PASS，不批准 reaching-store 支持域扩展，也不与 shared-expert 守卫方案捆绑。

## 核证

已完整读取方案，并只读检查 `dependency_proofs.py`、`access_relations.py`、`access_frontier.py`、`pipeline_data.py`、提取器 scope/存储身份逻辑及现有依赖测试。没有运行编译器、GPU 或修改产品。

独立解码 `Temp/r1-fp8-bundle.json.gz`，SHA256 为 `7daac042a8259e96efeaf423fff44d9d5879751d896961bb19212dca1c1b4d24`。现存 22 项 hazard 中，buffer:0013 占 14 项、buffer:0014 占 8 项；逐项追溯 action 的 region 祖先，全部分别落在 control:0000 的相反 arms。谓词 expr:0030 为 `threadIdx.x < int32(128)`。两 buffer 均为 `[1] int32 scalar_state`、`local_allocation`，storage:0013/0014 各自没有第二个 buffer view。

提取器明确将原始 `local.var` 规范化为 `scalar_state`；现有 `_private` 却只接受 `local`。其他消费者将 scalar_state 列为私有，只是佐证，不可直接把其更宽的 fragment/register 集合照搬进证明。

## 实施合同

- **排除与 reaching-store 解耦。** 保留后者现有 local 支持域；新增内部排除资格查询或明确分开的谓词。不能直接给共享 `_private` 集合加成员而隐式放开 `_residue` 的状态求值。相反分支排除的语义是“同线程不执行两臂；不同线程的私有实例不共享”，不是一般跨 actor 互斥。
- 新 scalar_state 路径要求 `allocation_origin=local_allocation`、有效 storage identity，且没有无法证明私有一致性的同存储别名。首版可直接拒绝任何同 storage 的其他 buffer view，不需要构造别名求解器。尤其要测试“当前访问仍指向 scalar_state，但另外增加一个 shared/unknown 同 storage view”的反例，不能只测两访问使用不同 buffer ID。
- 继续要求相同 buffer、同一 control/condition、相反 arm 和现有纯且迭代不变判据；不因 actor 不同、显示名相同或 `scope` 字符串像寄存器而排除。原同臂读写顺序、访问前沿、数量和输入依赖不变。
- `tests/test_source_dependency_closure.py` 原本明确断言 scalar_state 为 may_overlap。这次是**有来源约束的能力扩展**，不是旧测试写错。应保留/拆分无来源与不可信来源拒绝测试，并新增由真实 `local.var` TIR 经提取器得到 scalar_state 的集成正例；不能仅改一行 expected。
- 新增 scalar_state-only 的 reaching-store 反例：即使其余 reaching-store 条件齐全，仍不能因本子项获得 residue 证明。保留原 local 的正例，并覆盖缺失 identity、同存储别名、shared/global/unknown、数据 load 谓词、变化循环谓词和同臂依赖。

上述限制是通用的存储/执行语义，不依赖 FP8 名称或两个 buffer 名称；不需要新增公开 schema、同步或分支求解器。

已复读方案末次更新：排除专用资格、原 reaching-store 不变、有效 storage identity 且无其他 view、真实 local.var 提取集成、旧 expected 的能力扩展说明及 reaching-store 拒绝测试均已写回；本结论无待澄清的设计阻断。

## 验收与后置事项

先对冻结事实重算关系/依赖，每项消失 hazard 必须对应 `private_invariant_opposite_branches` 及可追溯 control/predicate/buffer 证据，且 operations/accesses/工作量来源逐字段不变。随后正式准备和模型入口逐阶段验证；新 blocker 单列，不修改期望掩盖。真实 local.var 集成、反例与独立 CODE REVIEW 均为提交前 gate。

私有别名进一步支持、fragment/register 扩域、scalar_state reaching-store、全局存储身份重构均可后置。本设计不批准它们，也不声称实际 FP8 native/latency 已恢复。
