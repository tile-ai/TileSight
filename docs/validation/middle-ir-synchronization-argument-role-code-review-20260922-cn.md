# S4c 同步属性角色：独立代码审阅

日期：2026-09-22。审阅者：独立 session `/root/identity_test_fixture`。

结论：**限定 CODE PASS，无阻断项。** 对照 [设计审阅](../plans/middle-ir-synchronization-argument-role-design-review-20260922-cn.md)，核查两个产品 role 条件的差异及新增测试。

- contextual_cta.py 的 `_WorkConditions` 仅把 `synchronization_attribute` 加入现有非数量角色集合。未知 role 拒绝路径、Work shape/predicate/extent 等根的检查不变。
- cta_execution.py 将该 role 与 `synchronization` 一起进入原同步根检查。来源缺失、critical state 收集、block-dependent 同步量拒绝仍保留，不落入普通 Work 根。
- 没有删除 semantic payload，没有改 catalog 的值验证、transfer selection、copy 计数、字节数、leader 域或任何同步关系。新增测试的任意属性名证明消费者按 role 而非 kernel/参数名分类；这不授权目录接收新属性。
- 静态属性0/1的 census rows 与原基线完全相同，semantic_digest 不同；未知角色仍 incomplete。同一个 block-dependent 根分别放在两种同步 role 下，均被明确同步错误拒绝。

独立本地验证：

```text
PYTHONPATH=src;runtime/src
python -m pytest -q tests/test_cta_work_census.py tests/test_cta_execution_partition.py tests/test_contextual_cta_partition.py --tb=short -rs
46 passed, 11.06s
```

主会话远端含同步回归的 `s4c-contracts-r1` 当时运行中；真实 general-prefill/sliding 是否端到端通过仍须正式记录。本 CODE PASS 不将消除角色拒绝计为 latency 完成，也不宣称固定54项全部通过。

仅新增审阅记录，未修改产品、测试或远端文件。
