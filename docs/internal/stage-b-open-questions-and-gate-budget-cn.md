# Stage B Open Questions 与 Gate 预算

状态：`active / B2-bounded-precision-accepted / B6-gate-deflation-complete`

## 1. 决策

B2 的静态 inventory 是 bounded source analysis，不是 Python 解释器。它必须对当前 adapter、固定 TileLang
revision 和已冻结语法表面给出可重复、fail-close 的 observation；但不继续以穷举任意 Python descriptor、alias、
mutation 和控制流语义作为进入 B3 的前置条件。

2026-08-31 的多轮独立审计已经从真实 scanner 缺口转入大量合成语言边界。最后一轮发现的条件 class alias、
`classmethod` alias/shadowing、unbound path completeness 和 exhaustive container-slot frontier 已统一修入共享
`LexicalBindingIndex` / `ExpressionProvenance`，并形成永久反例。此后新的纯合成精度反例进入本文，不再自动阻断
B3。

以下情况仍必须立即回到 B2 修复：

1. 当前仓库或固定 TileLang source 产生错误 observation；
2. catalog-critical diagnostic/surface/test 出现静默漏报或错误 owner；
3. scanner crash、非确定输出或 required scanner 错误标为 complete；
4. B3 reconciliation/manifest 因错误 scanner 事实无法发布；
5. TileLang 升级命中一个已知 precision boundary。

## 2. 保留的静态分析 open questions

- descriptor、metaclass、动态 `setattr/getattr` 与自定义 descriptor binding；
- 跨模块 mutable alias、闭包逃逸和运行时 monkey patch；
- 任意 exception path、generator/coroutine suspension 与模式匹配穷举性；
- 超出 literal list/dict/tuple 和静态 subscript path 的 heap identity；
- 用户自定义 decorator 对 method binding 的完整模拟；
- 是否将当前 recursive must-definition frontier 提升为独立 CFG/dataflow library。

这些能力只有在真实 surface 或兼容 manifest 需要时增量扩充。未知路径必须保持 unresolved/partial，禁止为了
减少 observation 而猜成 resolved。

### 2.1 Permanent-test runtime module isolation

当前 scanner 已以 `InventoryContext.adapter_repository_root` 作为显式 import root，并核验 runtime method 的源码
文件与静态 claim 文件相同；因此 cwd/ambient `sys.path` 不再决定结果。context manager 会恢复 `sys.path`，但已导入的
`tests.*` 仍保留在 `sys.modules`。同一进程连续扫描两个不同 checkout 时，第二次会因 source ownership 不匹配而
fail-closed 为 unresolved/partial，不会伪造兼容性通过。

若未来需要同进程多 checkout 对比，应改用每个 checkout 独立 worker，或实现明确的 module namespace/cache
隔离；在真实需求出现前，不在 B5 内扩张成通用 Python module loader。

## 3. 已观察到的 Gate 膨胀

当前测试会在不同 test method、B0-B2 联合 gate、全仓 gate 和 deterministic gate 中多次扫描同一份 adapter
source。一次 B0-B2 联合 gate 已达到约 12 分钟；紧接着再跑全仓 gate 主要重复同一工作，不能提供等比例的新
证据。

膨胀来源：

- 多个真实源码测试各自重新建立 AST/binding index；
- B0/B1/B2 与全仓测试重复运行同一 integration capture；
- deterministic 检查在多个层级重复执行双次 scan；
- 每次小修改都运行全仓，而修改只触及一个 scanner family。

## 4. 分层 Gate 预算

### 每次实现迭代

- 修改 scanner 的定向 synthetic/contract tests；
- 修改文件的 Ruff、format 和 compileall；
- 不运行全仓 capture 或 H200。

### 每个 B 阶段

- 本阶段定向 contract tests；
- 一次真实 inventory capture；
- 只有涉及 determinism/serialization 的阶段才执行一次双 capture；
- 独立审计复用已记录 gate artifact，不自行重复全仓 gate。

### B5

- 唯一一次完整全仓测试；
- 唯一一次 wheel clean-install capture/load/docs-check；
- public import/export 与 catalog completeness gate。

### B6

- 不再次运行与 B5 相同的全仓扫描；
- 只运行 GEMM/persistent Attention H200 fresh-compile 非回归；
- 对 B5 与 B6 artifact 做最终审计。

## 5. B6 前必须实施的去重

1. 将真实源码 inventory 建成 session/module-scoped test fixture，同一测试进程只扫描一次；
2. synthetic fixture 继续独立运行，避免共享可变状态；
3. capture、reconciliation、manifest 和 generated docs 测试复用同一 immutable capture payload；
4. 将 fast contracts、inventory integration、packaging 和 GPU gate 分成明确命令；
5. 每个 gate 输出 wall time 和扫描次数；重复扫描必须有不同、明确的证明目标；
6. 不引入会影响正式 capture identity 的隐式磁盘缓存。测试复用属于 harness，正式 scanner 仍是无缓存纯输入输出。

当前完成情况：

- [x] 生产 workflow：一次 immutable `WorktreeIdentity`、一次 scanner capture、下游 replay 零扫描；
- [x] gate summary：记录 wall time、capture scan passes、scanner runs 与 issue 聚合；
- [x] 不使用隐式磁盘缓存；
- [x] B5：B1/B2 的 8 次同输入正向扫描已收敛为每个测试进程一次共享 immutable result fixture；故障注入和临时源码反例仍独立运行；
- [x] B5：最终代码只运行一次正式全仓、一次 PUBLISHED capture 与一次 wheel gate；修复前失败/诊断运行明确留痕，
  不作为通过证据；artifact 已保存供 B6 审计复用；
- [x] B6：只运行两次最深 H200 Phase 3 入口，不重复 B5 的 CPU/packaging 或独立 Phase 1/2 gate。

## 6. 当前 B2 证据与接受风险

- B2：49 passed；
- B0-B2：77 passed，54 subtests passed；
- 固定 TileLang revision：`2d63708c8ad57196051c4636a1167c5453c73a48`，clean；
- 双次真实 scan：对象完全相等；
- required scanners：全部 complete；
- catalog digest：`9237ec4b6e949e9bb3c833dd835d254fdbcc1a54fce9045e1589e64f7c102928`；
- 所有真实 observation counts 与修复前一致。

B2 没有获得第 20 轮独立 `CODE PASS`；该轮提出的已知阻断反例已经修复，但根据本决策不再开启无上限的
语言语义对抗循环。这个接受风险必须保留到 Stage B 最终报告和 Claude 审计材料中，不能改写成已经取得
`CODE PASS`。
