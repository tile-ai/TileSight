# Stage B Entry Checklist：自动 Inventory 与兼容 Manifest

> 对应方案：[Stage B 自动 Inventory 实施方案](../maintainability-catalog-stage-b-inventory-plan-cn.md)
> 用途：开工前核对边界、依赖、基线和阶段 gate；本文不替代设计方案。

## 1. 当前基线

- [x] `origin/main` 已包含 Stage A 实现与文档；
- [x] 当前基线 commit：`026c3c6f93acdee61041abeba1705c9e40497c2b`；
- [x] Stage A catalog schema：`1.0`；
- [x] Stage A snapshot digest：
  `sha256:8df7f224ec010c8f9dafba8fc779437fddaa380727e38ee66a9e8104f4dee7d7`；
- [x] Catalog baseline：3 fields、11 surfaces、22 components、10 families、11 rules、7 relations、11 tests、
  2 gates、2 coverages；
- [x] Catalog contract tests：14/14；
- [x] Registered permanent tests：11/11；
- [x] 全仓：Ran 333，OK，11 dependency skips；
- [x] Wheel clean-install gate 通过；
- [x] GEMM H200 Phase 1–3 gate 通过；
- [x] persistent Attention H200 Phase 1–3 gate 通过；
- [x] Stage A 独立审计与 Claude 审计均为 `CODE PASS`。

## 2. 固定外部输入

- [x] TileLang source 在本地可用；
- [x] TileLang revision 已验证：`2d63708c8ad57196051c4636a1167c5453c73a48`；
- [x] H200 首选 183，连接失败时允许使用 192.168.80.101；
- [x] 101 上固定 Attention gate source：`TileOPs-tilesight-scan@f4e9c3ffa6ae`；
- [x] 101 使用 H200 UUID：`GPU-22a6a96e-63d9-b348-e2db-ff3e4813a989`；
- [x] 101 使用 CUDA 12.8 toolchain；
- [x] Stage B 正式 capture 前再次验证 TileLang checkout clean 且 revision 精确一致；
- [x] Stage B H200 gate 前再次记录 GPU UUID、CUDA、TileLang 与 TileOps source identity。

TileOps 只属于 real-kernel regression fixture，不得进入 TileLang compatibility manifest 的 authority source。

## 3. 设计进入条件

- [x] Stage A catalog 是唯一 declaration registry；
- [x] executable artifact providers 已携带 surface metadata；
- [x] permanent tests 已有 descriptor/decorator/discovery/execution 合同；
- [x] deterministic catalog snapshot 与 loader 已存在；
- [x] Claude 审阅 Stage B v0.1 方案；
- [x] 审阅明确 inventory/catalog/manifest 三层边界；
- [x] 审阅明确独立 inventory/manifest schema 版本策略；
- [x] 审阅明确 diagnostic 与 projector scanner 的 completeness 边界；
- [x] 审阅明确 tri-state condition evaluator 属于 Stage B；
- [x] 审阅明确两步 commit 发布 manifest 的方式；
- [x] 所有阻断意见关闭并得到 `DESIGN PASS`；
- [x] 创建新的 Stage B goal 和分阶段执行计划。

## 4. 不得越过的架构边界

- [x] Scanner 只产生 observation，不产生 catalog owner；
- [x] Scanner 不复制 surface fallback、component emits 或 rule policy；
- [x] Scanner 不自动修改 registry 或生成 Python registration code；
- [x] Reconciler 是 observation 与 declaration 的唯一 join 层；
- [x] Manifest 只在 catalog valid、required scanners complete、reconciliation 零 error 时发布；
- [x] Generated Markdown 只消费 catalog/manifest，不维护手写数据表；
- [x] Inventory 模块不被普通 `profile(...)` 路径 import；
- [x] 任一 scanner failure/parse failure/import failure 不得变成空结果；
- [x] 动态或无法证明的代码保留 unresolved，不做字符串猜测；
- [x] Legacy inventory 不授权删除或重构 legacy 模块；
- [x] Stage B 不改变 Phase 0–3 graph、diagnostic 和 cost 行为。

## 5. B0 开工清单：Contracts

- [x] 冻结 `ObservationKind`、`ScanCompleteness`、`ReconciliationStatus`；
- [x] 冻结 observation/source evidence/scanner run 类型；
- [x] 冻结 capture payload/envelope 类型；
- [x] 冻结 reconciliation issue/report 类型；
- [x] 冻结 compatibility manifest payload/envelope 类型；
- [x] 定义 inventory 与 manifest schema 版本；
- [x] 定义 normalized JSON value vocabulary，禁止 float/Path/set/object；
- [x] 定义稳定排序与 subject key 规则；
- [x] 定义 captured-at、host、line hints 的非身份边界；
- [x] 冻结 `DisplayLocation`；v1 只保存 repository-relative path/line/column，不保存 snippet；
- [x] 冻结 field/catalog/inventory schema 的独立升级规则和旧 manifest 求值语义；
- [x] 定义三态 condition evaluator 和真值表；
- [x] strict codec 正向/负向测试通过；
- [x] B0 独立审计 `CODE PASS`。

## 6. B1 开工清单：强事实 Scanners

- [x] Semantic registry 增加只读 inspection API，不增加第二份 handler 表；
- [x] Semantic handler scanner 能观察六个真实 handlers；
- [x] Physical extractor inspection 从现有 registry 生成，不增加第二份 extractor 表；
- [x] 默认 physical extractors 全部有 component owner；
- [x] Artifact scanner 直接读取 `ArtifactPatternProvider` 对象；
- [x] Artifact scanner 能把剩余裸 pattern 标成 warning candidate，但不自动 owner；
- [x] Permanent test scanner 从 tests 反向找到全部 decorators；
- [x] Scanner registry 拒绝重复 scanner ID 与 authority scope；
- [x] Required scanner 明确 complete/partial/failed；
- [x] 注入 unregistered handler/provider/test claim 的负向测试通过；
- [x] Stage A catalog digest 仅因新增 lowered-TIR extractor descriptor 发生可解释变化；
- [x] B1 独立审计 `CODE PASS`。

## 7. B2 开工清单：静态 Inventory

- [x] Diagnostic scanner 只扫描 production emission，不把 docs/comments 当事实；
- [x] Test expected diagnostic 单独建 evidence；
- [x] Catalog-critical error diagnostic 恰有一个 rule owner；
- [x] 其他 production error diagnostics 进入 Stage D ownership debt inventory，不在 Stage B 伪造 owner；
- [x] Informational diagnostic 可无 rule，但进入 inventory；
- [x] Component symbols 全部 import/definition 可证明；
- [x] Projector reference scan 只使用明确 resolver/validator roots；
- [x] 未解析 alias/dynamic call 保留 unresolved；
- [x] Dynamic diagnostic 分类覆盖字符串构造、容器读取、反射、未登记 factory 与间接 callable；
- [x] Projector scan 限于 entry direct calls + 显式 local helper closure，并解析静态 import alias；
- [x] Suspicious projector name scan 只产生 info，不参与 owner 或发布闭包；
- [x] Legacy refs 使用 AST import/alias resolution，不解析 shell 文本输出；
- [x] Pinned TileLang source revision/path/symbol locator 全部验证；
- [x] Parse/import/file failure 触发 partial/failed；
- [x] B2 定向与联合 gate、固定 TileLang 双次真实 capture 通过；
- [ ] B2 独立审计 `CODE PASS`（第 20 轮为 `CODE FAIL`；已知反例已修复，但经用户决策不再以
  无上限 Python 语义对抗阻断 B3，接受风险见
  [Stage B Open Questions 与 Gate 预算](stage-b-open-questions-and-gate-budget-cn.md)）。

## 8. B3 开工清单：Reconciliation 与 Manifest

- [x] 中心 policy 覆盖 matched/unowned/unobserved/ambiguous/drift/unresolved/failed；
- [x] Severity 不由各 scanner 自由决定；
- [x] Required scanner 非 complete 时拒绝 publish；
- [x] Manifest 引用 catalog digest，不复制完整 descriptor；
- [x] Surface proof 保存 observation/evidence identity；
- [x] Relation condition 结果为 proved/disproved/unresolved；
- [x] `PUBLISHED` 要求 clean worktree 且无 diff digest；dirty worktree 只能生成带 diff digest 的 `PREVIEW`；
- [x] Clean code commit 上一次 PUBLISHED capture、两次零扫描 replay 的 payload/digest 相同；
- [x] Manifest loader 校验 manifest/capture/catalog/profile/source authority；
- [x] Structural diff 忽略 timestamp、line hints、绝对路径；
- [x] 固定 `tilelang-v0.1.12-sm90a-v1` fixture；
- [x] B3 独立审计 `CODE PASS`（code-level；正式 fixture 属于 B5）。

## 9. B4 开工清单：Generated Docs

- [x] 生成 `docs/generated/tilelang-surface-matrix-cn.md`；
- [x] 生成 `docs/generated/hardening-rule-catalog-cn.md`；
- [x] renderer 输出不含手写事实、timestamp、hostname 或绝对路径；
- [x] 两次生成完全相同；
- [x] `--check` 能发现人工篡改；
- [x] 所有 ID 能反查 catalog/manifest；
- [x] B4 独立审计 `CODE PASS`（code-level；正式生成文件属于 B5）。

## 10. B5/B6 发布 Gate

- [x] B1/B2 同输入正向 inventory 收敛为每个测试进程一次 immutable fixture；
- [x] workflow/gate summary 输出扫描次数与 wall time；一次 Git identity、一次 capture、下游零扫描；
- [x] B6 不重复 B5 已完成的全仓/wheel gate，只消费其 artifact；执行预算已冻结在
  `stage-b-b6-gate-dedup-audit-cn.md`；

- [x] Catalog completeness 零 issue；
- [x] Inventory reconciliation 零 error；
- [x] Generated docs `--check` 通过；
- [x] Compatibility manifest deterministic gate 通过；
- [x] 全仓 tests 通过（427 tests，11 dependency skips）；
- [x] Stage B changed paths Ruff、compileall、`git diff --check` 通过；全仓 Ruff 的 165 项既有 debt 单独保留；
- [x] Wheel clean-install capture/load/docs-check 通过；
- [x] Public API/export surface 未意外扩大，普通 facade import 不加载 internal inventory；
- [x] B5 全新独立审计在修复 stale-manifest blocker 后由新 session 给出 `CODE PASS`；
- [x] GEMM H200 Phase 1–3 counts/diagnostics 不变；fresh compile 且 `cache_hit=false`；
- [x] Attention H200 Phase 1–3 counts/diagnostics 不变；fresh compile 且 `cache_hit=false`；
- [x] B6 全新独立审计 `stage_b_b6_independent_audit_01` 给出 `CODE PASS`；
- [x] 形成 Stage B B5/B6 implementation reports；
- [x] B0–B6 最终汇总审计 `stage_b_final_aggregate_audit_01` 给出 `CODE PASS`；
- [x] Claude 最终实现审计通过并给出 `CODE PASS`；
- [x] 代码 commit 与 manifest/docs commit 分开；
- [x] 用户明确授权后已 push 至 `origin/main`（截至 `eff0348`）。

## 11. 禁止用来“做绿”的方式

- 修改 GEMM/Attention expected counts；
- 给 scanner 加 kernel name、case name 或 TileOps class 特例；
- 遇到未知对象就静默过滤；
- 用完整文件名列表冒充自动 inventory；
- 解析日志文本来决定稳定 error code；
- 将 scanner observation 直接注册为 surface/rule；
- 为了 manifest deterministic 删除真实差异字段；
- 把 dirty worktree capture 提交为正式基线；
- 把 GPU/TileOps 环境失败归因成 catalog mismatch；
- 在 Stage B 提前删除 legacy 代码。

## 12. 提交给审阅者的入口

优先审阅：

1. implementation plan 第 3–8 节：三层边界、数据合同、scanner 与 manifest；
2. 第 6 节：对账 ownership matrix 和 severity policy；
3. 第 13 节：B0–B6 gate；
4. 本 checklist 第 3、4、11 节：进入条件、架构边界和禁止项。

审阅者需要明确回答：

- `DESIGN PASS` 或 `DESIGN FAIL`；
- 若 FAIL，哪些是阻断项、应修改哪个合同；
- B0 是否可以开始；
- 哪些内容应明确延后到 Stage C/D。
