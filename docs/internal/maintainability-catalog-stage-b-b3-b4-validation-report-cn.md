# Stage B B3/B4 验证报告：中央对账、Manifest 与派生文档

> 日期：2026-08-31
> 状态：B3/B4 code-level `CODE PASS`；正式 PUBLISHED fixture/generated docs 等待 B5 clean code commit

## 1. 本轮策略

本轮不再扩充 B2 的 Python 语义反例。B3/B4 用小型 catalog 完成纯逻辑负向 gate，并只执行一次真实仓库 inventory capture。reconcile、manifest 与 renderer 均复用同一个 immutable capture，不得再次扫描源码。

## 2. 已实现链路

```text
InventoryScannerRegistry.scan_all()   # 唯一一次扫描
  -> InventoryCaptureEnvelope
  -> validate_capture_binding(capture, catalog, profile)
  -> reconcile_inventory(capture, catalog)
  -> ReconciliationReport
  -> build_compatibility_manifest(capture, catalog, profile=...)
  -> CompatibilityManifestEnvelope
  -> render_catalog_docs(catalog, manifest)
```

边界如下：

- scanner 只提供 observation、evidence 与 completeness；
- profile 独立冻结 required scanners、target architecture 和 adapter repository authority；
- `validate_capture_binding()` 统一校验 envelope digest、catalog schema/snapshot、profile、adapter/source/evidence revision；
- reconciler 是 owner、metadata drift、severity 和 publish error 的唯一判定层；
- manifest 只保存 surface proof、relation tri-state 和三层 digest，不复制 catalog descriptor；
- renderer 只消费 catalog/manifest，不读取源码、不运行 scanner；
- Stage A 的裸 64 位 catalog digest 只在 Stage B wire boundary 规范化为 `sha256:<hex>`，不修改 Stage A 身份。

## 3. 定向 gate

覆盖 observed-unowned、declared-unobserved、ownership-ambiguous、payload-drift、required scanner partial/failed、PUBLISHED error 拒绝、preview baseline 拒绝、三层 digest 绑定、structural diff 和 generated docs stale check。

当前 B0+B3/B4/gate-budget 定向测试为 `25/25` 通过（B0 11，B3/B4 与预算合同 14）。

## 4. 单次真实 capture 结果（authority 加固前 PREVIEW）

固定 TileLang：`2d63708c8ad57196051c4636a1167c5453c73a48`。

```text
scanner runs       9
observations       835
matched subjects   138
reconcile errors   0
surface proofs     11
relations          7
```

本次开发态身份：

```text
capture  sha256:cc859716ed471cdb34028695a3cdfb3ad550c01579153af8bdc786d419b83c41
manifest sha256:f85f1d784f552ab6632450505113045e011db59f1b9de368dfb396a9ba195592
```

它们是 dirty-worktree、authority 最终加固前的 PREVIEW 身份，只用于证明链路和观察规模，不代表当前代码的正式结果，也不得提交为兼容基线。B5 必须在 clean code commit 上重新生成一次正式 capture。

## 5. Gate 膨胀发现

对账同时产生 `688 warning + 9 info`。这些主要来自已盘点但未进入 Stage A owner 闭包的 production/test diagnostic debt、legacy reference、bare artifact pattern candidate 与 projector review candidate。

原始 issue 保留用于审计，普通 gate 已改为按 `observation kind / status / code` 输出稳定聚合。生产 workflow 同时冻结一次 `WorktreeIdentity`，执行一次 scanner capture，reconcile、manifest、renderer 和 replay 均不得再次读取 Git 或源码。

测试级去重也已在 B5 入口完成：B1/B2 原有 8 次同输入正向扫描收敛为每个测试进程一次共享 immutable result fixture；故障注入和临时源码反例仍保持独立，因为它们拥有不同输入和证明目标。聚焦实测中唯一一次完整 scan 约 142 秒，后续消费者直接复用结果。

## 6. 独立审计收敛

独立审计依次发现并关闭了以下 authority 缺口：capture 自定义 required scanner、重复 scanner ID、伪造 envelope digest、错误 catalog schema、source/evidence revision 漂移、adapter repository 身份缺失，以及 CLI 三次读取 worktree identity。最终 `stage_b_b3_b4_audit_05` 给出 `CODE PASS`。

## 7. 尚未关闭的发布项

- clean code commit 上生成 PUBLISHED capture/manifest；
- 复用同一 capture 连续构建两次，验证 payload bytes/digest 一致；
- 提交 `tests/fixtures/compatibility/tilelang-v0.1.12-sm90a-v1.json`；
- 从正式 manifest 生成并提交两份 `docs/generated` 文档；
- B5 唯一一次全仓、wheel 与 public-surface gate。

这些项目需要 clean code commit 的两步发布顺序，不能在当前 dirty implementation worktree 中用 PREVIEW 冒充完成。
