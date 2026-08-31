# Stage B B5 Gate 报告：正式发布证据与安装态验证

> 日期：2026-08-31
> 状态：`B5 CODE PASS / artifacts published`

## 1. 发布基线

Stage B 代码分为三个 clean commit：

```text
fbf84d1  feat: add Stage B inventory and compatibility manifest
c5d0ec1  fix: make inventory publication context independent
958446d  fix: clear stale manifest on publication rejection
```

正式 manifest 绑定第三个 commit 的完整 revision
`958446d04790e0ae5e724dd922d918a70bdfa41f`，并绑定 TileLang
`2d63708c8ad57196051c4636a1167c5453c73a48`。两侧 capture 前均为 clean worktree。

## 2. Gate 去重

测试进程中的真实源码正向检查只有一个 authority：

```text
real_source_inventory_results()        # process-scoped, immutable
  -> default registry scan_all()       # 每个测试进程一次
  -> B1/B2 positive consumers          # 只读复用
```

synthetic、fault-injection 与临时源码用例不共享结果，因为输入和证明目标不同。生产 workflow 每次只建立一个
`WorktreeIdentity`、执行一次 scanner capture；reconcile、manifest、render 和 replay 均不再扫描。

## 3. 正式全仓 Gate

修复后的最终命令显式设置开发态 `PYTHONPATH=src`：

```text
Ran 427 tests in 192.232s
OK (skipped=11)
```

11 项 skip 均为本地未安装 TileLang 的既有 dependency skip。最终结果包含两项新增回归：

1. permanent-test scanner 在仓库外 cwd、仅 `PYTHONPATH=src` 的新进程中仍能从
   `InventoryContext.adapter_repository_root` 发现并执行 11/11 tests；
2. PUBLISHED manifest 被拒绝时，workflow 仍携带唯一一次 capture/reconciliation，CLI 会先保存诊断产物，
   不再为查错重复扫描。

此前一次漏设 `PYTHONPATH=src` 的 410 passed / 3 CLI errors / 11 skipped，以及修复前的 425-test 结果，均只作为
诊断历史，不冒充最终 gate。

## 4. PUBLISHED capture 与 manifest

固定 TileLang checkout 上的最终正式 capture：

```text
capture_scan_passes      1
scanner_runs             9
observations             835
matched                  138
reconciliation errors    0
wall time                166.436 s
capture digest           sha256:fd3377475ec6793f3abb8ad5b5401cb8b95cd81cc2508d8502aa63b75430b99f
manifest digest          sha256:d81e1bced5cb3f2770c65a3078aa5839be8b9fe82c44617ab7c8958ecc683c4f
```

permanent-test scanner 为 `complete`，11/11 claims 均 `runtime_discovered=true`、`runtime_passed=true`。报告保留
9 条 info 与 688 条 warning 债务；发布规则只要求零 error，没有删除、降级或隐藏这些 observation。

同一 capture 进行了两次零扫描 replay，使用不同 envelope timestamp：

```text
capture_scan_passes      0 / 0
manifest payload         identical
manifest digest          identical
generated docs           identical
docs --check             pass
require_published load   pass
```

正式 fixture：
`tests/fixtures/compatibility/tilelang-v0.1.12-sm90a-v1.json`。两份人工可读派生文档位于
`docs/generated/`。

## 5. 首次发布拒绝及系统修复

第一次 PUBLISHED capture 正确拒绝了 11 个 permanent-test payload drift 和 1 个 required-scanner failure。根因是
scanner 依赖调用进程的 cwd 恰好使 `tests.*` 可导入；全仓 unittest 环境掩盖了这个隐含条件。

修复没有给 CLI 添加临时路径 hotfix，而是：

- 以 `InventoryContext.adapter_repository_root` 作为测试导入 authority；
- 恢复调用前的 `sys.path`，不向后续 scanner 泄漏环境；
- 核验 runtime method 的源码文件正是静态 claim 所属文件；
- 用结构化 `InventoryWorkflowPublicationError` 保存失败 capture/report；
- 增加仓库外 cwd 与失败证据保留合同测试。

终审 session `stage_b_b5_final_audit_03` 随后发现第二个失败路径：复用同一 output directory 时，本次 publication
rejection 会留下上一次成功的 `compatibility-manifest.json`。`958446d` 将 rejection 落盘集中到唯一 writer：

- 写失败 capture/report/summary 前只删除 output directory 下精确的 manifest 文件；
- 删除失败立即硬失败，不继续制造貌似闭合的失败目录；
- 回归测试预置 stale manifest，要求最终文件集合恰好为 capture/report/gate-summary；
- `manifest_digest=null` 与 `publication_error` 必须写入 summary；
- 另测 manifest 路径不可删除时必须失败。

全新复审 session `stage_b_b5_final_audit_04` 对该修复给出 `CODE PASS`。最终 manifest 因代码 HEAD 变化，从
`958446d` 的独立 clean temporary worktree 重新权威 capture；没有手工改写 revision 或复用旧 envelope。

## 6. Wheel clean-install Gate

标准 `build/setuptools/wheel` 专用 build venv 构建：

```text
tilesight_for_tilelang-0.2.0-py3-none-any.whl  388557 bytes
```

随后安装到另一个 fresh venv；工作目录、`PYTHONPATH` 与 import origin 均不包含 adapter source checkout。结果：

```text
status                    WHEEL_PASS
import origin             fresh venv site-packages
package-local scanners    6 complete
installed observations    612
published manifest load   pass
generated docs --check    pass
CLI --help                pass
manifest digest           sha256:d81e1bced5cb3f2770c65a3078aa5839be8b9fe82c44617ab7c8958ecc683c4f
```

wheel capture 只运行 semantic handler、physical extractor、artifact provider、production diagnostic、declared
symbol/projector 与 legacy-reference 六个 package-local scanner。permanent tests、test expectations 与 pinned TileLang
locator 是 external release evidence，不伪装成 wheel 内置内容。完整 manifest/load/docs 验证显式消费本轮发布 artifact，
不存在 source-tree fallback。

`958446d` 只修改 maintainer reproducer、测试与内部文档，不改变 wheel 内 package 文件；因此不重复 build/install 或
612-observation installed scan。现有 fresh venv 在 `python -I` 下对最终 958446d capture/manifest/docs 做零扫描
strict replay，adapter revision 与新 digest 均匹配。

## 7. 轻量既有 Gate

```text
catalog completeness       valid=true, zero issues
catalog snapshot digest    sha256:9237ec4b6e949e9bb3c833dd835d254fdbcc1a54fce9045e1589e64f7c102928
public facade              7 stable exports
inventory import boundary  public facade import does not load catalog.inventory
```

Stage B changed paths 的 Ruff、compileall 与 `git diff --check` 均通过。全仓无范围 Ruff 扫描仍报告 165 项既有
lint debt，分布于旧 experiments/tests/非 Stage B 模块；本阶段不批量改写无关代码，也不把该结果表述为新增回归。

## 8. B5 闭环状态

fixture、generated docs 与本报告已由独立 artifact commit `754f2f9` 提交。随后 B6 按
`stage-b-b6-gate-dedup-audit-cn.md` 只运行 GEMM 与 persistent Attention H200 fresh-compile
非回归，没有重复 full suite、PUBLISHED capture、wheel 或独立 Phase 1/2 gate；B6 证据提交为
`a890a97`。

Stage B 最终审计通过后，提交链已由用户明确授权 push 至 `origin/main`（截至 `eff0348`）。
