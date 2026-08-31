# Stage B B5 Gate 报告：去重与发布前证据

> 日期：2026-08-31
> 状态：`preliminary / code commit required before formal publication gate`

## 1. Gate 去重结果

Stage B 的真实源码正向检查现在只有一个 test-harness authority：

```text
real_source_inventory_results()        # process-scoped, in-memory, immutable
  -> default registry scan_all()       # 每个测试进程一次
  -> B1 ownership/count consumers
  -> B2 diagnostic consumers
  -> B2 symbol/projector consumers
  -> B2 legacy consumers
```

原来 B1 的三次全 registry scan，加上 B2 diagnostics、symbols/projectors、legacy 的五次同输入扫描，已收敛为一次。故障注入与临时源码用例不共享结果，因为它们具有不同输入和证明目标。fixture 不使用磁盘缓存，不参与正式 capture identity。

生产 workflow 另有独立预算合同：一次 `WorktreeIdentity`、一次 scanner capture、下游 reconcile/manifest/render/replay 零扫描。

## 2. Preliminary evidence

第一次 5-consumer 聚焦 gate：

```text
唯一真实 scan             约 142 s
消费者结果                4 passed + 1 wrong scanner-ID test error
```

错误 ID 已由 registry 静态 identity 修正为 `builtin.declared_symbols_and_projectors`。没有为字符串修正额外重复真实扫描；后续全套已验证该 consumer 通过。

第一次全仓尝试：

```text
424 tests
410 passed
3 CLI worker errors
11 skipped
wall time 184.441 s
```

该命令漏设开发态必须的 `PYTHONPATH=src`。父进程因早期测试修改 `sys.path` 能继续运行，但三个隔离 worker 无法 import adapter；这是无效 gate invocation，不记作 full-suite PASS。正确环境下对三项 CLI 用例的定向复核为 `3/3 passed`，wall time `1.292 s`。

因此当前证据只能表述为：

- inventory session fixture 在全套中只执行一次，相关 B1/B2 consumers 全部通过；
- 除三个 CLI errors 外，其余结果为 410 passed、11 expected environment/dependency skips；
- 三项 CLI failure 已证明是 gate 环境问题，正确环境下通过；
- 尚未执行一轮环境正确的正式 full-suite gate。

轻量发布前 gate 已通过：

```text
catalog completeness       valid=true, zero issues
catalog snapshot digest    sha256:9237ec4b6e949e9bb3c833dd835d254fdbcc1a54fce9045e1589e64f7c102928
public facade              7 stable exports, 4/4 tests passed
inventory import boundary  public facade subprocess does not load catalog.inventory
gate-budget contracts      2/2 passed
```

全新独立审计 `stage_b_b5_precommit_audit_02` 已给出 `CODE PASS`。审计确认共享 fixture 只服务五个同输入正向消费者，临时源码与故障注入仍独立；对象递归不可变，无磁盘或跨进程缓存；生产 workflow 与 public import 边界均符合预算合同。

## 3. 尚未完成

1. 用户授权后提交已通过 pre-commit audit 的 B0–B5 code commit；
2. 在 clean commit 上以显式 `PYTHONPATH=src` 执行唯一一次正式 full suite；
3. 生成 PUBLISHED capture、compatibility manifest 与两份 generated docs；
4. wheel clean-install 后执行 capture/load/docs-check；
5. public API/export surface 与 catalog completeness gate；
6. B5 全新独立审计。

正式 B5 artifact 完成后，B6 只运行 GEMM 与 persistent Attention H200 回归，不重复 CPU/full-suite/wheel gate。
