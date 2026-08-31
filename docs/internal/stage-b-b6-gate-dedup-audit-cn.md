# Stage B B6 Gate 去重与执行合同

> 日期：2026-08-31
> 状态：`frozen / ready-for-H200-execution`

## 1. B6 的唯一证明目标

B6 只证明：Stage B 的 catalog/inventory 改动没有破坏两个已经冻结的真实 H200
端到端案例。它不是新的性能精度实验，也不重新证明 B5 已经闭合的 CPU、发布或安装合同。

正式案例只有两个：

1. GEMM；
2. persistent Attention。

每个案例只允许调用一次最深入口
`experiments/reproducers/gate_vnext_phase3_schedule.py`。该入口在同一个进程内依次完成：

```text
构造真实 TileLang PrimFunc
  -> Phase 1 semantic extraction
  -> TileLang fresh compilation
  -> Phase 2 physical overlay + assertions
  -> Phase 3 schedule resolution + assertions
  -> strict codec round-trip
  -> summary JSON
```

因此，不再分别运行 Phase 1、Phase 2 gate。分别运行只能重复构造、编译和验证同一案例，
不会产生新的独立证据。

## 2. B5 证据只消费、不重跑

B6 直接引用 B5 已保存的以下证据：

- 427 tests、11 dependency skips 的正式 full suite；
- 单次 PUBLISHED capture、零扫描 replay 与 reconciliation；
- compatibility manifest 与 generated docs；
- wheel build、fresh install、package-local scan、strict load 和 CLI help；
- catalog completeness、public facade 与 Stage B changed-path lint/compile gate。

B6 禁止再次运行：

- full suite；
- catalog completeness；
- PUBLISHED inventory capture；
- manifest deterministic replay；
- generated docs check；
- wheel build/install/package scan；
- 单独的 Phase 1 或 Phase 2 H200 gate。

## 3. 运行前身份合同

两项案例开始前只记录一次：

- adapter 完整 Git revision 与 clean/dirty 状态；
- TileLang 完整 Git revision 与 clean/dirty 状态；
- TileOps/Attention fixture 完整 Git revision与 clean/dirty 状态；
- GPU name、UUID、driver 与当前锁频状态；
- CUDA toolkit、Python、PyTorch 与 TileLang 版本；
- conda/venv 环境名及 import origin。

若 183 不可用，可以切换到 101 的 H200；但两个案例必须在同一台机器、同一个软件环境中完成。
环境切换必须重新记录整份身份，不能把两台机器的结果拼成一个 gate。

## 4. 唯一执行命令

以下是逻辑命令；远端工作目录和 Python 可执行文件由身份记录绑定：

```text
python -m experiments.reproducers.gate_vnext_phase3_schedule \
  --case gemm \
  --device 0 \
  --artifact-dir <unique-run-root>/artifacts \
  --output <unique-run-root>/gemm-summary.json

python -m experiments.reproducers.gate_vnext_phase3_schedule \
  --case persistent_attention \
  --device 0 \
  --artifact-dir <unique-run-root>/artifacts \
  --output <unique-run-root>/persistent-attention-summary.json
```

`TileLangCompiler(cache_dir=None)` 是生产 gate 的强制设置；两个 summary 都必须满足：

```text
fresh_compilation = true
cache_hit         = false
strict_round_trip = true
```

每次运行使用全新的 artifact directory。不得通过复制旧 binary、source hash、bundle 或 summary
制造通过结果。

## 5. 冻结的结构断言

Phase 2 与 Phase 3 的详细断言由同一个脚本内的 versioned case contract 执行，summary 只保存审计摘要。

| Case | Phase 2 counts | Phase 3 counts |
|---|---|---|
| GEMM | `(2,1,1,5,9,3,1,0,2,2,2,2)` | `(20,1,6,0,0,3,31,1,2,3)` |
| persistent Attention | `(2,1,1,10,9,4,0,0,2,3,3,2)` | `(234,4,239,8,8,2,354,3,3,1)` |

Phase 3 counts 的字段顺序为：phase、actor、dependency、state、carry、pipeline buffer、
execution region、periodic annotation、accepted binding、unresolved thread group。

预期 Phase 3 diagnostics：

- GEMM：`VNEXT_RESOLVED_SCHEDULE_PARTIAL`；
- persistent Attention：`VNEXT_ACCESS_ORDER_UNRESOLVED`、
  `VNEXT_PERIODIC_PROJECTION_UNRESOLVED`、`VNEXT_RESOLVED_SCHEDULE_PARTIAL`。

这些 `partial/unresolved` 是已知且显式保留的保守边界，不允许为了 gate 变绿而删除或降级。

## 6. 产物与审计

B6 保存：

- 一份环境身份记录；
- 两份 summary JSON；
- 两个 fresh compilation artifact directory；
- stdout/stderr 原始日志；
- 一份 B6 实施报告。

完成后开启全新的独立只读审计 session。审计只消费 B5/B6 已保存产物与对应代码，不重新运行
full suite、inventory、wheel 或 GPU gate。发现真实 blocker 时才回到相应最小 gate 修复。

## 7. 不阻塞 B6 的开放问题

以下事项继续记录，但不扩张 B6：

- B2 bounded static analysis 未宣称覆盖任意 Python 动态语义；
- permanent-test scanner 的同进程跨 checkout `sys.modules` 隔离；
- 全仓 165 项既有 Ruff debt；
- 将外部 TileLang source provider 进一步产品化；
- 性能数值精度、CUPTI 对齐与新的 calibration 工作。
