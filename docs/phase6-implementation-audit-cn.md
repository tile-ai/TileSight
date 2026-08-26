# Phase 6 实现与 Claude 审计交接

> 状态：2026-08-26 Claude 已通过 Phase 6 实现验收；其 commit 前补强项已实现并复验，尚未
> commit/push。
>
> 设计基线：[`phase6-cli-and-vertical-regression-design-cn.md`](phase6-cli-and-vertical-regression-design-cn.md)
> v0.4。前次设计审计与维护者回应：
> [`phase6-design-audit-response-cn.md`](phase6-design-audit-response-cn.md)。

## 1. 结论

Phase 6A/6B/6C 已完成：公开 Python API 具备稳定错误边界和产物后置验证；新增的 CLI 只是
`profile(...)` 的 worker 入口；GEMM、elementwise/reduction、softcap Attention 三类真实 TileLang
文件入口在 183 锁频 H200 上全部打通。最终权威测试为：

```text
Ran 118 tests in 11.336s
OK
```

该次测试显式设置 TileSight source/python，因此 0 skip。最终 wheel 安装到不含 adapter source
`PYTHONPATH` 的独立 venv 后，console entry、pack discovery、真实 GEMM、artifact log 均通过。

本阶段没有修改 graph dependency、scheduling 或 latency 公式。唯一与 cost 核心对象相邻的改动是把
TileSight 实际绑定后的 `CostCompositionReport` fidelity 汇总回公开
`outcome.coverage.cost`；它不改变任意 phase Timing 或 estimate，只修复此前
`context_deferred` 导致 CLI 无法诚实显示 capacity/unresolved 的问题。

## 2. 实现分层

### 2.1 Phase 6A：错误合同与后置条件

主要文件：

- `models.py`：report schema 升到 `0.3`；`Diagnostic.boundary` 成为公开可选字段，使用开放的 dotted
  namespace 语法而不是 enum；
- `errors.py`：集中 adapter-owned fallback code、typed resource exhaustion 判断、异常 evidence 截断；
- `entry.py`：factory 必填参数由 `inspect.Signature` 结构判断，不再解析 `TypeError` message；
- `compiler.py`：第三方 message 不再决定错误类别；空 generated CUDA 被视为 `ARTIFACT_INVALID`；
- `device.py`：显式 device query 失败为 error evidence；
- `api.py`：entry/semantic/compile/physical/device/calibration/lowering/model 状态传播收口；
- `outcome.py`：II、lower bound 和 estimate 必须 finite 且满足正值/非负值约束；
- `report_validation.py`：验证 schema、stage 唯一性、requested/status 合法性，并从 stages 重算
  `overall_status`。

冻结的兜底 error code：

```text
USER_INPUT_INVALID
EXTERNAL_COMPONENT_FAILED
ENVIRONMENT_UNAVAILABLE
UNSUPPORTED_STRUCTURE
ARTIFACT_INVALID
INTERNAL_INVARIANT_VIOLATION
RESOURCE_EXHAUSTED
WORKER_TERMINATED
```

`RESOURCE_EXHAUSTED` 只接受 typed `MemoryError`、CUDA/torch typed OOM、
`ENOSPC/ENOMEM/EDQUOT`；`RuntimeError("CUDA out of memory")` 和未知 SIGKILL 不按字符串猜测。

已验证的状态传播示例：`--device 99` 时 semantic、compile 和 generated-CUDA physical facts 保留；
physical stage 为 `partial`，device 为 null，整体为 `partial`，diagnostic 为：

```text
DEVICE_QUERY_FAILED @cuda.device_query severity=error
```

CUDA 中恢复出的 physical block 仍为 `[256, 1, 1]`，说明“保留可信事实”和“如实降级状态”同时成立。

### 2.2 Phase 6B：纯 CLI 与 worker protocol

新增文件：

- `cli_contracts.py`：worker protocol `1.0`、私有 failure schema、request field allowlist、canonical JSON、
  原子 JSON/bytes writer；
- `cli_worker.py`：读取 request，调用唯一公开 `profile(...)`，验证并原子写 report；
- `cli.py`：argparse/controller、短生命周期 worker、退出矩阵、bounded byte log；
- `cli_render.py`：无副作用 human/JSON renderer；
- `pyproject.toml`：`tilesight-tilelang = tilesight_for_tilelang.cli:main`。

数据通道只有：

```text
controller --request.json--> worker
controller <--atomic report.json-- worker       # 唯一公开成功数据
controller <--atomic failure.json-- worker      # 仅顶层无法形成 report
controller <--opaque bounded bytes-- stdout/stderr pipe
```

worker 的 stdout/stderr 合并后以 bytes 持续 drain，内存只保留最后 1 MiB；默认最多向 stderr 展示
16 KiB。日志不参与 error code、stage status 或模型计算。测试已覆盖用户 `print`、非 UTF-8 bytes、
合法 report 后 worker 非零退出、损坏 report 和私有 failure protocol。

显式 `--artifact-dir` 会把 bounded raw tail 原子写为 `cli-worker.log`；这是敏感诊断产物。worker 是
FFI/全局状态隔离，不是权限沙箱。

退出码已冻结：

| code | 合同 |
|---:|---|
| 0 | 合法 report + complete |
| 1 | 合法 report + partial |
| 2 | usage/JSON error，worker 未启动 |
| 3 | 合法 report + failed |
| 4 | worker/protocol/output/artifact-log failure |
| 130 | interrupt |

### 2.3 Cost fidelity 可观测性修正

`ContextualCompositeCostOracle` 在 TileSight 绑定 full/tail context 前无法给最终 coverage，所以早期
`ProfileOutcome.coverage.cost` 只能是 `context_deferred`。但模型完成后，oracle audit sink 已拥有一一
对应的 `CostBindingPlan` 与 `CostCompositionReport`。本阶段从该既有事实产生：

```text
outcome.coverage.cost
  accounting = unique_phases_cross_wave_fidelity
  exact_count
  mixed_evidence_count
  capacity_bound_count
  synthetic_contract_count
  unresolved_count
  by_wave[]
  evaluation_counts
```

顶层 human 数量以 unique phase 为单位；同一 phase 在 full wave 为 exact、tail 为 capacity 时，顶层按
mixed 统计；任一 context unresolved 时则按 unresolved 统计。这样既不把 tail fallback 掩盖成 exact，
也不丢失“不同 context 使用了不同质量”的信息。`by_wave` 和 `evaluation_counts` 保留全部 solver
context 证据。binding/composition 数量不一致会成为
`ARTIFACT_INVALID @adapter.cost_resolve`，不会静默截断。

### 2.4 Phase 6C：import-safe specimens

新增：

- `examples/elementwise_reduction_kernel.py`；
- `examples/softcap_attention_kernel.py`；
- `examples/configs/*.json`；
- `tests/test_phase6_specimens.py`。

specimen 只定义 factory，不在 import 时加载 TileLang、分配 GPU、打印或解析 argv。测试验证了无 TileLang
环境下的 import safety 和显式 shape contract。它们没有进入 router/component registry 成为
family-specific 规则。

## 3. 183 权威环境

```text
host              183.166.183.33:40031
GPU               NVIDIA H200, CUDA_VISIBLE_DEVICES=2
SM clock          1500 MHz locked
Python env        /home/ang.gao/miniforge3/envs/tilesight-tl012
TileLang          0.1.12
TVM               0.25.dev0
TileSight         Hamerlate/TileSight 48e4158459bee5df830ae4ab7dda541edaa3dc4d
adapter report    schema 0.3
worker protocol   1.0
calibration pack  h200-sm90a-1500mhz-v2
manifest digest   9d8641e2993f6a5776a332deb528d55f83afd065d64b368f6f1abf1efb4ffa94
```

全量命令显式启用 TileSight official new-API contract tests：

```bash
CUDA_VISIBLE_DEVICES=2 \
TILESIGHT_SOURCE_ROOT=<TileSight checkout> \
TILESIGHT_PYTHON=<tilesight-tl012 python> \
PYTHONPATH=<adapter src>:<TileSight checkout> \
python -m unittest discover -s tests -q
```

结果：118/118，0 skip。

## 4. 三类 vertical gate

### 4.1 GEMM

```text
entry             examples/official_gemm_kernel.py:build_kernel
shape             M=128, N=16896, K=8192
schedule          block=128x128x32, stages=3, semantic threads=128
facts digest      391028b03e21594d2fa05d6ae6167c66d7e683b1fa84e3024437ae65c6ff6d91
semantic          6/6 decoded: fill 1, copy 4, matmul 1
physical block    256x1x1
physical          producer 128t/24r, consumer 128t/240r, WGMMA SS
cost phases       exact 2, mixed 1, capacity 3, unresolved 0
status            complete
model body        99.436656 us
model total       101.436656 us
Phase 5 CUPTI     105.019 us body
```

这里的 cost 数是六个 unique graph phase 的跨-wave fidelity 分类，不是“三个 calibration entry 均匹配”
的计数。数值仍与 Phase 5 相同，本阶段没有改 latency。

### 4.2 Elementwise/reduction

```text
semantic          4/4 decoded: copy 2, elementwise 1, reduction 1
opaque/unknown    0/0
facts digest      f81027e38768a8ac67a65ac354603b7faa9c50c3d31676e19854b03f97bc3512
physical block    128x1x1
capacity mode     complete, capacity 4, unresolved 0
capacity timing   body 1.049484 us, total 3.049484 us
strict mode       partial, unresolved 4, estimates=[]
```

capacity timing 只验证 generic DAG/contract 可执行，不声明 CUPTI accuracy。

### 4.3 Softcap Attention

```text
semantic          23/23 decoded
ops               copy 7, fill 4, elementwise 8, matmul 2, reduction 2
periodic loops    1
loop carries      scores_max, logsum, acc_o
facts digest      604dcec0596e8eb8f327236cb1b91d767a5e700ad425b7c3b7710ad85a367add
physical block    256x1x1
thread groups     producer 128t/24r, consumer 128t/240r
QK fingerprint    WGMMA shared_shared 64x64x16
PV fingerprint    WGMMA register_shared 64x64x16
capacity mode     complete, capacity 23, unresolved 0
strict mode       partial, capacity 2, unresolved 21, estimates=[]
```

capacity mode 的 6.072 us body / 8.072 us total 只是当前自动 graph 的 capacity-bound contract output，
不是 Phase 5 双 consumer-WG/CUPTI point prediction；`resource_order_status=unconstrained` 且
`physical_attainability_validated=false`。本 gate 证明 softcap 插入后 primitive graph、carry、SS/RS 和
generic TileSight DAG 路径仍成立，没有 whole-kernel Attention classifier。

## 5. Python API / CLI 单路径等价

为排除两次 ptxas 重编译的非确定 binary/log，gate 使用同一 verified compile cache，使两个入口都命中
相同 artifact；只删除明确的运行时字段：

```text
analysis_provenance.analysis_timestamp_utc
analysis_provenance.analysis_duration_s
stages[*].duration_s
```

结果：

```text
normalized_equal = true
API facts digest  = 391028b03e21594d2fa05d6ae6167c66d7e683b1fa84e3024437ae65c6ff6d91
CLI facts digest  = 391028b03e21594d2fa05d6ae6167c66d7e683b1fa84e3024437ae65c6ff6d91
API/CLI estimates = identical
```

补充观察：不使用 cache 而分别调用两次 ptxas 时，CUDA source hash、facts 和 estimate 相同，但 cubin
binary hash 与 compile-time log 会变化；这来自外部编译产物非确定性，不应通过递归删除任意差异来掩盖。

## 6. Wheel gate

最终 wheel：

```text
tilesight_for_tilelang-0.2.0-py3-none-any.whl
```

安装环境：

```text
/home/ang.gao/workspace/phase6-review-wheel-venv-20260826
```

该进程的 `PYTHONPATH` 只包含 TileSight checkout，不包含 adapter `src`。验证：

- `tilesight-tilelang --help` 成功；
- adapter 从 venv `site-packages` 导入；
- pack discovery 返回 v1、v2；
- 真实 GEMM complete，99.437 us body；
- fidelity 为 exact 2 / mixed 1 / capacity 3 / unresolved 0；
- `--artifact-dir` 生成 302-byte bounded `cli-worker.log`；
- `--output-file` 生成 schema 0.3 完整 JSON。

## 7. 测试覆盖

本阶段新增/扩展的主要测试：

- open boundary namespace 与 report schema/status recomputation；
- typed resource exhaustion 与 message-independent compiler classification；
- empty CUDA/numeric TileSight artifact postconditions；
- semantic failure、device query failure和高层 request failure传播；
- worker request/failure protocol、atomic writer、bounded byte tail；
- Windows `FILE:FUNCTION`、inline/`@FILE` JSON、NaN rejection；
- noisy/non-UTF8 worker stdout purity；
- valid report + nonzero worker exit、corrupt report；
- human fidelity、contextual composition coverage、diagnostic deduplication；
- 三个 import-safe specimen；
- 原有 Phase 0–5、official TileSight DAG、GEMM/Attention artifact gates。

本地无 TileLang 环境：118 tests，114 passed、4 个明确 skip。183 完整依赖环境：118/118，0 skip。

## 8. 文档交付

- 本文：实现证据与审计入口；
- [`cli-user-guide-cn.md`](cli-user-guide-cn.md)：quickstart、CLI reference、退出码、错误模型、迁移、
  troubleshooting、安全边界；
- [`architecture-workflow-cn.md`](architecture-workflow-cn.md)：补充 CLI/worker 组件职责；
- README：最小命令和 Phase 6 当前 gate；
- v0.4 设计稿状态更新为“已实施并通过首轮实现审计”。

## 9. Claude review 补强闭环

首轮实现审计通过后提出的 commit 前补强项均已实现：

1. **Cost coverage 语义收紧**：顶层计数明确采用
   `unique_phases_cross_wave_fidelity`。一个 unique phase 的任一 wave context 未解析即计入
   `unresolved`；不同 context 分别为 exact/capacity 等不同 fidelity，或 component 自身包含混合证据，
   统一计入 `mixed`；只有所有 context fidelity 相同，才进入 exact/capacity/synthetic 对应桶。
   `by_wave` 与 `evaluation_counts` 保留逐 context 证据，不把顶层展示计数误解成 solver 调用次数。
2. **Report 后置条件补全**：model complete 时必须存在 complete outcome、非空 estimates，以及 finite、
   non-negative 的数值和正的 `kernel_body`；cost 计数必须为非负整数且不超过 unique phase 数；complete
   model 不允许 unresolved；strict + unresolved 必须降为 partial/failed；未请求 stage 不允许
   partial/failed。`overall_status` 始终由 stages 重算。
3. **Worker 组合边界补全**：新增 truncated/corrupt report、report 与 failure 同时存在、artifact log
   不可写，以及超过 1 MiB 后最终落盘文件仍受界等测试。双文件属于 protocol violation；合法 report
   不因日志落盘失败而从 stdout 消失，但 controller 以 code 4 表达输出/诊断产物失败。
4. **静态架构审计**：AST gate 保证 controller 不导入 TileLang、TileSight、API、compiler、graph、
   calibration、workload 或 backend 分析层；另一 AST gate 禁止生产代码以 exception message/args
   作为 `if`/`while`/条件表达式的分类依据。源码搜索未发现 family-name automatic router；保留的
   GEMM 显式实验 API 不参与 CLI 自动分流。
5. **版本关系写明**：package `0.2.0`、report schema `0.3`、worker protocol `1.0` 独立演进；当前
   controller 精确接受 schema `0.3` / protocol `1.0`，不宣称任意前后版本兼容。protocol major 用于
   transport、request/file ownership 或退出语义的不兼容变化。

复验结果：本地 118 tests（114 passed、4 dependency skips）；183 锁频 H200 118/118；纯 wheel
GEMM gate complete；verified cache 下 Python API 与 CLI 除运行时字段外 `normalized_equal=true`。

## 10. 已知边界与非目标

- Attention 自动路径仍未恢复双 consumer-WG realized actor/order；
- elementwise/reduction、softmax 等 primitive calibration 未补齐，strict 如实 incomplete；
- GEMM 约 4–6 us 固定 boundary 低估仍只记录；
- TileOps 全仓 census/decoder coverage 是下一阶段；
- worker 无 timeout，未知 termination 使用 `WORKER_TERMINATED`；
- worker 不是不可信 Python sandbox；
- report schema 已升到 0.3，package version仍为 0.2.0；这是有意保持 v0.2.x compatibility，旧
  `profile_tilelang_kernel(PrimFunc)` 仍存在且警告将在 package v0.3.0 删除；
- 全量原始 CLI report 含 generated CUDA/compile log，未提交；只提交最小 vertical summary，避免把大段
  临时/敏感 artifact 纳入仓库。

## 11. 请 Claude 复审的重点

1. 上述五项补强是否完整兑现 review，而非仅在文档层补充；
2. cross-wave mixed 与 strict/unresolved 后置条件是否还存在遗漏组合；
3. worker 双产物、损坏产物和 artifact-log 失败的退出/输出合同是否合理；
4. 两个 AST architecture gate 的约束是否足够稳定，是否会误伤正常 diagnostic evidence；
5. Phase 7 前的 repository cleanup 应保留哪些历史证据、显式实验入口和兼容 API。
