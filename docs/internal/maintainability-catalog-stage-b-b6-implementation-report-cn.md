# Stage B B6 H200 非回归报告

> 日期：2026-08-31
> 状态：`CODE PASS`

## 1. 结论

B6 按[去重与执行合同](stage-b-b6-gate-dedup-audit-cn.md)只运行了两个最深 Phase 3
入口：GEMM 与 persistent Attention。每个入口内部一次性覆盖 semantic extraction、fresh TileLang
compilation、physical overlay、schedule resolution、case assertions 与 strict codec round-trip。

两个案例均通过：

| Case | Fresh compile | Cache | Phase 2 counts | Phase 3 counts | Result |
|---|---:|---:|---|---|---|
| GEMM | yes | miss | `(2,1,1,5,9,3,1,0,2,2,2,2)` | `(20,1,6,0,0,3,31,1,2,3)` | PASS |
| persistent Attention | yes | miss | `(2,1,1,10,9,4,0,0,2,3,3,2)` | `(234,4,239,8,8,2,354,3,3,1)` | PASS |

B6 没有运行单独的 Phase 1/2 命令，也没有重跑 full suite、inventory、manifest、generated docs、
wheel 或 package scan。

## 2. 环境与源码身份

运行机器为 183 的 `hd03-gpu2-0031`，使用 GPU 7：

```text
NVIDIA H200
UUID        GPU-160d0aba-9b26-a565-59df-5389abc56d51
driver      595.71.05
observed    P0, SM 1980/1980 MHz, memory 3201 MHz
CUDA        13.2 toolkit
Python      3.12.13
PyTorch     2.10.0+cu129, runtime CUDA 12.9
TileLang    0.1.12
```

由于服务器网络受限，三份 source 均由本机 clean Git revision 通过 `git archive` 中转：

- adapter：`754f2f9`；
- TileLang：`2d63708c8ad57196051c4636a1167c5453c73a48`；
- TileOps：`f4e9c3ffa6aea1fc5d3ac4bb90f698591242414e`。

adapter 与 TileOps 的 import origin 均来自本轮独立快照。TileLang 复用了服务器既有 H200 build；其核心
`tilelang/` 源码与固定 archive 比较没有内容差异。旧 build tree 裁掉了 docs、examples、testing 等非编译目录，
因此本报告不将该目录伪称为 clean Git worktree，而是记录 archive revision、archive digest 与运行 build 的来源。

## 3. GEMM

结果摘要：

```text
fresh_compilation       true
cache_hit               false
strict_round_trip       true
coverage_state          partial
phase_count             20
actor_roles             generic
dependencies            6
pipeline_buffers        3
execution_regions       31
periodic_annotations    1
facts_digest            4d390767ebc200d9a08c18757a93fafbfcc7e2451f9fba6341d20c5b92ba4ad0
source_hash             40be2fa2909994876425cdf0a6b7b3c68a617a459f678801090f84605f474caa
binary_hash             0d212d77aa78a9d2220367e0cdf5bf953806ba83228a9fcb7c6fc12fd6f263ac
```

唯一保留的 Phase 3 diagnostic 为 `VNEXT_RESOLVED_SCHEDULE_PARTIAL`，与冻结合同一致。

## 4. Persistent Attention

测试通过 TileOps `GroupedQueryAttentionPrefillFwdOp` 执行真实 op 并验证只捕获到一个 TileOps kernel：
`GQAFwdWsPersistentCausalKernel`，配置为 `block_m=128, block_n=128`。

```text
fresh_compilation       true
cache_hit               false
strict_round_trip       true
coverage_state          partial
phase_count             234
actor_roles             generic, consumer, consumer, producer
dependencies            239
states/carries          8 / 8
pipeline_buffers        2
execution_regions       354
periodic_annotations    3
facts_digest            888594317fedb701cd6937c5d7319699ed187d02319cec46bea8fd6fa813e7b4
source_hash             c5c0e5986ca4e3fa4d1bba1276af84941ed7fd4927760279471f13b018badf8e
binary_hash             d8f1a1f3ad4c161d14133ccba68f7679a910ca478cb91092d2ba4c183239b0ae
```

冻结 diagnostics 为：

- `VNEXT_ACCESS_ORDER_UNRESOLVED`；
- `VNEXT_PERIODIC_PROJECTION_UNRESOLVED`；
- `VNEXT_RESOLVED_SCHEDULE_PARTIAL`。

它们是保守边界，不是 gate failure；本轮没有为了通过而删除或降级。

## 5. 证据保留

可审阅的最小结果已合并为
[`artifacts/vnext-real-kernel-regression-v1.json`](../../artifacts/vnext-real-kernel-regression-v1.json)。
该文件不包含私有绝对路径、generated CUDA、cubin 或原始 compiler log，只保存：

- 环境和 source archive 身份；
- 两个 case summary；
- Phase 2/3 已执行的冻结断言；
- summary/log/source/binary digest。

generated CUDA、cubin、原始 summary 与日志保存在未跟踪证据目录，供本轮独立审计按 digest 对照。

## 6. 结论边界

B6 证明的是：Stage B catalog/inventory 变更没有破坏 GEMM 与 persistent Attention 的 vNext
真实 kernel 抽取、physical binding 和 schedule graph 结构。

B6 不证明：

- 预测 latency 与 CUPTI 的误差；
- 任意 TileOps kernel 都已覆盖；
- B2 能解释任意动态 Python；
- 所有 `partial/unresolved` 已经消除。

## 7. 独立审计

全新只读 session `stage_b_b6_independent_audit_01` 给出 `CODE PASS`：

- 八个原始文件的 SHA256 与最小 JSON 全部一致；
- 三个 source archive 内嵌 revision 均与报告一致；
- 入口代码确实调用 Phase 2 assertions、Phase 3 counts/diagnostics 与 strict round-trip；
- `cache_dir=None`、cache-hit hard failure 和 Attention 单 kernel boundary 均被核实；
- TileLang runtime build caveat 与 tracked/untracked artifact 边界表述诚实。

审计保留两个非阻塞问题：以后可单独保存 TileLang 核心源码 diff 的离线输出；并可让 gate 显式拒绝
`python -O`，避免 Python `assert` 被关闭。它们不改变本轮 B6 结构非回归结论。

随后全新 session `stage_b_final_aggregate_audit_01` 对 clean HEAD 的 B0–B6 提交链、manifest、
generated docs、B6 原始证据、accepted B2 boundary 与 gate 去重进行汇总审计，同样给出 `CODE PASS`。
