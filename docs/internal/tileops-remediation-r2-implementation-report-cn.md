# TileOps 系统整改 Stage R2 实施报告

> 设计依据：`tileops-scan-systematic-remediation-plan-cn.md` v0.4
>
> 实施范围：float literal bit-pattern codec、canonical call surface registry、call occurrence/effect facts、loop annotation 边界
>
> 非范围：operation-level Work facts、phase 划分、TileSight Work 投影、全仓复扫

## 1. 结论

R2 的 literal/call/effect 合同已落地，并通过本地合同 gate 与 H200 真实 TileOps kernel gate。

- vNext schema 从 `1.34` 升级为 `1.35`；
- 浮点 literal 不再使用 JSON number 表示，而是保存 dtype、category 和原始 bit pattern；
- 每个 TIR/TileLang call 都保存独立 occurrence、callee、args/results、surface resolution 和正交 effect set；
- 已注册 call 的语义与过渡期 `SemanticOperationFact` 投影都来自同一 `CallSurface`；
- 未注册 call 保留 `opaque` effect，不会被洗白成纯算术或零成本；
- `num_stages=1` 保留为 annotation evidence，但不再自动把 finite loop 声明为 pipelined/periodic。

## 2. 交付物

### 2.1 Literal 合同

`FloatLiteralFact` 包含：

```text
dtype
category = finite | positive_infinity | negative_infinity | nan
raw_bits_hex
display_value
literal_fidelity = exact | lossy
```

`raw_bits_hex` 是权威值。它按 dtype bit width 使用固定长度的大端规范化十六进制文本，并在构造时校验 category 与 sign/exponent/mantissa 一致。这使 signed zero、±Inf 和不同 NaN payload 均可 bitwise round-trip。

TVM surface 未提供 NaN 原始 payload 时，事实标记为 `lossy`，不伪称 exact。裸 Python float 不允许进入 vNext JSON-like literal 字段。

### 2.2 Call 合同

`PrimitiveCallOccurrence` 保存：

```text
source occurrence
call_surface_id
callee_identity
argument_expr_ids / argument_fact_ids
result_expr_ids
effect_set
resolution = exact | opaque
```

effect 是正交集合，而非单一枚举：

```text
pure_arithmetic / conversion / sfu
memory_read / memory_write / atomic
control / sync
opaque
```

`semantic_callees.py` 是唯一 production callee/effect 映射源。原独立 extern semantic registry 已删除；例如 `tl::tileops_tanh_approx_f32` 的 semantic opcode 也由 `CallSurface` 提供。

注册表目前覆盖已观测的 TileLang tile-op、barrier/control、TIRX arithmetic/SFU/predicate 与精确 extern surface。新 surface 只能通过该版本化注册表增加，不允许在 extractor 或 cost 路径里另建字符串分支。

### 2.3 Loop annotation 边界

loop extent/kind 与 pipeline annotation 分开保存。`num_stages=1` 只证明 TileLang 注解的存在，不证明 steady-state periodic region。periodic 必须在 R4 中由 loop containment、homogeneity、carry/credit 和边界 coverage 共同证明。

## 3. Gate 结果

### 3.1 本地合同

```text
Ruff（R2 相关 production/test/tool）       passed
Stage 0–6 + R2 targeted tests                  174 passed
dependency-only skips                            58 skipped
subtests                                         141 passed
catalog contract tests                           14 passed
catalog completeness                             valid=true, issues=[]
git diff --check                                 passed
```

typed codec 单测覆盖：

- `+0.0` 与 `-0.0`；
- float16/bfloat16 的 `+Inf/-Inf`；
- 两个不同 float32 NaN payload；
- source 不提供 NaN raw bits 时的 lossy 标记；
- dataclass-aware vNext codec 的 typed encode/decode round-trip；
- bare non-finite JSON number 的 fail-closed 反例。

### 3.2 H200 真实 TileOps semantic gate

环境：183 服务器，H200 GPU 1，TileLang v0.1.12，TileOps revision `95ba6cae78856ec2f610535fde3d44df198d39e8`。

11 个原 non-finite `ARTIFACT_INVALID` kernel：

```text
pytest                                            11 passed
resolved entries                                 11/11
semantic candidates                              11/11
FloatLiteralFact                                 27
positive infinity                                3
negative infinity                                8
NaN                                              8
pool kernel semantic coverage                    8 complete
remaining elementwise/mamba coverage             3 partial
```

`partial` 来自 R3A/R4 尚未完成的结构与 Work 合同，不再是 literal/JSON/call 构造失败。

两个原 invalid-plan attention kernel：

```text
GQAPrefillDenseFwdKernel       complete, 23 calls, 0 opaque
MLADecodeWsKernel              complete, 49 calls, 0 opaque
```

`tirx.log2` 和 `tl.ptx_cp_async_barrier_noinc` 均由 canonical registry 给出稳定语义；`num_stages=1` 不再违反 loop contract。

H200 相关 Stage-1/R2 单测：`18 passed`。

### 3.3 风险优先五锚点数值回归

只回放五个冻结锚点，没有重扫 191 个 class：

| case | result |
|---|---|
| GEMM 1024 fp16 | complete；full kernel + periodic II |
| persistent GQA | complete；steady-middle periodic II |
| reduce sum | complete；full kernel |
| conv2d 1x1 | complete；full kernel |
| FFT c2c | partial；无伪造 numeric request |

gate 返回 `errors=[]`。该回归只证明 R2 没有破坏下游风险链路；它不证明五个数值路径已经改为消费 R2 call facts。旧 family-specific assembly 向 R3A/R4/R4B/R5 新链路的迁移仍是后续核心任务。

## 4. 失败边界与非 R2 问题

`tests/test_error_contracts.py` 仍在 collection 时导入已删除的私有 `_composition_cost_coverage`。该问题已在 R0 开工前冻结和披露，不是 R2 引入。R2 没有恢复旧私有接口，也没有为使全套测试变绿而跨阶段修改 public API 收口。

## 5. R2 完成边界

R2 结束时可信的是：

- literal 不丢 bit pattern；
- call 不丢 occurrence/args/results/effects；
- effect 未知时诚实 opaque；
- pipeline annotation 不僭越证明 periodic；
- 同一份 `CallSurface` 同时驱动 extraction 与过渡期 operation 投影。

R2 结束时仍不声称：

- 已经得到 operation-level request/footprint/histogram；
- 已经得到 typed dependency 或 periodic region；
- 已经按 resolved phase 投影 TileSight Work；
- 全仓 191 class 已经重扫并改善。

这些分别属于 R3A、R4、R4B 和最终 R6。
