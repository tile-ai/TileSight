# vNext Phase 2 实现报告：PhysicalExecutionOverlay

状态：`phase-2-complete / independent-review-17-pass / phase-3-paused`

## 1. 结果

Phase 2 已新增一条独立、可审计的 physical extraction 路径：

```text
AnalysisPlanBundle(Phase 1 semantic facts/actions)
+ PhysicalArtifactInputs
  -> versioned checkpoint extractors
  -> PhysicalExecutionOverlay
  -> CompiledScheduleConstraints | None
```

该路径不创建 `ResolvedScheduleGraph` 或 `RealizedExecutionTrace`，不调用 TileSight，也不修改 legacy `PhysicalLaunchFacts`/`PhasePhysicalBinding` 生产路径。

## 2. 实现组件

### 2.1 输入、registry 与 builder

[`physical_overlay.py`](../../src/tilesight_for_tilelang/physical_overlay.py) 定义：

- `PhysicalArtifactInputs`：generated CUDA、binary/compiler metadata、可选 lowered TIR、可选 compiled-function occupancy query；
- `RuntimeOccupancyInput`：只表示真实 compiled-function query，不接收 launch-bounds 猜测；
- `PhysicalExtractionFragment`：单 checkpoint 的 immutable 输出；
- `PhysicalExtractorRegistry`：每个 checkpoint kind 只允许一个显式 owner；重复 owner 立即失败；
- `build_physical_overlay`：single-assignment 聚合、failure boundary、bundle 后置条件验证。

默认 registry 的五个实现为 generated CUDA、binary metadata、lowered TIR checkpoint、runtime occupancy 和显式物理字段 owner。同一 checkpoint kind 可以注册多个 versioned extractor；请求时先按 `supports()` 过滤，再取显式最高 priority，最高 priority 并列则硬失败，绝不依赖 import order。零命中形成 unsupported diagnostic。新增后端不需要修改 semantic producer。

`PhysicalArtifactInputs` 要求显式、规范化的 compiled kernel name。builder 用该名字和可重放 artifact identity 统一创建唯一 `PhysicalCompiledKernelEvidence`；generated CUDA、binary metadata 和 runtime query 只引用同一个 kernel ID。因此 binary-only、runtime-only 都能独立重放，不再借 generated CUDA 猜 kernel identity。

### 2.2 TileLang CUDA extractor

[`physical_extractors/tilelang_cuda.py`](../../src/tilesight_for_tilelang/physical_extractors/tilelang_cuda.py) 是 versioned structural pattern extractor，不是通用 CUDA parser。当前识别：

-唯一 selected kernel definition、host-lowered grid/block/dynamic SMEM 和 launch bounds；
- CTA 与嵌套 thread-range 分区；
-多个 producer/consumer warpgroup 与各自 setmaxnreg policy；
- WGMMA SS/RS、TMA load/store、cp.async、普通 scalar/vector LD/ST、SFU、AllReduce fingerprint；
- commit/wait/barrier/fence/sync/loop/branch control groups；
- compiler metadata 的 static/dynamic SMEM 与 uniform register policy；
-可选 runtime occupancy evidence。

普通 scalar/vector LD/ST 不会按 semantic scope 改写为 TMA。`__launch_bounds__(..., 1)` 只产生 info diagnostic，不产生 `resident_ctas_per_sm=1`。已观察但尚无 versioned fingerprint 的 TileLang call 和 CUDA-core arithmetic/dataflow 分别形成带 provenance、kind hint 与 occurrence/call-name 细节的 `PhysicalUnknownGroup`。

generated-code extractor 还必须提交 typed `PhysicalOccurrenceCoverage`。builder 会独立对原始 CUDA 运行一次 adapter-owned census，核对 source digest、总 occurrence 数和 signature multiset；schema 再核对 signature 与 instruction/control/unknown group 的逐项 partition。第三方 extractor 少报 unknown、以普通 instruction 冒充 unknown，或只伪造相同总数，都只能得到 partial。

### 2.3 Candidate binding

Phase 2 只产生 `candidate`/`unknown` binding：

- contraction 的 shared/shared operand 与 physical SS WGMMA 对应；fragment/shared 与 RS 对应；
- copy 的 semantic access direction 与已存在的 TMA/vector physical group共同构成 transport candidate；
- reduction 的 reducer literal、AllReduce fingerprint、offset/participant thread range共同形成 CTA all-reduce evidence；
- Phase 1 actor intent 与嵌套 physical thread ranges 按 role 和结构顺序形成候选关系；两个 Attention consumer 保持两个 identity；
-没有候选关系的 action 统一进入 `VNEXT_PHYSICAL_ACTION_BINDING_PARTIAL`，不 silent drop。

这些候选不会在本阶段升级为 exact/split/fused；接受或拒绝属于 Phase 3 resolver。

### 2.4 Compiled constraints

generated CUDA 可以证明参与集合但不能证明 runtime scheduler 交错，因此当前生成 `best_effort` compiled constraint。它引用 physical schedulable groups，并在 actor/thread 分区可证时保存 action→thread-group assignment。它没有 `fixed` 全序，也不创建 realized trace。

## 3. 关键修正

1. real Attention 是嵌套 `<128`、`<256` 三分区，而不是旧 extractor 的单个 if/else 二分。新 extractor 保留 producer、consumer-0、consumer-1 三个 warpgroup。
2. compiled kernel 的 canonical ID 按 binary identity、runtime compiled-artifact identity、generated-source identity 的顺序选择最强可重放 owner；所有 fragment 必须引用同一 ID。source/binary/compiled-artifact identity 分字段保存，因此 binary 变化会产生不同 compiled kernel，而 generated source identity 仍可单独审计。
3. 显式 grid/block/SMEM 与 host/compiler metadata 冲突时不覆盖；生成 stable conflict diagnostic 并降级 coverage。
4. lowered TIR 已作为独立 checkpoint 接入；当前没有命中 versioned structure pattern 时保留 digest/source，标记 root uncovered 与 partial diagnostic，不伪造 physical facts。
5. 第一轮独立审计发现 registry、checkpoint independence 和 unknown conservation 三项 blocker；修复后 registry 支持多后端请求时 dispatch，compiled kernel identity 由显式输入统一拥有，binary/runtime 不再调用 CUDA parser。
6. binary metadata 中的 kernel-wide `n_regs` 没有独立 thread-group identity 时不强行绑定；原始值进入 `VNEXT_BINARY_REGISTER_POLICY_UNBOUND` diagnostic。setmaxnreg 的非均匀 policy 仍由 generated CUDA exact extraction 保存。
7. checkpoint extractor 或 `supports()` 的普通异常形成 warning + `physical-partial`，其他成功 checkpoint 继续返回；equal-priority owner ambiguity、source hash 损坏、single-assignment 和 bundle 后置条件损坏仍硬失败。

## 4. 183 H200 fresh-compilation gate

Gate：[`gate_vnext_phase2_physical.py`](../../experiments/reproducers/gate_vnext_phase2_physical.py)。每次使用 `TileLangCompiler(cache_dir=None)` 重新编译，并断言 `cache_hit=False`、strict codec round-trip 和 vNext postconditions。

计数顺序：checkpoint / kernel / launch / instruction / control / thread / transport / reduction / allocation / register-policy / binding / unknown。

| Case | Exact counts | 关键事实 |
|---|---:|---|
| GEMM | `2/1/1/5/9/3/1/0/2/2/2/2` | SS WGMMA；TMA；scalar/vector LD/ST；1 producer + 1 consumer；24/240 registers；未分类 call/arithmetic 各 1 组 |
| single Sum | `2/1/1/3/3/1/0/1/1/0/1/2` | scalar/vector LD/ST；`AllReduce<Sum,128,...>`；1 CTA all-reduce topology；conversion helper 与 arithmetic 各 1 unknown group |
| FFT C2C | `2/1/1/3/3/1/0/0/0/0/0/1` | scalar/vector LD/ST、cosf/sinf SFU 和 3 次 `__syncthreads()` 分开保存；34 处未分类 arithmetic/dataflow 聚合为 1 个 unknown group |
| persistent Attention | `2/1/1/10/9/4/0/0/2/3/3/2` | SS/RS WGMMA；scalar/vector LD/ST；1 producer + 2 consumer；3 actor candidates；未唯一证明的 contraction/transport/reduction 保持 unresolved；2 unknown groups |

四例都为诚实的 `physical-partial`：未提供 compiled-function occupancy query，且普通 arithmetic/部分 copy 尚不能唯一绑定。partial 原因以 exact diagnostic code 冻结；没有 unknown 被静默删除。

## 5. 负例与守恒 gate

[`test_vnext_phase2_physical.py`](../../tests/test_vnext_phase2_physical.py) 当前 61 项，除原始边界外新增：

- vector LD/ST 不变成 TMA；
-嵌套 thread partition 保留两个 consumer；
- launch-bounds hint 不变成 occupancy；
-只有 runtime query 可以产生 compiled occupancy evidence；
- registry 的互斥 backend、显式 priority fallback、equal-priority ambiguity、重复 version identity；
- `supports()` failure 与 extractor failure 的可恢复 partial；
- binary-only、runtime-only 独立 checkpoint replay；
- generated/binary kernel identity conflict 与零 backend 命中；
- scalar LD/ST、cp.async 和 unknown physical fragment conservation；
- cp.async/scalar transport 必须同时具备 physical fingerprint 与 semantic direction；只有 scope 时保持 unresolved；
-普通 device helper 与 inline asm 形成 unknown，已识别 call 不重复占有；
- fragment 不得追加第二个 compiled-kernel evidence；
-显式 `coverage_state="failed"` fragment 作为不可恢复 checkpoint failure 硬失败；
- unsupported lowered TIR 明确 partial；
- generated-source hash mismatch fail closed；
- source 相同而 binary hash 变化时 stable ID 不漂移；
- SMEM checkpoint 冲突不静默覆盖。

overlay codec、引用闭合、候选 binding 类型和 compiled/realized 分层由 Phase 0 schema tests 与 real gate共同验证。

## 6. 回归结果

- Windows：`288 tests run, 277 passed + 11 skipped`；命令显式设置 `PYTHONPATH=src;.`，使 CLI 隔离 worker 使用与 Python API 相同的 checkout；
- 183 H200：`288 tests run, 280 passed + 8 skipped`；跳过项是该环境未注入 TileSight source 的既有 backend tests，不属于 Phase 2；
- Phase 1 的 11-case H200 semantic retention gate：全部 PASS；
- Phase 2 的 4-case H200 fresh-compile physical gate：全部 PASS；
- Phase 2 改动面 ruff：PASS；
- `compileall src tests experiments`：PASS（在最终独立 review 前再次运行）。

## 7. 明确保留到后续阶段的边界

1. 当前 lowered-TIR extractor 只保存 checkpoint；具体 split/fusion intrinsic pattern 随真实可用 checkpoint 增量注册，不能从 semantic TIR反推。
2. 当前没有自动执行 CUDA occupancy API；`RuntimeOccupancyInput` 已冻结接口，只有调用方提供真实 compiled-function query 才产生 occupancy evidence。
3. generated CUDA 的普通 scalar arithmetic 尚不建立逐指令映射；FFT 因此保留 physical-partial，而不是制造 cuda-core exact binding。
4. candidate binding 的接受、split/fused 判定、完整 action/group 消费和 compiled constraint witness 全部属于 Phase 3。
5. 当前 compiled constraints 是 `best_effort`；没有证据时不升级为 fixed，更不冒充 realized。
6. binary metadata 的 `n_regs` 在没有 checkpoint-independent uniform thread-group binding 前只保留为 diagnostic；后续可以增加独立 kernel/CTA resource evidence 类型，但不能恢复对 generated CUDA 的反向依赖。

## 8. Independent review 01：FAIL 与关闭证据

Review 01 独立复现了所有运行 gate，但提出三个 blocker：registry 未实现 backend dispatch、binary/runtime 依赖 generated CUDA、已承诺 physical unknown conservation 未实现。三项均已按原设计修正，没有通过缩小文档承诺绕开。

修复后的 gate：Windows/H200 各 228 项、Phase 1 retention 11/11、Phase 2 四例 fresh compile 4/4、strict codec、ruff、两端 compileall 与 `git diff --check` 全部通过。必须开启新的 independent review 02；review 01 的运行 PASS 不能替代复审。

## 9. Independent review 02：FAIL 与关闭证据

Review 02 确认 review 01 的三项 blocker 已关闭，但进一步发现四项守恒缺口：cp.async/scalar instruction 未进入 transport binder；普通 device helper/inline asm 可逃出 unknown census；fragment 可追加第二个 compiled kernel；显式 failed fragment 被洗成 partial。

修复后：

- transport binder 对 cp.async/scalar 使用与 TMA/vector 相同的“双证据”规则；
- generic device call、inline asm、TileLang call 与 arithmetic/dataflow 分类别进入 deterministic unknown group；
- builder 单独拥有 canonical compiled kernel，任何 fragment-owned kernel evidence 立即失败；
-普通 exception 是 recoverable partial，extractor 明确返回 failed 则是不可恢复 hard failure；
- Windows/H200 各 232 项、Phase 1 retention 11/11、四例 fresh compile 4/4、ruff/compileall/diff-check 全部通过。

必须开启新的 independent review 03；review 02 的通过项不能代替对上述四个反例的复审。

## 10. Independent review 03：FAIL 与关闭证据

Review 03 确认 review 02 的四项 blocker 已关闭，但发现 ordinary inline asm 的 ownership 仍不唯一：同一段
`asm volatile(...)` 既形成 inline-asm unknown，又被 generic-call census 把 `volatile` 识别成第二个 unknown call。
这违反“一段 executable physical fragment 只能由一个 extractor pattern 拥有”的守恒要求。

修复没有增加名称白名单，而是在 generic-call census 前按已识别 inline-asm span 做等长遮罩，保留源码位置与换行；
由 inline-asm extractor 独占这些 span。测试覆盖 `asm(...)`、`asm volatile(...)`、`__asm__(...)` 与
`__asm__ __volatile__(...)` 四种写法，并分别断言：普通 asm 恰好产生一个 asm unknown；已识别 cp.async
产生 cp.async instruction 且不产生 unknown；两者均不得再产生 generic-call unknown。

修复后的完整 gate：Windows/H200 各 233 项，Phase 2 focused 24/24，Phase 1 retention 11/11，四例
fresh compile 4/4，strict codec、两端 compileall 与 `git diff --check` 全部通过。必须开启全新的
independent review 04；review 03 的其他通过项不能替代对 ownership 修复的复审。

## 11. Independent review 04：FAIL 与关闭证据

Review 04 证明 Review 03 的局部 asm 遮罩仍未形成完整 occurrence ownership，给出三个同根反例：

1. 含 `mov` 与 `cp.async` 的多指令 inline asm 因旧正则在首个 PTX 分号结束，同时形成 scalar、cp.async 与 asm unknown；
2. `tl::fence_proxy_async()` 同时形成 fence control 与 unknown TileLang call；
3. 普通 `wait()` 被名称排除表静默删除，既没有 control owner，也没有 unknown owner。

修复改为 generated-CUDA occurrence ledger：词法状态机识别完整 GCC-style asm statement（处理四种 asm/volatile
拼写、字符串、转义、注释与括号）；先独占并遮罩完整 asm，再让其他 matcher 消费剩余源码。只有 template 中
全部 PTX 指令都属于已支持 cp.async vocabulary 时才归为 cp.async；混合或未知 PTX 整体保守归入一个 typed
unknown。instruction/control/thread-policy matcher 的已识别 call span 汇入同一 ledger，generic census 只检查未
占有 span；两个已识别 owner span 重叠会 fail closed。`wait/init/run` 等可执行名称从无条件排除表移除，因此
没有 matcher 证据的调用必然成为 typed unknown。

新增反例断言 mixed asm 只有一个 unknown owner且不产生 scalar/cp.async，fence 只有一个 control owner，裸
`wait()` 只有一个 unknown owner。修复后 Windows/H200 各 234 项，Phase 2 focused 25/25，Phase 1 retention
11/11，四例 fresh compile 4/4，ruff、两端 compileall 与 diff-check 均通过。必须开启全新的 independent
review 05。

## 12. Independent review 05：FAIL 与关闭证据

Review 05 继续攻击 occurrence ledger，发现四项 blocker：comment/普通字符串会伪造 TMA/fence/cp.async；完整
asm 遮罩会吞掉 GCC operand expression 内的 device call；多条 cp.async 只计一个 statement 且未解码
`\\n\\t`；contraction binder 未核对 `MmaLoweringPolicyEvidence` 的 instruction family、warp tile 与 dtype。

generated-CUDA extractor v3 将 body 词法分成 ordinary executable code、asm template 和 asm operand
expressions。comment/string/character literal 全部等长遮罩；asm template 先按 C 字符串规则解码，再按 PTX
分号逐指令计数；output/input constraint 后的 operand expression 重新放回 executable census。因此 fake
comment/string 不产生事实，两条 cp.async 的 `source_occurrences=2`，operand 中的未知调用形成独立 typed
unknown。vector/SFU/unknown-call 的 occurrence 计数也改为真实匹配次数。

contraction join 现在必须消费唯一 exact MMA policy，并核对 instruction family、semantic A/B/acc dtype 与
physical WGMMA descriptor。普通 GEMM 直接核对 warp tile 与 4-warp WGMMA shape。warp-specialized kernel
只有在 policy 的 thread count 与唯一 CTA group 一致、operation 唯一绑定到不同的 128-thread consumer group、
semantic M/N/K 可由 physical instruction shape 整除时，才允许用 physical actor context 修正 CTA-wide policy
的参与线程语境；缺少 CTA 或 actor witness 时保持 unresolved。binding evidence IDs 保留 policy、actor group、
WGMMA group，Review 05 的 `(16,16,16)` 无 actor 反例继续被拒绝。

新增三组永久反例后，Windows/H200 各 237 项，Phase 2 focused 28/28，Phase 1 retention 11/11，四例
fresh compile 4/4，ruff、两端 compileall 与 diff-check 全部通过。必须开启全新的 independent review 06。

## 13. Independent review 06：FAIL 与关闭证据

Review 06 发现 lexical contract 仍未覆盖 C++ raw string、asm template 注释与 thread/register extractor；普通
contraction 的面积规则未证明 thread count、operation shape 和逐轴 warp 分区；actor binder 在 semantic/physical
consumer 数量不等时用 `zip` 静默选择第一个 group。

修复后所有 generated-CUDA matcher 共用同一个 lexical view：支持带 delimiter 的 C++ raw string；asm template
只解码注释之外的真实相邻 string literal；thread predicate 与 setmaxnreg 也只扫描 ledger 的 executable body。
raw string、comment/string 中的 TMA/fence/cp.async/thread branch/register directive 均不再产生 physical facts。

普通 WGMMA join 现在要求 policy `thread_count=128`，semantic operation M/N/K 可由 physical instruction shape
整除，policy warp M/N/K 可整除 operation tile，并存在 `(1×4)/(2×2)/(4×1)` 中至少一种 4-warp 二维分区逐轴
覆盖 WGMMA M/N；`thread_count=32`、`warp_tile=(128,16,16)` 与小于 physical instruction 的 operation 均
保持 unresolved。warp-specialized 路径仍受 CTA + 唯一 actor witness 的更强规则约束。

actor binder 只有同 role semantic intents 与 physical groups cardinality 完全相等时才按 versioned lowering 的
结构顺序产生 candidate；数量不等时该 role 不形成任何 actor mapping，因此不能触发 contraction fallback。

新增永久反例后，Windows/H200 各 238 项，Phase 2 focused 29/29，Phase 1 retention 11/11，四例 fresh
compile 4/4，ruff、两端 compileall 与 diff-check 全部通过。必须开启全新的 independent review 07。

## 14. Independent review 07：FAIL 与关闭证据

Review 07 发现 kernel discovery/brace balancing 与 host-launch parsing 仍扫描 raw source；字符串中的 `}` 可提前
截断 kernel body，raw string 中的伪 wrapper 可伪造 grid/block/SMEM。另有数组声明被 scalar LD/ST regex 当作
访存，以及 4-warp policy 只验证“落在 operation 内”而非完整覆盖两轴。

修复后 `_kernels`、brace balancing、host-launch 与 body matcher 使用同一个等长 lexical representation；只有
CUDA linkage specifier `extern "C"` 在 kernel signature view 中保留，所有其他普通/raw string 和 comment 都被
遮罩。kernel body 再按 lexical offsets 回切原始源码交给 ledger，因此字符串 `}` 不影响结构，raw fake wrapper
不产生 launch evidence。

scalar census 在匹配 `name[` 后检查当前 statement 的 declaration prefix，排除普通、qualified、shared 和
aligned array declaration；真实 expression access 仍保留。普通 WGMMA 的合法 4-warp 分区现在要求 effective
M/N 与 semantic operation M/N 完全相等；`128×128` operation、`32×32` warp tile 与 `64×64` WGMMA 的
三个可能分区均无法完整覆盖，故保持 unresolved。

新增永久反例后，Windows/H200 各 240 项，Phase 2 focused 31/31，Phase 1 retention 11/11，四例 fresh
compile 4/4，ruff、两端 compileall 与 diff-check 全部通过。必须开启全新的 independent review 08。

## 15. Independent review 08：FAIL 与关闭证据

Review 08 发现四项 closure blocker：host launch 在目标 call 前盲扫源码，会跨 wrapper 借用
`stack_ffi_any` 常量；scalar LD/ST 的简单 prefix 规则会把逗号声明、`__restrict__` 和
`alignas` 数组当作访问，同时遗漏 named-cast 索引；嵌套在普通 conditional 中的 thread
split/setmaxnreg 被提升成无条件 actor；`while`/`switch`/普通 assignment 可能没有任何
physical owner。

generated-CUDA extractor v4 将 launch evidence 限定在目标 call 所属 function body 和当前
stack lifetime 内，每个 required index 必须有且只有一个可证的整数常量赋值，否则不产生
host launch evidence。scalar census 改为按完整 semicolon statement 分析 declarator，统一处理
attribute、qualifier 和 comma-separated declarator，named pointer cast 索引作为真实 scalar access。

thread partition 只接受当前 compound level 的 thread predicate/setmaxnreg；在外层 conditional 中只保留
CTA，并产生 partial diagnostic，不再建立高置信 actor/register fact。occurrence ledger 将
`while`/`switch` 分类为 control group，将尚未有版本化 CUDA-core fingerprint 的普通 assignment
并入 typed arithmetic/dataflow unknown。

新增五个永久反例后，Windows/H200 各 245 项，Phase 2 focused 36/36，Phase 1 真实
semantic gate 11/11，四例 fresh compile 4/4；四例 `cache_hit=false`、strict codec 与冻结 fact counts 全部
保持。修改文件 ruff/compileall、两端 compileall 与 `git diff --check` 通过后，必须开启全新的
independent review 09。

## 16. Independent review 09：FAIL 与关闭证据

Review 09 发现七项 closure blocker：同函数内已结束的 shadow stack 仍可伪造 launch；无大括号
outer conditional 中的 thread split 仍会被提升；generated source 与 selected kernel 冲突、零成功
checkpoint 或空 metadata 仍可制造 high-confidence compiled-kernel fact；runtime occupancy 没有结构化
artifact/function identity；`x++`/`return`/`goto` 等 executable fragment 没有 owner；按 fingerprint
聚合 occurrence 后，binder 仍把多个 semantic op 映射到同一 physical group；只有候选置信度的
actor zip 被提升成 compiled assignments。

修复将 host-launch census 限定在 owning function 的 direct compound level，内层 shadow scope 整体遮罩；
thread predicate/setmaxnreg 还必须是当前 statement root，因而 braced/unbraced conditional 都不能伪造
无条件 actor。generated-source kernel mismatch 改为 artifact-identity hard failure；没有成功结构 owner 时不产生
compiled-kernel evidence；function metadata 必须附带 binary identity。

`RuntimeOccupancyInput` 新增并校验 `compiled_kernel_name` 和 `compiled_artifact_digest`，两者也写入
runtime provenance。occurrence ledger 将 increment/decrement 纳入 typed dataflow unknown，将
return/goto/break/continue 纳入 control。contraction/transport/reduction binder 同时要求 source occurrence
为 1 且 physical group 在全部 semantic operations 中全局一对一；没有 split/fusion proof 的聚合关系一律
unresolved。actor association 仍可作为 candidate 保存，但不再生成 compiled assignments。

重新 census 后冻结 counts 为：GEMM `2/1/1/5/9/3/1/0/2/2/2/2`，Sum
`2/1/1/3/3/1/0/1/1/0/1/2`，FFT `2/1/1/3/3/1/0/0/0/0/0/1`，Attention
`2/1/1/10/9/4/0/0/2/3/3/2`。Attention 的 202 条 candidate-derived compiled assignments 降为 0；
instruction/thread physical facts 保持，不可证的 action joins 转为明确 partial diagnostics。

新增四个永久测试方法后，Windows/H200 各 249 项，Phase 2 focused 40/40，Phase 1
11/11，Phase 2 fresh 4/4 且 `cache_hit=false`/strict round-trip；修改文件 ruff、两端 compileall 与
`git diff --check` 通过。必须开启全新 independent review 10。

## 17. Independent review 10：FAIL 与关闭证据

Review 10 发现五项 closure blocker：无大括号 conditional 中的 host stack 常量仍可伪造 launch；
compound assignment 尚未进入 unknown/dataflow 守恒；runtime-only query 可能把 cache/source digest 与
query artifact digest 混成两个 compiled identity；CUDA occupancy extractor 会接受非 CUDA target；显式
grid/block/cluster/shared-memory 输入被错误标成 generated-CUDA 或 binary-metadata 来源。

generated-CUDA extractor v5 将 stack assignment 限定为 owning wrapper 当前 stack lifetime 中的 direct
statement root，拒绝 braced/unbraced conditional；同时保留真实 TVM wrapper 的三层括号语法和位于
`if (TVMFFIFunctionCall(...))` 中的前一 stack-lifetime 边界。`+=`、`*=`、`&=` 以及其余 compound
assignment 统一纳入 typed arithmetic/dataflow unknown。

runtime-only compiled kernel ID 现在只使用 query 所绑定的 `compiled_artifact_digest`，不再接受没有产物
owner 的 cache/source digest；CUDA runtime occupancy extractor 明确要求 `target_kind == "cuda"`。
每个显式物理字段分别携带自己的 `FactSource`：`physical_grid_source`、`physical_block_source`、
`cluster_source`、`static_smem_source` 和 `dynamic_smem_source`。mixed launch 生成
`composed_physical` provenance，并在 `details.field_sources` 中逐字段保存 kind、source ref、extractor ID
和版本；显式 shared-memory allocation 直接保留自己的来源，不再冒充 binary metadata。

新增七个永久反例后，本地 Phase 0–2 focused 为 122 passed/7 skipped，H200 为 129 passed；本地全量
245 passed/11 skipped，H200 全量 248 passed/8 skipped。Phase 1 真实 semantic gate 11/11，Phase 2
四例 fresh compile 4/4，冻结 counts 不变，全部 `cache_hit=false` 且 strict codec round-trip。修改文件
ruff、两端 compileall 与 `git diff --check` 通过。必须开启全新 independent review 11。

## 18. Independent review 11：FAIL 与关闭证据

Review 11 发现五项 closure blocker：目标 FFI launch 自身位于无大括号 conditional 时仍会被提升成
无条件 launch；binary-only 显式 launch 和 generated-only 显式 static SMEM 没有独立 owner，可能
silent drop；只有 binary identity、没有 metadata 的最小 checkpoint 被误报 complete 后触发后置条件
hard failure；generated source hash 被写入 `binary_identity`，runtime query 也被迫与 source hash 比较；
非 CUDA artifact 即使已有 binary owner，仍会因不受支持的 generated-CUDA checkpoint 丢失 kernel identity。

host-launch extractor 现在只接受 direct call，或 TVM 生成的无条件错误检查
`if (TVMFFIFunctionCall(...) != 0) { ... }`；`if (flag) call`、短路表达式和 ternary 均拒绝。新增
backend-independent `ExplicitPhysicalExtractor`：每个显式字段形成独立 checkpoint；没有 generated owner
时可由显式 grid+block 建 launch，没有 binary owner 时可由显式 static/dynamic SMEM 建 allocation。
builder 逐字段审计消费状态，任何未附着字段产生稳定
`VNEXT_EXPLICIT_PHYSICAL_FIELD_UNRESOLVED`，不再 silent drop。

全局 complete 现在同时要求 compiled kernel、launch、thread group、schedulable group 且无 unknown；
binary-identity-only overlay 如实返回 partial。`PhysicalCompiledKernelEvidence` 将 `source_identity`、
`binary_identity` 与 `compiled_artifact_identity` 分字段保存；generated-only 的 binary/compiled identity 为
`None`，runtime-only digest 只进入 compiled-artifact identity，混合来源使用 `composed_physical`。runtime
query 不再拿 source hash 冒充 compiled artifact。该公开 serialized contract 有意升级为 schema `1.24`，
全部 Phase 0 fixtures 与 manifest digest 同步重建，旧 schema 继续 fail closed。

checkpoint 可用性和 structural-owner 防护改为 backend-aware：只有 CUDA target 暴露
`generated_cuda` checkpoint；非 CUDA binary/runtime owner 可独立证明 compiled kernel。新增七个永久反例后，
本地 Phase 0–2 focused 为 129 passed/7 skipped，H200 为 136 passed；本地全量 252 passed/11 skipped，
H200 全量 255 passed/8 skipped。Phase 1 真实 semantic gate 11/11，Phase 2 四例 fresh compile 4/4，
冻结 counts 不变，全部 `cache_hit=false` 且 strict schema-1.24 round-trip。ruff、两端 compileall 与
`git diff --check` 通过。必须开启全新 independent review 12。

## 19. Independent review 12：FAIL 与关闭证据

Review 12 发现三个中央 contract blocker：空/失败 fragment 仍可仅凭被 append 就贡献 identity，且失败
generated checkpoint 可能否决成功 binary owner；global complete 仍可被第三方 extractor 自报状态伪造，
silent drop candidate action、occupancy、transport 等维度；schema 1.24 没有完整验证三个 identity 字段的
normalized string、source-kind matrix、composed field provenance 和成功 checkpoint owner。

builder 现在要求每个成功 fragment 至少产生一个 `PhysicalCheckpoint`，并验证 checkpoint kind 与 source kind
一致；空 fragment 转为 `VNEXT_PHYSICAL_CHECKPOINT_EMPTY` 且不进入 owner 集合。compiled identity 只由这些
非空、验证后的 checkpoint 证明；失败 generated owner 不再抹掉独立成功的 binary/runtime owner。为保证所有
fragment 对同一 kernel ID 一致，canonical compiled ID 优先使用 binary identity，其次 runtime compiled-artifact
identity，只有两者都缺失时才使用 generated source identity。

新增中央 `physical_overlay_completeness_gaps()`，builder 和 schema validator 共用同一判定，不读取 extractor
自报的 complete。complete 必须同时具备 checkpoint、compiled kernel、launch、thread/schedulable group、
occupancy、memory allocation、candidate/action 与 actor binding；每个 schedulable group 必须被 binding/transport/
reduction 消费，copy/reduction 必须有对应 topology，所有 unknown/uncovered/warning 仍使其 partial。第三方 backend
无法绕过这套中央后置条件。

`PhysicalCompiledKernelEvidence` 构造期拒绝非 exact、空白或非 normalized identity。validator 冻结 pure
generated、pure binary、pure runtime 和 composed 四种字段矩阵；composed source 的 `field_sources` 必须与非空
identity 字段一一相等，并逐字段保存 exact identity、kind、source ref、extractor ID/version；各 identity 还必须有
对应成功 checkpoint source kind。Phase 0 valid fixture 增加真实 checkpoint、occupancy、allocation 和完整 mixed
identity provenance；manifest 新增立即前版 schema `1.23` 的 strict rejection fixture。

新增五个永久测试方法后，本地 Phase 0–2 focused 为 134 passed/7 skipped，H200 为 141 passed；本地全量
257 passed/11 skipped，H200 全量 260 passed/8 skipped。Phase 1 真实 semantic gate 11/11，Phase 2 四例
fresh compile 4/4，冻结 counts 不变，全部 `cache_hit=false` 且 strict 1.24 round-trip。ruff、两端
compileall 与 `git diff --check` 通过。必须开启全新 independent review 13。

## 20. Independent review 13：FAIL 与关闭证据

Review 13 复现三组中央 blocker。第一，第三方 generated-CUDA extractor 可以从 launch bounds 伪造
occupancy，或在没有 runtime checkpoint 时保留 runtime occupancy；actor completeness 只检查“至少有一条”
binding，第二个 candidate actor/consumer thread group 可被静默遗漏；extractor 还可少报 unknown executable
occurrence。第二，pure binary identity 可冒充 composed provenance，field source 只需同 kind checkpoint 占位，
不必匹配具体 owner。第三，transport/reduction 只做引用闭合，普通 CUDA-core add group 可被伪称为 TMA，
read-only copy 可伪称 global-to-shared。

修复后，`PhysicalOccupancyEvidence` 只接受与其 source descriptor 精确匹配的 runtime-query checkpoint，并核对
compiled kernel name/artifact digest；launch bounds 与 binary resource estimate 不能进入该类型。actor coverage 取
candidate action 声明的 actor 集合，并以嵌套 thread range 计算 physical leaf groups；每个 actor 和 leaf group 都必须
由非 unknown actor binding 消费，否则 global complete 为假。

新增 typed `PhysicalOccurrenceCoverage`。generated extractor 为每个 instruction/control/unknown group 保存 exact
occurrence count 与 typed signature；builder 独立从原始 CUDA 运行 census，核对 executable-body digest、总数和
signature multiset，schema 再验证 evidence IDs、counts、group class prefix 和完整 partition。永久反例中的第三方
extractor即使把 unknown call 伪造成数量相等的 `cuda_core/add.f16`，ledger 也被移除并产生稳定
`VNEXT_PHYSICAL_OCCURRENCE_CENSUS_MISMATCH`，overlay 保持 partial。

transport validator 现在要求恰好一个 semantic copy、完整 access endpoints、可由 read/write 与 buffer scope
证明的 direction、引用 group 内 exact fingerprint，以及 transport↔group-kind↔fingerprint 的兼容矩阵。
reduction validator 联合核对 semantic reduction kind、AllReduce fingerprint、topology 与 participant thread range。
这些是 evidence validity，而不只是 completeness；伪造 evidence 即使把 overlay 标为 partial 也不能通过 strict codec。

compiled identity 采用 exact checkpoint owner：pure generated/binary/runtime 使用其真实 checkpoint source；
composed 只允许 source+runtime 或 source+binary 的合法字段矩阵，每个 field source 保存 `checkpoint_id` 并与该
checkpoint 的 kind/source-ref/extractor/version 逐项相等，且至少有两个不同 owner。公开 contract 升级为 schema
`1.25`，manifest 增加立即前版 `1.24` 的 fail-closed fixture。

新增六个永久反例后，本地 Phase 0–2 focused 为 147 tests run、140 passed + 7 skipped，本地全量为
274 tests run、263 passed + 11 skipped；H200 focused 147/147、全量为 274 tests run、266 passed + 8 skipped。Phase 1 真实 semantic gate 11/11，Phase 2 四例
fresh compile 4/4，全部 `cache_hit=false`、schema 1.25 strict round-trip，冻结 physical counts 不变。gate 根目录为
`/tmp/tilesight-vnext-review13-fixes-gate`。ruff、compileall 与 `git diff --check` 通过后，必须开启全新
independent review 14。

## 21. Independent review 14：FAIL 与关闭证据

Review 14 在 Review 13 的新 contract 上继续给出七个可复现 blocker：occurrence signature 仍可由自由格式
`source.details` 伪造；checkpoint source 未绑定 registry 实际胜出的 extractor identity；不完整 child thread range
可以错误解除 parent actor obligation；transport 可携带多个 semantic access 或多个 physical group；CTA reduction
允许额外 participant；occupancy 未拒绝负数。审计同时要求继续收紧 composed identity 的 owner role 与规范化 source ref。

修复后，occurrence ledger 与独立 raw-source census 都从 typed physical group 字段计算同一 canonical signature，
`coverage_signature` metadata 不再参与正确性判定。builder 在接受 fragment 前核对每个 checkpoint 的
`extractor_id/extractor_version` 与 registry winner。thread-group leaf 集合按 compiled kernel 分区；只有 direct children
两两不相交且并集精确等于 parent 时，parent 才不再是 actor binding obligation。

transport 第一版冻结为一个 semantic copy、恰好一个 read、一个 write、一个 physical instruction group；多 group
实现必须等待显式 typed mapping，不能用“任一 fingerprint 命中”代替。CTA all-reduce 要求唯一 physical group 和唯一
fingerprint，participant ranges 必须不相交、同 compiled kernel，并精确组成 fingerprint 声明的范围。occupancy 构造器、
completeness 与 validator 都只接受 `None` 或正的 exact integer。composed identity source ref 由完整 field provenance
digest 生成；binary/compiled identity 必须共享 binary-metadata owner，source+runtime 则必须由 runtime-query owner
提供 compiled identity，合法 composition 恰好包含两个 owner。

公开 contract 升级为 schema `1.26`，manifest 增加立即前版 `1.25` 的 fail-closed fixture。新增八个永久回归测试后，
本地 Phase 0–2 focused 为 155 tests run、148 passed + 7 skipped，H200 focused 155/155；本地全量为
282 tests run、271 passed + 11 skipped，H200 全量为 282 tests run、274 passed + 8 skipped。Phase 1 真实 semantic
gate 11/11；Phase 2 的 GEMM、Sum、FFT、persistent Attention 四例 fresh compile 4/4，全部 `cache_hit=false`、
schema 1.26 strict round-trip，冻结 physical counts 不变。gate 根目录为
`/tmp/tilesight-vnext-review14-fixes-gate`。ruff、两端 compileall 与 `git diff --check` 通过后，必须开启全新
independent review 15。

## 22. Independent review 15：FAIL 与关闭证据

Review 15 发现三个 provenance/type blocker。第一，旧 owner census 会把任意 checkpoint 的
`details.field_sources` 无条件注册成 owner，因此 registry winner 正确的 generated checkpoint 可以在 metadata 中夹带
第二 extractor，并让后者拥有 instruction group；pure identity 的 strict bundle 也可利用同一缺口。第二，
`RuntimeOccupancyInput` 只检查 `<= 0`，会接受 `True` 和 `1.0`，直到 extractor 内部才失败并被降级为 partial。
第三，occurrence ledger 对 `source_occurrences` 只做相等比较，`True == 1` 可通过；observed total 也接受 bool/float。

修复后，checkpoint owner 集合只包含每个成功 checkpoint 自身的 direct descriptor；nested metadata 永不授予 owner。
builder 在 fragment 边界要求所有非 composed evidence 直接属于该 registry winner 的 checkpoint。composed evidence 在
中央 validator 中逐 child 解析 direct checkpoint。为了不牺牲显式输入 provenance，explicit extractor 现在为每个字段
生成独立 adapter-owned composed checkpoint；生成代码与 binary extractor 引用这些 wrapper，原始 user assertion 作为
wrapper 的子来源继续可审计，但不能单独冒充成功 checkpoint。

`RuntimeOccupancyInput` 与 `PhysicalOccupancyEvidence` 统一要求正的 exact integer。`PhysicalOccurrenceCoverage` 的总数
要求非负 exact integer；每个 group 的 `source_occurrences` 要求正的 exact integer，constructor、validator 与 strict
codec 均有 bool/float 反例。新增四个永久测试后，本地 Phase 0–2 focused 为 159 tests run、152 passed + 7 skipped，
H200 focused 159/159；本地全量为 286 tests run、275 passed + 11 skipped，H200 全量为 286 tests run、
278 passed + 8 skipped。Phase 1 semantic gate 11/11；Phase 2 四例 fresh compile 4/4，全部 `cache_hit=false`、
schema 1.26 strict round-trip，冻结 physical counts 不变。gate 根目录为
`/tmp/tilesight-vnext-review15-fixes-gate`。ruff、两端 compileall 与 `git diff --check` 通过后，必须开启全新
independent review 16。

## 23. Independent review 16：FAIL 与关闭证据

Review 16 证明 v0.35 的 direct-owner 修复还缺少 composed source 的通用内容寻址后置条件。仅把合法 mixed launch 的
`source_ref` 改为 `composed_physical:forged`，或保持 explicit wrapper 的四元 descriptor 不变但替换
`details.field_sources`，旧 validator 和 strict codec 仍会接受。根因是 owner resolver 先做 descriptor direct match，
而只有 compiled-kernel identity 有专用 canonical-ref 检查。

修复新增中央 composed-source contract：任何 physical checkpoint/evidence 的 `composed_physical` source 都必须带非空、
规范化、结构合法的 `field_sources`，且 `source_ref` 等于完整 field-source mapping 的 canonical digest。owner resolver
在 direct match 前也执行同一验证；descriptor 相同但 details 不同、details 相同但 source ref 伪造，两者都不再取得
owner。非 direct composed evidence 继续逐 child 解析成功 direct checkpoint；adapter-owned explicit wrapper 本身作为
direct checkpoint 时仍需满足 canonical contract，其 raw assertion child 不被提升为 owner。compiled constraints 的
sources 另行要求 direct checkpoint owner。

新增两个永久反例后，本地 Phase 0–2 focused 为 161 tests run、154 passed + 7 skipped，H200 focused 161/161；
本地全量为 288 tests run、277 passed + 11 skipped，H200 全量为 288 tests run、280 passed + 8 skipped。
Phase 1 semantic gate 11/11；Phase 2 四例 fresh compile 4/4，全部 `cache_hit=false`、schema 1.26 strict round-trip，
冻结 physical counts 不变。gate 根目录为 `/tmp/tilesight-vnext-review16-fixes-gate`。ruff、两端 compileall 与
`git diff --check` 通过后，必须开启全新 independent review 17。

## 24. Independent review 17：PASS

Review 17 在不修改仓库的独立 session 中复现 Review 16 的两类攻击：伪造普通 composed source ref，以及保持
四元 descriptor 不变但替换 `details.field_sources`；validator、public encoder 和 strict decoder 均拒绝。审计进一步
覆盖 nested metadata、non-composed cross-fragment evidence、explicit per-field wrapper、compiled constraints、四类
compiled identity、occurrence/occupancy exact type、actor partition、transport/reduction exact contract 与中央 completeness，
未发现 blocker。

最终 gate：Windows focused 161 tests run、154 passed + 7 skipped，Windows full 288 tests run、277 passed +
11 skipped；H200 focused 161/161，H200 full 288 tests run、280 passed + 8 skipped；Phase 1 semantic 11/11，
Phase 2 fresh physical 4/4 且 `cache_hit=false`。ruff、两端 compileall 与 `git diff --check` 全部通过。Phase 2
据此关闭；按用户要求暂停 Phase 3，先审阅技术开发协议中的性能分析工具交付目标。

保留的明确非目标：canonical digest 证明声明内容内部一致且可重放，不构成对恶意注册 extractor 的密码学真实性认证；
合法 composed evidence 可以组合多个成功 direct checkpoint。

## 25. Independent review gate

独立 session 必须 failure-first 检查：

1. 是否存在 scope→TMA、launch-bounds→occupancy、binary metadata→runtime behavior 的越界推断；
2. Attention 的两个 consumer 是否在任意路径被合并；
3. source/binary identity、stable ID、checkpoint provenance 是否可重放；
4. unbound transport/topology/action 是否可能 silent drop；
5. overlay binding 是否只有 candidate/unknown；
6. compiled constraints 是否误称 fixed/realized；
7. exact H200 gate 是否确实 fresh compile；
8. legacy public path与 Phase 1 semantic producer 是否无回归。

若 review 为 FAIL，修复后必须重跑完整 Windows/H200/Phase-1-retention/Phase-2-fresh gate，并开启全新独立 session 复审；只有明确 PASS 才进入 Phase 3。
