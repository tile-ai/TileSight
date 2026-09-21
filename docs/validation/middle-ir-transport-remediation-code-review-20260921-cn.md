# R2a 传输请求接受边界：独立代码审阅

日期：2026-09-21。依据：[v0.4 修正方案](../plans/middle-ir-audit-remediation-plan-20260921-cn.md)及[R2 专项设计审阅](../plans/middle-ir-transport-remediation-design-review-20260921-cn.md)。

最终状态：**R2a CODE PASS：限定在 v0.4 批准的请求接受边界修正内，未发现剩余阻断项。**
本次修正消除属性请求导致的错误接受，不恢复 actual transport 的正向支持；R2b 未接线，Stage A 未通过状态不变。

## 1. 审阅范围

独立阅读新增 `model/graph/transfer_requests.py`，以及同步执行/异步路由、TMA/managed 属性、periodic/native/direct finite cost 入口和相关测试的最终变更。
主要文件为 `graph/synchronization.py`、`catalog/{tma,async_copy}.py`、`backends/tilesight/{periodic,native,source_pipeline_costs}.py`、`tests/test_transfer_request_acceptance.py`、`test_middle_ir_semantics.py`、`test_managed_copy_groups.py`。
同时只读核对 `SourceSemanticIndex`、prepared value metadata、事件/覆盖证明和相关调用入口；不以实现者的测试摘要代替代码判断。

R1 actor 视图已由单独报告审阅；本报告检查共享 synchronization 文件中的 R2a 差异，不重复认证 R1。
审阅者只写本文，没有修改产品或测试，没有运行全仓、GPU、NVCC、commit/push。

## 2. 接受合同实现核对

### 请求不再生成实际事件

`transfer_requests.py:12` 的 `request_gap` 集中识别 managed copy 和请求 emit_arrive 的 TMA。
同步执行器 `synchronization.py:411` 在真实操作 yield 之后、构造 action 之前调用它；active 请求保留具体 operation ID 和未证明原因，不生成 cp_async_issue 或 elected arrival。
未知执行条件不能被当成已证明 inactive。

extractor 仍保留请求和逻辑访问，candidate 未全树改为 unknown；逻辑 Work 可独立检查。
`catalog/tma.py` 保存显式 leader_scope_threads，缺省仍缺省，整数须为正的 warp 倍数；它不再被用来猜测实际到达。
原 copy 的工作量所有者没有因为拒绝协议而删除或额外复制；相关测试检查两次 managed copy 的两个 Work owner 及其字节数。

### 各成本入口共用检查

| 消费入口 | 检查位置 | 核验结果 |
|---|---|---|
| 旧 annotation periodic 与 finite 选路 | `periodic.py:553` | 在选路前调用统一 helper，phase 覆盖不再豁免请求 |
| native，包括 supplied complete projection | `native.py:3196` | 在读取/消费传入 projection 之前重查当前策略 |
| 直接 public finite cost | `source_pipeline_costs.py:427` | 在 uniform/class 选择前检查绑定及当前消费范围 |
| finite actor 操作执行 | `synchronization.py:411` | 对实际执行到的请求再次保证无虚假 action |

检查失败不重试普通同步 copy，也不跳到旧 periodic/serial 路径求完整 latency。
局部 Work/访存诊断仍可查看，这不等于完整事件图或 kernel 预测已被接受。

### inactive 与绑定一致性

`transfer_requests.py:46` 在 prepared source 上使用旧 truth/extent 前，要求传入的显式 parameter binding 存在于保存的 workload_parameters 且数值相同；非空 scalar_buffer 覆盖明确要求 reprepare。
这样避免 `SourceSemanticIndex.quantity_resolver` 忽略新 bindings、`workload_condition_truth` 与已投影的 zero extent 被旧值豁免的问题。
代码没有修改全局 resolver，也没有尝试在已投影树上只替换一个 resolver 来“重新绑定”旧事实。

未 prepared 的路径复用现有整数绑定与 `region_enabled`；只有明确 false 或已证明祖先 zero-trip 才排除请求。
外部输入不得绑定内部轴的原名或小写名（`:41`），legacy helper 自动补出的轴名也从整数绑定中过滤（`:55`）。
因此不会用一个指定 thread/CTA/iteration 的值冒充整个消费范围；无法证明的情况仍保留未完成。

`asynchronous_source_requirements` 在 `synchronization.py:821` 复用同一结果排除已证明 inactive 请求，避免 helper 已放行却仍被静态请求强行送入异步成本路径。
native 的普通/periodic/serial 相关入口及 `existing_periodic_async_coverage` 都传播本次 bindings。

### 实际协议状态与原正例

静态 managed 集合仅保留为选择检查入口的提示。实际 mixed 判断使用执行过程中出现的 `implicit_copy_seen` / `explicit_commit_seen`（`:404`），wait limit 依实际隐式协议状态检查，commit 不靠全树 managed 属性存在获得权限。
full CTA 原 pipeline 限制已移到实际隐式提交处，active 未证明请求先给具体缺证原因；死 managed 请求不再污染 active 非 managed async 协议。
合法空 commit 仍保留 ordinal；这不创造虚假 copy 工作。

独立显式 arrive 的 TMA、普通 copy、既有非 managed async 协议继续使用原语义；不把整个 TMA 类别禁用。
新测试含真实 dead TMA + 普通 copy 的 prepare→正式 native 正例，不只检查 helper 返回空集合。

## 3. 审阅中发现并已复核修正的问题

这些问题已在当前代码闭合，不列为剩余阻断：

1. 初版未禁止外部绑定内部轴，可能按一个线程的假值证明整域 inactive；已增加原名/小写名保护及反例。
2. 初版 direct finite cost 未检查 prepared 新绑定；已在 public 入口调用统一 helper，保留具体缺证原因。
3. 初版 helper 排除死请求后，异步路由仍全树枚举，导致普通 copy 的 native 正例误拦；已复用 inactive 判定过滤请求需求并传播参数，新增真实 native 正例。

原四个反例的错误不是通过删除输入或改变 kernel 消除。R2a 的预期变化是模型拒绝未经证明的请求；float32 真 async 对照也不能仅凭请求属性恢复支持。
自动 WS GEMM 依赖 emit_arrive 的路径应明确 unsupported，作为 R2b 待恢复对象登记。

## 4. 验证证据与最终结论

审阅者只读核对仓库旁 `gemm-lowering-inspection-20260921/` 的以下归档，未重跑模型：

- `transport-remediation-r2a-final-tests.xml`：JUnit 原始记录为 **145 passed、0 failures、0 errors、0 skipped，19.527 秒**。这是 11 个定向合同测试文件，不是全仓验收。
- `transport-remediation-r2a-counterexamples/results.json` 及四例 source/after-LowerTileOp/device TIR：四例源语义 assessment 仍 complete，实际 lowering 均 complete，但同步均 incomplete、finite_expansion_complete 均 false。两个 TMA 例明确报告 `tma_bundled_arrival_unproved:operation:0000`，两个 managed 例明确报告 `managed_copy_actual_completion_unproved:operation:0000`。
- `transport-remediation-r2a-representatives/results.json`、`transport-remediation-r2a-comparison.jsonl` 及只读比较脚本 `compare_transport_r2a.py`：四代表均正式 native complete，partial compute/access 均为 0。比较对象为 R1 保存结果与本轮 fresh 捕获结果，不是历史不同参数或不同 kernel 的替代物。
- 本地计算最终七个产品文件及三个测试文件的 SHA256，与[实施报告](middle-ir-transport-remediation-20260921-cn.md)第 6 节十项清单逐项相同；183 对应文件一致性采用该报告记录的远端核验结果。本审阅没有另行登录远端重复验算。

反例细节没有被“拒绝”结论遮蔽：TMA 32/64 的 typed arguments 现保留实际请求的 leader_scope_threads；afterLower 对应选举参数分别 32/64，但两个 bulk1D load 都只有 expect_tx + tma_load，没有数据就绪 mbarrier arrive。输出的 tma_store_arrive 不是输入屏障到达。managed FP16 仍真实同步赋值 `S[tx] = X[tx]`，FP32 对照仍有一个 `tl.ptx_cp_async` IR 节点；后者没有来源关联证明也被拒绝，符合 R2a 而非恢复 actual 正例的边界。

| 固定代表例 | kernel body（µs） | 相对 R1 保存结果 |
|---|---:|---|
| GEMM WS FP16 8192³ | 2356.0859203220186 | 完全相同 |
| GQA WS FP16 S8192 H16 KV4 D128 | 856.0179174004867 | 完全相同 |
| GELU register-copy BF16 67,108,864 元素 | 71.23139047619047 | 完全相同 |
| Sum FP16 8192×8192 | 36.049199999999994 | 完全相同 |

GEMM/GQA 的 II 分别为 `5.636864947111432e-7 s` / `1.6465392847023115e-6 s`，同样未变。GQA 的 172.022 秒是 CPU 分析合计耗时，不是预测 latency 或 GPU 测量。

完整 bundle 比较分别发现 245、2111、446、33 处变化，均仅 stable_id 或 facts_digest；其他保存字段一致。GEMM/GQA native 各只有两个 finite_result_digest 和一个 periodic_schedule_digest 不同，其余字段一致；GELU/Sum native 完全一致。因此本证据支持保存的 Work、依赖、Timing 与结果数值未变，不支持“跨运行摘要稳定”的额外结论。摘要稳定性仍为已有独立 open question。

最终裁决：R2a 通过独立代码复审及本轮定向证据核对。原 SY-1/SY-2 的虚假接受路径通过明确拒绝闭合；没有把请求属性转换成实际语义，也没有为保住 complete 偷换成普通 copy。使用独立显式 arrive 的手写 WS GEMM/GQA 等原代表继续通过。

**R2b 的实际编译来源关联、普通/async 判定和 arrival 接线仍未实现，也未被本次审阅授权。** 自动 WS GEMM 的 emit_arrive 路径仍属明确 unsupported 的待恢复范围；compiled-origin Stage A 未通过状态不变。R1 的递增状态 Work shape 等独立事项不因本报告获得额外认证。本结论不涵盖全仓、GPU 性能或发布验收。
