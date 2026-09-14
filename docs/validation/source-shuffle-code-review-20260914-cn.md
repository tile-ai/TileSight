# Warp shuffle 独立代码审阅

审阅范围：`source-shuffle-20260914-cn.md`、其独立设计审阅及本轮 shuffle 实现。基线 `474b45b1c8c027c8d722ebcc00cb7722a6d95fed`。只读检查 `model/semantics/catalog/shuffle_calls.py`、`surfaces.py`、`extract.py` 的 Call/Evaluate 接入、`model/lowering/work.py`、`model/backends/tilesight/operation_costs.py` 和 `tests/test_source_shuffle_calls.py`。未审阅或修改并行实施中的 C 组依赖证明。

最终结论：**CODE REVIEW PASS。** 两个目标输入所用的 pointwise shuffle 路径静态检查未发现剩余阻塞；原 atomic 嵌套参数 Work 合同缺口已修订并复核。两冻结输入正式重放、修正后负例测试、最终 revision2 四个公开示例及外部证据归档均已完成，并抽查本地证据。不将其他 C 组输入的独立异步投影缺口归因于 shuffle。

## 1. 已修复：atomic 参数中的 shuffle 丢失 Work 成员信息

原优先级：P2。位置：`src/tilesight_for_tilelang/model/lowering/work.py`，`_atomic` 对 `_expression_histogram(..., roots_override=argument_roots)` 的调用，以及随后构造 Work attrs 的代码。以下保留原发现依据；本项现已闭合。

`_expression_histogram` 只在收到 `reuse_evidence` 时输出 `tl.work.warp_shuffle_members` 和 `tl.work.shuffle_call_assumptions`。`_pointwise` 正确传入并并入该字典；`_atomic` 没有传入，也没有把这些 evidence 合并进最终 attrs。因此类似 `atomic_add(output, shfl_sync(mask, value, lane, width))` 的已支持签名，能够被提取为 exact、进入 atomic argument 的表达式签名并由 CUDA 成本绑定识别，却在 Work 中失去四参数、成员 call ID、线程组和参与假设。

这是根据实际调用路径得出的静态结论，未把它报告成已运行的真实 TIR 失败。已有 `scalar_effect` 路径仍可为 atomic 计线程乘数，因此也不声称这里已发现32倍的计数错误。问题是同一已支持 shuffle 在不同宿主 operation 上没有遵守统一 Work 来源合同，现有 pointwise-only 测试不会覆盖它。

建议修订：atomic 参数直方图使用与 pointwise 相同的 evidence 通道，并将结果合入 Work attrs；保留 atomic 既有参与计数，避免因新成员信息重复乘线程数。也可显式将该组合判为未支持，但不能一面完整计入 shuffle 工作一面丢弃约定的成员信息。增加一个最小嵌套参数合同，断言成员参数完整、只在实际 owner 计一次、atomic线程参与因子不重复。

复核结果：`_atomic` 已传入 `reuse_evidence` 并合入最终 attrs。新增测试保留真实表达式 ownership/histogram，仅替代无关 domain/access 构造，断言 atomic+shuffle 为两项、成员 call ID/四参数及近似说明完整。本地该新增合同通过；线程参与仍由既有 scalar_effect 分支处理，新增集合仅作为已有 OR 条件之一，没有第二次乘数。真实 mixed-mask 负例也已静态复核：精确及 opaque 调用共存，opaque owner 保持不完整，不被外层已知表达式吸收。

## 2. 静态通过的核心路径

- 单表签名 resolver 同时消费结果 dtype、四参数 dtype 及字面量位置。mask/width 未知或不支持时返回未识别，表达式不会得到 `warp_shuffle` 完整标记。注册查询与实际 TIR 签名验证有明确区别。`tl.shfl_xor_sync` 的旧 surface ID `TL.CALL.SHFL_XOR_SYNC.V1` 及 opcode `cuda.shuffle.xor` 保持不变。
- Call 表达式保留四个有序 `operand_ids`；成员包含各参数 expr ID、源 Call ID、mode、mask、width、thread axis IDs、选择规则和参与假设。不会用压缩后的 Call argument 列表恢复位置。`source_validity_assumption` 明示参与有效性是假设，未把 full mask 冒充为对任意分支参与的证明。
- Evaluate 特殊接入先建立完整 shuffle 表达式，再以该根建立一个 arithmetic operation，随即返回；不会再进入原通用 Evaluate 分支创建第二个调用计数。合法表达式和 Evaluate 均使用 `resolve_tir_call_surface`。
- pointwise 的成员从 operation 自有 compute graph 提取。词法定义引用停止 compute ownership，后续使用不会重算先前 shuffle；同 operation 纯表达式复用仍以 opcode、dtype 和全部有序 operands 为键，value/source/width/mask 差异不会被粗略合并。
- `_with_execution_count` 从自有成员取得 thread axes，补上无显式 thread 变量且输入为 `scalar_state` 的线程次数。width 没有进入乘数；串行 loop 沿现有 intrinsic/lifted ownership 计一次。未引入第二套线程计数或逐 lane 图。
- 整线程组 phase 及原 buffer/定义依赖路径继续用于条件生产到广播再到消费，没有新增 CTA barrier，也未按 local/scope 去掉 shuffle 的源访问。这里静态判断依赖结构可用，真实六步路径和 carry 仍须从正式两输入结果逐条确认。
- `operation_costs.py` 继续把每项 shuffle 映射到 CUDA 的一项 issue-equivalent，并在 ScalarWorkSpec 与实际 binding provenance 中写明 generic scalar throughput、非专用标定、非通信延迟。未改官方容量。

## 3. 已执行验证与待补证据

本地使用仓库 `src` 作为 PYTHONPATH，运行：

```text
python -m pytest -q tests/test_source_shuffle_calls.py -k 'not real'
10 passed, 9 deselected
```

验证包含三种签名、旧 xor 身份、scalar_state 的32线程及5轮串行次数、相同纯表达式复用和 source/width/value 差异。首次未指定 PYTHONPATH 时因本地安装路径缺 `tilesight_for_tilelang.model` 而在收集阶段退出；修正为仓库路径后通过。这是环境路径问题，不是源码测试失败。

首轮待正式验收项：修正夹具后的真实 TIR/JSON roundtrip、Evaluate和未知签名、动态 source、官方三种 dtype binding，以及两个冻结输入的原 SHA/config 对照、三个 shuffle 各32次、两段64轮累加的 carry、六步依赖路径和有限完整时间。最新结果见第4节。并行 C 文件尚未同步时的缺模块/缺方法不作为本次 shuffle 回归结论，也未为此运行或反复重跑 fullgate。

首轮建议补 mask 差异负例。作者已加入真实 mixed-mask 负例并在 r4 通过，没有为测试放宽签名。

本次仅新增、更新本审阅文件，未修改生产实现、测试或冻结证据。原 P2 已闭合。

修订后定向复核：shuffle 非 real 合同11项、C新合同19项、旧 access relation 合同11项一并运行，结果 `41 passed, 10 deselected`。其中 C 的独立发现与结论另记于 `source-dependency-closure-code-review-20260914-cn.md`，不与本报告混合。原 P2 已闭合；随后取得的正式验收证据见第4节。

## 4. 正式重放与最终验收

以下为主会话回传的101正式执行结果，本审阅者未重复运行整批任务：

- 两个冻结输入 `bb0d1e2cad86a438`、`1fed117ec1aad93c` 均 complete，完整 body 时间均为 `4902.381104761904 µs`。每输入三个 shuffle 分别计32次，8条关键生产/消费路径及2条 carry 断言通过。时间使用文中已说明的官方 generic scalar throughput 近似，不解释为 shuffle 通信延迟标定。
- `source-tests-r2` 为112项通过、1项新负例断言错误；`r3` 为68项通过、同一负例调用 API 错误；修正后的 `r4` 为21项通过，包括该负例。前两轮失败不计为通过，最终负例以 r4 为准，也不把这些不同测试集合相加冒充单次全量测试。
- 四个公开示例 GEMM/GQA/GELU/SUM 在最终 revision2 代码下全部 complete；本审阅者已直接读取四个 profile 的 status 及四个 comparison 文件，确认 `results`、`semantic_summary`、`execution_region_plan` 与冻结基线的逐字段比较均为 true。

截至本次更新，shuffle 实现、计数/成员信息、负例及两个目标输入的正式结果已满足本轮代码审阅放行条件。

归档已落地于仓库外 `tilesight-scan-101-20260911/incomplete-diagnosis/shuffle-r1-evidence/`、`dependency-final-evidence/` 及对应 tgz。最终四示例位于后者 `revision2/replay-bmm-final/`，使用最终集成 revision2，而非早期 R1。抽查前者 `replay-r1/bb0d1e2cad86a438.shuffle-checks.json`，8条关键路径均 true，down 成员含原 Call ID 与32次计数。最后四个新Python文件仅做格式化，未为此重复运行 gate。
