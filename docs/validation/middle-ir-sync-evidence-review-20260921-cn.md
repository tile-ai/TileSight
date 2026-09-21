# 中间 IR 同步证据独立审阅

日期：2026-09-21。结论：**NEEDS DESIGN**。

现有证据足以支持下一步制定“LowerTileOp 前主体 + 后续编译 IR 同步补充”的计划；尚不足以证明跨层关联可实现，或证明当前分析已取得完整同步语义。本结论不是 DESIGN PASS，更不是 CODE PASS。应先写计划、再独立设计审阅，通过后才实施。

本次只读检查已有文档、实际 `.tir`、summary、取证脚本、当前 copy-group 实现及固定 TileLang 源码；只新增本文。没有修改实现、测试、kernel、pass 配置，没有运行全仓扫描、GPU、codegen 或新增测试，没有 commit。此前报告的 196 passed / 1 skipped 与 21 例中 4 complete / 17 unsupported 是既有结果，本次不重新认证这些数字。

## 1. 核验依据与可信范围

以下路径以仓库旁 `gemm-lowering-inspection-20260921/` 为证据根目录 E，以仓库旁 `tilelang-v0.1.12-source/` 为源码根目录 T。

- 已完整阅读本仓库 `docs/validation/middle-ir-thread-sync-inspection-20260921-cn.md` 与 `middle-ir-copy-groups-20260921-cn.md`。
- 核对 E 中 `thread-sync-inspection/summary.json`、`thread-sync-fresh/summary.json` 及四例关键检查点 `.tir`，尤其核对实际调用位置与线程条件；不是只依据报告文字。
- 检查 E 的 `inspect_thread_sync.py`。脚本遍历真实 TIR Call 计数，调用 `lower_to_host_device_ir`，捕获 LowerTileOp 和两次 ThreadSync 前后，再保存 device IR。T 的 `tilelang/engine/lower.py:259` 确认该接口止于 host/device IR，不执行后端 codegen。
- T 的 `VERSION` 为 `0.1.12`，`.git_commit.txt` 为 `2d63708c8ad57196051c4636a1167c5453c73a48`。这是本次所读源码身份；不能仅靠目录名证明远端运行二进制与之严格相同。

计数核验结果与已有文档一致。下面都是静态 `tirx.tvm_storage_sync` 节点数，不能作为动态 barrier 次数或完整 CTA barrier 次数。

| 原配置测例 | ThreadSync 前 | shared 后 | shared.dyn 后 | 禁用对照最终值 | LowerTileOp 后真实 cp_async 节点 |
|---|---:|---:|---:|---:|---:|
| BMM，fresh builder | 0 | 3 | 6 | 0 | 6 |
| Conv2D，冻结 JSON | 1 | 1 | 5 | 1 | 0 |
| GLA，冻结 JSON | 1 | 3 | 6 | 1 | 2 |
| Mamba，fresh builder | 5 | 8 | 11 | 5 | 3 |

最后一列的调用身份为 `tl.ptx_cp_async`；`.tir` 打印名为 `T.ptx_cp_async`。不能混淆打印名、实际 op 身份或硬件指令数量。

BMM/Mamba 冻结 JSON 两种配置均报布局不一致，`checkpoints=[]`；fresh 两种配置成功。这支持“冻结重放失败不等于 kernel 同步错误”，但没有定位 JSON 往返错误根因，也没有证明 fresh 输出与旧冻结主体可安全混搭。必须保持两类证据分离。

## 2. 主要问题与严重性

### P1：跨层同步位置和操作归属尚未证明，是计划的首要门槛

T 的 `tilelang/cuda/pipeline.py:117` 执行 LowerTileOp，随后还有布局展开后的指针降低、flatten、vectorize、storage rewrite、loop unswitch/unroll、条件移动、host/device split、shared allocation 合并、proxy fence 等，直至 `:231`、`:232` 两次 ThreadSync。原来的 tile copy/gemm 在 LowerTileOp 后已经消失。

真实 BMM 足以展示困难：主体中有层层匿名 sblock、逻辑三维 buffer、tile copy/gemm；后续 IR 有 swizzle 地址、展开的 WGMMA/等待，以及新 host/device 函数。相同循环名、操作类型或出现顺序不是唯一身份。多个 copy 展成多个操作、多个缓冲共享底层 allocation、barrier 插在循环边界或展开操作内部都需要明确处理。

计划必须先验证同一次编译中的可靠来源关联。至少保存原操作/存储归属、循环及迭代对应关系、分支谓词、线程域、同步在操作之前/之后或内部的位置、合并后的 buffer 关系；来源标记只是候选方案，尚无证据证明任意标记会穿过所有 pass。不得用 kernel 名、buffer 文本名、节点 ordinal 或“最近的 wait”作替代匹配。不得将后续 IR 文本解析作为产品入口。

验证应包含标记失效、重复相同操作、展开/克隆、分支和多函数等失败情形；关联不唯一、来源丢失、同步位于主体不可表达的操作内部时必须拒绝该范围。若用标记取证，须证明剥除自有标记后，编译结果与未插标记的官方结果结构一致，包含顺序、同步、类型、布局和控制流，不能只比较节点数。未通过前不接入事件图或成本结果。

### P1：当前普通 T.copy 也把异步意图直接用于协议，需要统一修正边界

本仓库 `model/semantics/catalog/async_copy.py:22` 的 `is_managed_async_copy` 依据 `tl.tileop.copy` 和 `no_implicit_async_commit_wait=1` 判定；`model/semantics/extract.py:1591` 随即赋 `transport="cp_async"`；`model/graph/synchronization.py:424` 将其作为 `cp_async_issue`。这些判断没有验证真实 lowering 结果。

T 的普通 copy 路径有两个不同的门槛：

1. `src/cuda/op/copy_analysis.cc:353` 检查目标能力、global→shared 与 dtype 相同；`:653` 对显式/managed 请求在能力不满足时返回 Unsupported。这里明确暂不检查 vectorize 宽度。
2. `src/cuda/op/copy.cc:788` 调用 injector；`:799` 起在 managed 请求没有任何 eligible store 被改写时明确返回原 `lowered_loop`，即同步 fallback。injector 的 `src/cuda/transform/ptx_async_copy_injector.cc:353` 之后还检查地址可线性化、lane 一致性和合法字节宽度。

因此计划不能只扩展 parallel annotation，同时保留普通 T.copy 的旧假定。两种入口都应区分“请求”“实际转换”“同步 fallback”“无法确认/编译失败”。只有有证据归属到实际异步访问的部分进入相应提交协议；fallback 保留正常访存语义和工作量；编译失败保持错误。

配置语义不能简化为一个总开关：`src/cuda/op/copy.cc:757` 将 no_implicit 标记视为 explicit_async_semantics，因此普通 managed T.copy 不会仅因 `tl.enable_async_copy=False` 而禁用；parallel 路径在 `src/transform/lower_tile_op.cc:1511` 使用 target capability 与 `parallel_prefer_async || (enable_async_copy && parallel_async_without_async_commit_wait)`。不同入口必须以实际结果为依据，不能照搬其中一条规则。

### P1：Mamba 已有同组同步/异步混合，annotation 不足以决定提交归属

E 的 `thread-sync-fresh/mamba-chunk-scan/original/before-LowerTileOp-1.tir:63` 与 `:69` 两个 parallel 循环都带相同 async annotation，分别写 `c_tile` 和 `state_tile`，随后共享一次 commit。`state_tile` 的 RHS 包含类型转换。

对应 `after-LowerTileOp-1.tir:87` 的 `c_tile` 已为 cp_async，`:93` 的 `state_tile` 仍为普通带 Cast 的 BufferStore，`:94` 才是 commit。这是原配置内直接存在的反例，不依赖人为禁用 async。

Conv2D 原配置 `tl.enable_async_copy=False`，其 annotated loop 在 `thread-sync-inspection/conv2d_kernel-explicit-f16/original/after-LowerTileOp-1.tir:42` 仍为普通存储，而 `:43` 的 commit 及 `:47` 的 cp_async_barrier_noinc 仍存在，整例没有真实 cp_async。不能看到 commit、barrier_noinc 或 annotation 就虚构异步传输。

计划需按具体原操作及访问证明归属；一个来源若被分为同步/异步两部分，必须有覆盖与互斥证明才可分配工作量，不能按计数猜比例。最小范围可以明确拒绝无法分解的混合来源，同时保留 Mamba 中独立来源可区分的事实。同步 fallback 周围保留的空 commit/等待/通知必须按真实控制语义处理，不能为了迎合当前 `commit_requires_managed_copy_contract` 检查创建虚假 copy。

### P1：wait 完成、线程发布、缓冲复用必须分别处理

`model/graph/copy_groups.py` 的 pending/completed 分离、wait 保留最新 N 组、空 commit 占组位置、publish 不完成 pending 请求，这些局部协议选择与取证方向一致。已有测试验证了这些局部约束；它们不证明完整编译后依赖。

E 的 BMM `after-ThreadSync-2.tir:46` 是循环开头 shared.dyn barrier，`:53` 是 wait 后 shared barrier，`:108` 是写回前 barrier，`:111` 是写回前 shared 存储与全局写回之间的 barrier。`:20` 和 `:21` 的 `a_smem`、`c_smem` 都指向 `buf_dyn_shmem` 偏移 0，证明有逻辑 buffer 间的物理复用。

计划须同时覆盖 copy 完成→跨线程消费，以及旧消费者完成→后续覆写/复用，不可只补 wait 后发布。主体的逻辑 buffer identity 不足以排除编译器合并后的别名；需要能表达这些实际同步边界，或对此范围保持 unsupported。CopyGroups 在 publish 时清空 completed，仅负责复制协议，不能被当成消费者已经退出槽位的证明。

还要明确 `shared` 与 `shared.dyn` storage sync 的含义和规范化边界。当前 `synchronization.py:478` 仅将单参数 `"shared"`、generic actor 识别为 full CTA 发布；后续 IR 的单参数 `"shared.dyn"` 不能因字符串不同丢弃，也不能绕开参与域检查直接改成完整 CTA。

### P1：partial actor 不能由 wait 或 barrier 参数数量推成完整 CTA

GLA 的 E `thread-sync-inspection/gla-decode-native-b64-h16-d128/original/after-ThreadSync-2.tir:53` launch 256 线程，`:81` 起分区，`:102`、`:107` 为 `(shared.dyn,3,128)`，`:112`、`:121` 为 wait 后 `(shared,3,128)`，实际位于 `tx>=128` 的 else 分支。

T 的 `src/transform/thread_storage_sync.cc:240` 的 ThreadPartialSyncRewriter 使用线程 bounds 将单参数 shared/shared.dyn 改成 `(scope, barrier_id, count)`；`:298` 对非 32 倍数 count 还会移除该同步。因此“源码说 wait 后插 barrier”都不是最终存在性/参与范围的充分合同。

需保留实际线程集合/谓词、barrier 身份、期望 count、动态 generation，以及生产者和消费者覆盖关系。barrier id=3 不能作跨 kernel 全局身份或固定 actor 路由。最小实现允许仅接受经证明的完整 CTA，GLA/Conv2D 则清楚报告 partial actor 未支持；不能为了输出 latency 扩大参与集合。把 partial actor 全面支持并入第一阶段并非必需。

### P1：证据来源和配置必须成为显式合同，不能悄悄混用两个编译对象

脚本的 original/disabled 仅覆盖 `tl.disable_thread_storage_sync`，其错误写入 `status="error"`，这适合作为人工检查工具。源码 `thread_storage_sync.cc:1901` 在禁用时原样返回，因此 disabled 仍出现 pass before/after 回调，不能把“看到了 ThreadSync pass”当“执行了同步补入”。原来显式存在的同步也不会全部消失。

但脚本没有为每次编译保存完整源对象身份、编译器/TVM 二进制身份、完整 pass 执行配置及来源映射。summary 的检查点 `ThreadSync-1/2` 是调用 ordinal，不携带 scope；当前可以通过所读 pipeline 核对，生产合同不能依赖这一偶然序号。脚本 broad except 后进程仍可能成功退出；消费者必须读 status 和检查点完整性，不能以退出码或残留 `.tir` 推定成功。原冻结路径初版 summary 没有 source_mode 字段，也说明不能只靠最新脚本文本倒推旧产物模式。

本仓库 `model/semantics/extract.py:463` 的 FactSource 当前硬写 kind/checkpoint=`semantic_tir`；`model/analysis.py:60` 拒绝旧 physical_overlay/compiled_constraints。计划需显式区分主体真实检查点与后续编译证据，不能把 after-ThreadSync 事实伪装成原输入事实，不能直接复活被禁的旧 overlay 通路。

最小取证合同应包括同次 lowering 的输入/主体摘要、原始及有效 pass 配置、target/host target、编译器及 TVM 身份、实际检查点/scope、完整性状态、每条补充事实的来源和映射依据。若改为 fresh builder，主体与补充必须一起重取；不能新 builder 的后续 IR 补到旧 source.json。序列化重放失败应保留为独立错误，不能删 layout、忽略异常或伪造空补充后标 complete。

## 3. 对下一份计划的具体要求

1. 第一阶段只验证上述证据合同、操作/存储实际 transport 和同步锚点可关联性；明确输出通过/不支持/错误以及停止条件。不得把“已能取到后续 IR”写成“已证明同步可回填”。
2. 指定起止检查点与支持的 target/pass 范围。两次 ThreadSync 之后仍有其他 pass；需证明选定同步证据与最终 device IR 对应。对新版本、禁用 pass、未知自定义 pass/config 必须验证合同或拒绝，而非继续套固定版本规则。
3. 给出小的来源/补充契约及现有 SourceDAG→同步→事件→成本各层的职责。工作量仍由原操作拥有，控制补充不能重复复制或算术成本；关联到异步实际访问不等于把整个展开后的指令图重新计费。
4. 分别定义原本显式同步、编译器新增同步、作用域改写、同步/异步 fallback 的处理。若已有主体同步与补充指向同一事实，只保留一次；重写后身份必须有来源，不能靠总数去重。
5. 写明受限范围的接受标准。最小范围可以是结构可证明的完整 CTA、可证明矩形访问和纯 transport 来源；partial actor、非连续访问、操作内部同步、无法拆分的混合来源可继续 unsupported，但报告不能称其已修复。
6. 验证矩阵至少包含：BMM wait 发布及循环/物理复用；Mamba 同 commit 区内 mixed transport；Conv2D async 禁用但保留控制调用；GLA partial actor；禁用 ThreadSync；重复操作与标记丢失/歧义；输入版本/配置不匹配；序列化或 lowering 失败；现有显式同步去重。新增有效事件必须能追溯到实际 IR，缺失证据的反例不得 complete。
7. 只有设计独立审阅通过才进入实现。设计通过之后，代码验收还需要实际运行范围明确的测试与代表测例，不能用本次静态证据审阅替代。

## 4. 最小可行替代与停止点

优先可行替代是先提供同次编译的同步/transport 旁证及逐条映射诊断，暂不接入成本。它能确认捕获、版本合同、标记是否影响编译及来源存活情况，也能给出明确失败点。

如果可靠来源标记不能存活，或必须改编译器才能证明多对多映射，应停止自动回填并回到设计：可另行评估编译器输出来源映射的正式支持，或只接受无需猜测的受限结构。不得静默改用名字/ordinal，也不得把 ThreadSync 提前运行到 tile 操作仍在的阶段并假设语义等价。

仅对“源码规则承诺 wait 后补 sync”的方案不建议作为第一替代：它遗漏了 conflict/reuse 同步，并受禁用配置、partial rewrite、后续 pass 影响。若将来设计此方案，仍需独立且明确的编译器版本/作用域合同与实际结果核验。

本次确认了方向需要的事实，也确认了阻止直接实现的缺口：后续 IR 有必要信息，但来源关联、实际 transport 和完整同步边界仍需设计与验证。当前应保持 **NEEDS DESIGN**。
