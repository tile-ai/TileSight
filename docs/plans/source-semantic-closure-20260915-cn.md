# 源层语义、依赖和工作量缺口修复计划

状态：A/B 均完成设计、实施、回归及独立 CODE PASS；C/D 查明根因后再审具体规则。基线：`2a42be5`；工作分支 `fix/source-semantic-closure-20260915`。
上游 TileOps 固定 `ec7637d9bc886aceb861a4c99782ac9b42c614cf`；TileSight 固定 `48e4158459bee5df830ae4ab7dda541edaa3dc4d`。

## 1. 目标与边界

按 shuffle-up/tile atomic → async-copy/wait → 控制、依赖与工作量 → 其余后端投影问题的顺序处理本轮 15 个未完成测例。统一完善操作语义及结构规则，不按 kernel/Op 名称分流。不增加硬件成本模型，不读取 CUDA、PTX、SASS、cubin 或资源实测来完成解析。

正式路径不变：Python builder/get_tir → 规范化 TIR → 语义事实、值与访问关系 → workload/phase/DAG → TileSight 内置吞吐和调度 → latency。

排除本轮另 32 个工具输入值校验、2 个外部参数绑定、4 个入口意外编译、7 个多 launch domain 问题。NCU/CUPTI 队列继续使用其冻结副本，不覆盖旧证据。现有未跟踪诊断文件保留且不混入提交。

未知外部 helper 必须明确 unsupported，不能杜撰 effect/成本。FP8 的内部 call 记录一致性问题可修，但外部算法若仍不可由源层已知语义描述，则以审阅确认的边界和证据结束该项，不宣称输出了 latency。遇到新技术决策先补计划再审阅，不强求抹除所有失败。

## 2. 分阶段实施与验收

每组顺序为：设计独立审阅通过 → 实现 → 结构/工作量合同和真实源层端到端验证 → 独立实现审阅；审阅指出的问题修复后复审。无需重复跑未变化的全仓采集。

### A：shuffle-up 与 tile atomic（4 例）

对象：cumsum-row/cumprod-row-f16-8192x8192；attention-bwd-f16-s8192-h16-kv4/kv16。

- shuffle 在现有 `ShuffleCallRule` 表增加 up 模式。保留 mask、width、value、delta、线程域和源调用身份；签名约束与现有支持一致；向低 lane 越过 subgroup 起点时按真实 intrinsic 语义处理。复用通用计量与官方 generic throughput，不声称实测 shuffle latency。
- tile atomic 先核对 v0.1.12 `TLOpBuilder` 输出及 Python/IR 参数形式，注册实际 `tl.tileop.atomicadd`。不直接假定其参数与旧名称相同；若旧名称继续存在，只在其自身有效合同下保留。
- 构建源区域 read、目标区域 read-modify-write 和 tile domain；单次 phase occurrence 只计 tile 元素数，外层时间次数由循环组合计入。最终总 atomic 次数是 tile 元素×外层时间次数，不能再次乘物理 threads 或重复乘循环。标量 atomic、逐线程 atomic、显式 Parallel atomic 继续按已有合同计量。
- 不改上游 kernel、矩阵类型、不清空诊断；不把未知返回旧值当常量。

验收：真实 TIR 中新调用不再 opaque；mask/width/签名不支持仍保留诊断；shuffle 线程×迭代数量正确；atomic 源读/目标读写、非方形及切片尺寸、不会重复乘线程得到数值断言；bundle 编解码保留身份；四个原 case 走正式 `profile_source_file` 输出有限正 latency，若暴露下游新阻塞先记录并扩展对应阶段，不宣称本阶段端到端成功。

### B：async-copy 与 wait-group（1 例）

对象：gdn-prefill-recompute-w-u-from-A-bthd-tl-s8192。

- 以真实 builder 定义解释 `tl.tileop.async_copy` 的区域；保留 transport 为普通异步拷贝，不误标 TMA。
- 提交完成与等待可见性分开；`tirx.ptx_wait_group(n)` 的已完成组/仍在途组依赖采用语义上的组编号，不能当普通无副作用调用或全部同步 copy。
- 先支持本例显式 wait(0)；非零 wait 如果没有完整组语义不能静默当 0。涉及 commit 的真实语义须查 TileLang 实现，若 builder 自动提交必须在规则中明确并有来源。
- 复用现有同步图和资源成本，不另起 async-copy 特殊调度器。

验收：最小 copy→wait→use、等待前无过早消费、两次提交、同 buffer 重用及不支持 wait 的边界；原例完整建图且正式输出 latency；已支持的 TMA/WGMMA 流水边/次数不变。

### C：结构依赖及数值求解（5 例）

对象：MLA decode split1；persistent GQA causal/noncausal；shared-expert dense gate-up/down。

前两组完成后的只读复核：causal GQA 仍在 `expr:0168` 的工作量次数求值失败，required_inputs 为空，关系追溯到 block/serial/sub-index 轴，不是 tensor 输入缺失；除补整数 div 的区间规则外，还需核对相关索引运算是否导致区间过宽。gate-up 的具体同步失败是 `nonuniform_actor_branch:control:0011`，应核对执行域内局部参与线程，不能把整个 actor 强行串行或复制其公共计算。MLA 仍有访问顺序未证明与静态零距离环，需提取每条冲突边的具体版本/迭代证据。这些尚未实施，不能称已找到全部根因。

- MLA：提取具体产生 hazard 的 access、phase、region 和迭代关系，区分同轮顺序/跨迭代 carry/互斥路径，修通用 relation 或 phase 分组规则，不删边求通。
- GQA：沿 axis/定义身份求值，不按变量名绑定。causal 的 `required_inputs=[]` 不要求用户填写虚构输入。核对整数 div 的区间传播、截断方向、符号、零分母；有限索引组合优先由已有值解析器/上下文处理，不枚举大型 tensor 数据。
- persistent 保留源码 work-id 更新和退出关系，按有限迭代和 guard 描述 CTA 工作，不识别 Attention 类型。条件未知时沿既有明确场景/上界合同，不串加互斥分支。
- shared expert：先查真实尾块有效访问域与 buffer extent；有限同步证明基于已读 IR 关系。只有原条件证明成立才改变结果。

验收：每个修正有可重命名的最小结构反例；phase 时序无非法零距离环；读写量和循环/CTA 次数手算对照；无输入缺失的原例不得被改成需要输入；已支持 persistent GQA 和有限流水回归；逐例记录能否输出正式 latency。

### D：其余后端投影与明确外部边界（5 例）

对象：GEMV smallbatch；DeltaNet/GDN/GLA backward 三例；dense FP8 Attention。

- GEMV：比对 PeriodicDAG resource 列表与实际传入的 Timing，两者从同一解析结果构造，不在后端删资源。
- backward 三例：核对 shared 声明容量、作用域与配置；当前将声明相加。只有得到源层可证明的复用/生存期才收紧，不用实测 occupancy 覆盖、不放宽硬件容量。若测试配置真超限单列测例问题，不改模型做绿。
- FP8：修 operation/call occurrence 的真实身份关联；外部 helper 仍要求正式语义合同。无法由源层理解的部分保持 unsupported，列出调用和证据，不为了本例做外部函数名猜测。

验收：各例保持可审计的源层事实、明确结果/边界；修复项给出正式路径验证，剩余项独立审阅确认原因。不得把该阶段的“边界确认”表述为全量 latency 成功。

## 3. 回归与审阅材料

- 先冻结四个代表例（GEMM WS、GQA WS、Sum、GELU）的正式源层 profile，配置沿 tools/tileops_cases/cases.yaml。GPU 隐藏、TileLang cache 禁用；不运行 GPU 实测。
- 每组运行受影响合同测试及新测试，四例对照 semantic counts、工作量、依赖/同步结构、执行条件和 latency。未涉及规则的结构数必须相同；浮点 latency 相对容差 1e-9、绝对 1e-12 秒，比较不包含时间戳、进程地址、临时路径或 TVM 跨进程 hash。
- 如果通用修复确实影响原四例，应展示受影响事实和手算依据，独立审阅确认后方能更新基线；不直接替换期望值。
- 最后一次完整 CPU 测试、wheel 构建/隔离安装以及受影响真实 TIR 测例验证。保留依赖导致跳过的清单，不将 skip 当 pass。不重复 NCU/CUPTI。
- 每次生成阶段记录：变更、公式/数量、调用路径、用到的上游来源、测试命令与结果、未解决项、独立审阅结论。最终单列 15 个 case 的 before/after 与失败原因。

## 4. 目前尚需在实施前查实的细节

atomicadd 的真实 builder 字段和源/目标顺序；async_copy 的隐含 commit 语义；MLA 哪条边导致压缩环；persistent causal 的 div 区间缺口是否为全部根因；GEMV 不一致的资源名称；三例 shared 容量是否为声明累加高估。这些不凭名字或报错概括假定已查明。

## 5. 第一组暴露的后续阻塞

第一组恢复四例语义与 DAG，其中 Cumsum/Cumprod 得到完整 latency。两例 Attention backward 在修复 atomic 后暴露 shared 容量估计阻塞，完整 latency 未完成；与 D 中三例容量问题一起调查，不在 A 中修改驻留规则。D 原始测例仍为五例，另承接两例下游阻塞，原始总数不重复计算。

详情见[第一组实施记录](../validation/source-semantic-closure-stage-a-20260915-cn.md)。实现复审通过后才进入下一组。

## 6. B 的具体作用域合同（实现前独立审阅）

真实案例包含三处 `async_copy → wait_group(0) → sync_threads → 使用 shared`；第一次 wait 与 barrier 之间另有一次普通 beta copy。没有 warp-specialized 分支，也没有 `T.Pipelined` 管理这些 copy。

### 操作与事件

- 以 typed Copy builder 建立 global→shared 区域，显式 transport 标为 `cp_async`，不得走 TMA 推断。仅解释这个方向的显式 tile async_copy；pipeline pass 管理隐含提交的结构需另行证明，首轮不接纳。
- 固定 TileLang copy 实现对显式、非 pipeline 管理的 async_copy 提交一个 group，不自动 wait。按这个源语言合同，每次 tile copy 的工作量只计一次，提交编号在当前执行域内递增。
- `wait_group(0)` 只完成当前域中各参与线程自己先前提交的 group，不发布跨线程可见性；`sync_threads()` 独立负责 CTA 内发布与汇合。两种节点保留不同身份，等待节点不另造工作量。
- 仍用现有 source synchronization 的 issue/completion、wait_entry/release 事件和 DAG 投影。新增 cp_async submit/wait 类型，不把 copy 本身改成同步完成，不删除数据依赖。
- 本轮非零 wait、显式 commit 与 pipeline-managed 隐含提交混用、缺等待或缺跨线程 barrier 均保留明确 unsupported，不猜另一种语义。待后续有对应案例再扩展。

### 普通 CTA 执行域

现有同步解释器仅从 warp-specialized 分支生成执行域，因此需要补普通完整 CTA 域：由唯一 launch 的 thread-binding 轴及范围建立 `actor:generic`，不虚构 producer/consumer。复用相同有限遍历、状态、事件和数据版本证明；不得把普通线程域伪装成 WarpSpecializedActorPartition。

完整 CTA 域中的分支须对成员执行一致（可用现有域求值检查）。普通 `sync_threads("shared")` 建立全 CTA barrier，数量由已知线程域计算，不借用 NCU 或物理 warp 编号。首轮只在该完整 CTA 域支持 cp_async；不同线程域之间的 cp_async 交接另行扩展，不能将某个线程的 wait 当作全组 barrier。

### 接线与验证

同步 requirement、phase 事件所有权、传输 workload 和 native finite DAG 组装必须消费同一 protocol；不能只加 call 表却让后续走旧的同步假设。资源成本继续消费 TileSight 官方普通拷贝能力，不新增定标。

新增真实 TIR 的：单提交、两提交、等待前独立计算、同 shared buffer 复用、非零 wait 拒绝、缺 wait/barrier 拒绝、不同线程分支拒绝。核对 copy completion→wait release→barrier release→消费事件路径；拷贝数量不重复，等待前独立计算不被强行放到 copy completion 之后。再跑原始 gdn 测例及 A 的测试，四代表例的调度/成本数值保持不变。若全 CTA 有限 DAG 又暴露其他投影前提，记录并扩展该层合同后再审，不按案例名分流。
