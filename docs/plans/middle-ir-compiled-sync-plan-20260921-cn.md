# 中间 IR 同步与实际搬运方式补充方案

> 后续修订：请求属性的接受规则以 [R2a 方案](middle-ir-audit-remediation-plan-20260921-cn.md)及[已审阅实施](../validation/middle-ir-transport-remediation-20260921-cn.md)为准。下文请求意图不构成实际异步完成证明。编译事实关联仍停在 Stage A，未接入产品；正式 profile、examples 与联合路径迁移也尚未完成。

日期：2026-09-21。版本：v0.2，独立设计审阅通过，仅获准开始 Stage A。
审阅结论见[设计审阅](middle-ir-compiled-sync-design-review-20260921-cn.md)。
执行状态：首个 BMM 探针已运行，Stage A 尚未通过；
见[实验结果及停止点](../validation/middle-ir-origin-probe-20260921-cn.md)，尚未开始 B/C。
实施范围：`experiment/middle-ir-semantics` 实验分支；正式仓库不变。

## 1. 目标与当前状态

保持 LowerTileOp 前的 IR 为结构、逻辑地址和工作量的主要来源，
补充官方后续 IR 中真实出现的同步及 copy 转换结果，交给现有依赖、Phase 和 TileSight 路径消费。
不读取 CUDA 文本、PTX 文件、cubin，不调用 NVCC，不执行 GPU kernel。

先完成了[同步检查点实证](../validation/middle-ir-thread-sync-inspection-20260921-cn.md)，
再进行[独立现状审阅](../validation/middle-ir-sync-evidence-review-20260921-cn.md)。
现状审阅的结论是 NEEDS DESIGN：可以据此设计，不代表同步位置已能跨层关联，
更不是现实现 CODE PASS。本方案须另行通过独立设计审阅后才实施。

当前受影响 17 例均已解析出语义和工作量，但仍未得到 latency；
上一轮包含四个回归例的 21 例结果为 4 complete / 17 unsupported。
不能把这 17 例全部归为“缺 barrier”，也不承诺本方案能消除其中无关的 CTA、地址和值解析问题。

独立现状审阅的 P1 项均纳入第 5–7 节；不得以本方案已起草替代设计审阅结论。

## 2. 已确认的问题及处理方式

| 问题 | 证据 | 本方案处理 |
|---|---|---|
| wait 不等于跨线程发布 | BMM 在 ThreadSync 后新增 wait 后同步 | 观察实际同步，保留 wait 和发布两个事件 |
| 还存在缓冲区复用同步 | BMM 逻辑 A / C shared 分配实际复用物理空间，新增相关同步 | 保留已插入的顺序约束，不按逻辑 buffer 不同而删掉 |
| 部分线程同步 | GLA 的实际 storage_sync 带参与数 128 | 保留线程域和具名 barrier 参数，不扩大为整 CTA |
| loop 标记不等于实际 async | Mamba 同一提交区含异步 copy 和普通带转换存储 | 按操作确认实际结果，不把整个提交区一律归为 async |
| 普通 T.copy 也可能没有改写成功 | managed copy 的 injector 可返回普通存储 | 请求属性与实际搬运方式分开 |
| IR JSON 恢复布局失败 | BMM / Mamba frozen JSON 失败、fresh builder 成功 | lowering 使用内存中的对象，不删布局元数据、不用该失败判定 kernel 错误 |

两种标记不能使用同一条简化规则：

- `T.copy(no_implicit_async_commit_wait=1)` 属显式 async 语义，
  不因 `tl.enable_async_copy=False` 自动失效，但仍可能因没有可转换存储而返回普通存储。
- `T.parallel` 的 `parallel_async_without_async_commit_wait` 与
  `parallel_prefer_async`、目标能力、`tl.enable_async_copy` 共同影响转换。
- ThreadSync 的插入之后还会做 partial-sync 重写；参与数等不满足条件时可能移除同步。
  因此源代码规则和 pass 前后计数都不能代替最终 IR 中实际存在的同步。

## 3. 方案选择

| 方案 | 决定 | 原因 |
|---|---|---|
| 看到 wait 就补 barrier，复制 TileLang 的插入规则 | 不采用 | 漏复用同步、部分线程重写和配置差异，形成第二套编译器规则 |
| 只读最终 device IR，重新恢复全部 tile 与逻辑地址 | 本轮不采用 | 改动范围远超同步问题，破坏已验证的工作量与缓存信息来源 |
| 在中间 IR 提前运行 ThreadSync | 不采用 | 改变官方 pass 顺序，未证明适用于尚未展开的 tile 操作 |
| 中间 IR 主体 + 官方后续 IR 的小型补充记录 | 选择，先验证可行性 | 复用现有树、工作量和依赖模块，不猜测未发生的转换 |

选择最后一种并不意味着跨层关联已经成立。Stage A 必须验证它；失败则修改设计，
不能自动换成名称、顺序号、buffer 名或相似代码匹配。

## 4. 数据流和职责

```text
同一 builder、参数、target、pass 配置
  → 官方 lowering
     ├─ LowerTileOp 前：原始中间 IR → 语义树 / 值 / 逻辑工作量
     └─ 后续检查点与最终 device IR：同步 / 实际搬运方式 / 来源关联
          → 校验后的补充记录
  → 现有同步计划与事件依赖
  → 现有 Phase 工作量 / 官方 TileSight 成本 / DAG / kernel 时间
```

主要边界：

1. 工作量、地址范围仍由中间 IR 的同一套事实负责；不得把展开后的指令次数再次计费。
2. 补充记录只说明发生了什么转换、同步属于谁和位于哪里，不估算 barrier 或指令成本。
3. 完成、发布、缓冲区再使用是不同约束；不通过删除依赖或降低完整性要求得到 latency。
4. 所有新增事实明确标注 `pre_lower_tile_op` / 对应 pass / `device_ir` 来源。
   修正实验入口把中间层一律写成 `semantic_tir` 的来源描述；原高级 IR 模式名称和行为保持不变。
5. 不恢复历史 `physical_overlay` 或旧 CUDA 解析路径；现有 `assess_source_dag`
   对旧 physical overlay 的拒绝仍保留。补充合同与该旧路径独立。
6. 不按 GEMM、Attention、BMM 等类别路由；本文名称仅标识测试样例。

## 5. 先验证来源关联，再定义产品接线

### 5.1 Stage A 的候选关联方式

先在实验工具中为中间 IR 的操作及结构边界分配 origin ID，
候选使用仅供追踪的 IR metadata / AttrStmt，把它随官方 lowering 向下传递。
origin ID 可以由单次中间 IR 的稳定遍历生成，但不能凭“下层第 N 条指令”对应“上层第 N 个操作”。

需要关联的最小单位：tile 操作、每条 BufferStore、显式控制调用、循环与分支边界。
不是每条算术表达式，也不建立 SASS / CUDA 指令到 Python 的映射。

候选标记可能影响 pass，不能先假定它透明。对相同 fresh builder 输入做未标记与标记两组官方 lowering：

- 剥除仅由本工具添加的 metadata 后，比较检查点和最终 device IR 的结构等价性。
- 允许绑定变量的 alpha-renaming；不得忽略同步调用、操作、类型、谓词、布局、循环、顺序或分配。
- 不仅比较节点数，也不通过重新排序、删 barrier、删 layout 使比较通过。
- 不以 JSON 布局往返作为这个对照的输入；每组都从 fresh builder 构造。

同一 origin 可因展开复制而出现多次，必须能用父结构与坐标关系解释；
不能把复制出的节点都当成独立逻辑工作量。
标记被丢弃、融合后身份不唯一、或无法证明坐标关系时，记录具体未匹配对象。

第一轮只覆盖固定 H200 / CUDA target、当前已核验的 TileLang/TVM 实现和测例中的有效配置，
以及本方案明确列出的两个禁用对照。保存完整 pass 执行序列，
ThreadSync 的 shared / shared.dyn 身份必须由已验证的 pipeline profile 确认，
不能把 `ThreadSync-1/2` 调用顺序本身当产品合同。
未验证的编译器版本、自定义 pass 或配置组合先报告未支持，不能沿用旧来源关系。
不修改上游编译器来使 origin 保留；若候选方式需要上游修改，停止本轮自动回填并重新讨论。

### 5.2 同步的落点

能够接入 DAG 的补充同步必须同时具有：

- 对应 kernel / 编译配置 / 中间 IR 身份；
- 对应结构位置，例如某操作前后、循环 body 入口、循环出口；
- 最终存在的同步形式、参与线程域、barrier 身份及计数（如适用）；
- 前后操作关系和跨轮位置，不能只有一个模糊的“所属循环”。

观察 ThreadSync 前后以识别其贡献，再以最终 device IR 确认同步是否保留或改写。
若后续 pass 改变了结构而关联未能跟踪，不能消费旧检查点的位置。
一个同步若落在单个 tile 操作的展开内部，不能擅自挪到该操作前后；
只有已有操作合同明确覆盖其内部顺序时才记录为内部实现，否则列为未解析。

已在主体中存在的同步通过 origin 关联同一事实，不能重复添加。
新增同步在已有同步计划中形成事件；有完整关系证明后，交给原事件投影去决定 Phase 边界。

`shared` 与 `shared.dyn` 两种 storage sync 在确认参与域后都要支持；
具名 barrier 身份以 kernel / CTA / domain 为作用范围，不把编号当全局身份。
CopyGroups 的 publish 只表示已完成 copy 的发布，不表示旧消费者已离开槽位；
消费者完成到覆写的约束仍由同步事件与现有访问版本证明负责。
物理 allocation 合并关系用于解释编译器新增的复用同步，不改写逻辑工作量或缓存访问 ID。

### 5.3 实际搬运方式

以关联后的操作为单位识别 `async_copy` / `ordinary_copy` / `mixed` / `unresolved`。
例如 Mamba 两个不同 origin 可以分别判为异步和普通，不将整段 commit 范围一律归为异步。

若同一个逻辑操作的展开同时含异步与普通访问，第一轮不猜比例、不按物理指令次数重新计费：
记录 mixed 并拒绝依赖该精确分组的完整流水分析，作为独立待补能力。
识别出实际全部普通的操作时，保留同步操作完成语义，不产生异步 completion 或重复 workload。

空 commit 保留组序号；wait 只完成相应组，不隐含发布。
不要因为没有 async request 就把真正存在的空 commit 判为未知操作，
但也不能用“空组”掩盖未归属的异步访问。

## 6. 中央合同和模块安排

Stage A 先用实验记录，不修改正式函数签名。
通过后，在 `contracts/source/compiled_ir.py` 集中定义小型冻结记录，
复用既有表达式、线程域、内容摘要和 JSON 编解码规则，不建立第二套 schema 系统。

| 记录 | 必须保存的内容 |
|---|---|
| CompilationIdentity | adapter 基线及 dirty 文件摘要、TileLang/TVM 实际源码及加载库身份、target/host target、原始及有效 pass 配置、输入特化及中间 IR 摘要、检查点/pipeline profile |
| OriginBinding | 中间 fact / region ID、下层来源、父结构和坐标关系、关联状态与证据 |
| CompiledSyncFact | 最终同步操作及参数、线程域、结构落点、是否已有源同步、关联证据 |
| CompiledTransferFact | 操作 ID、请求属性、实际搬运分类、关联到的访问 ID、未解析原因 |
| CompiledIRSupplement | 上述记录、完整性状态、不能消费的记录和原因、内容摘要 |

符号参数沿用现有表达式求值，不能把未知参与数或 iteration slot 当常数猜测。
编译事实不声称是 runtime 观测；barrier 总计数和 pass 名也不是关联证据的替代品。

拟修改模块：

- `model/frontend/compiled_ir.py`：仅负责官方 lowering 捕获、来源关联和补充记录产生。
- `model/semantics/catalog/async_copy.py`：请求属性语义；不再独自决定已发生的 async 转换。
- `model/semantics/extract.py`：消除请求字段与已确认 transport 的混用，保留原始请求证据。
- `model/graph/synchronization.py`、`copy_groups.py`：消费经过校验的实际操作和同步，
  完整 CTA / 部分 actor 共用组协议；参与域、发布范围分别验证。
- `model/analysis.py` 的 `SourceDAG`：显式携带可选补充记录，供现有消费链使用；
  bundle 的历史 overlay 字段不启用。补充记录进入同步/结果的身份与摘要校验。
- `tools/scan_middle_ir.py`：实验模式显式选择并记录信息边界，不能静默换路径。

没有补充记录的原高级 IR 路径保持既有合同；选择新的编译同步模式后，
身份不符、缺少必需关联或部分记录无法解析，必须明确失败，不能自动退回原路径并声称完成。

具体而言，原 source-only 模式对 managed flag 的解释只代表源层请求/建模假设，
不声称已确认编译后传输；本轮不追溯改写其旧实验结果。
新的 compiled 模式必须在构造协议之前使用实际转换证据：
确认普通存储就采用普通完成语义，确认 async 才建立 async completion，mixed/unresolved 则拒绝相关完整证明。
不能先按 `extract.py` 中旧的 cp_async 推断建立事件，再只在报告里补一个不同标签。

主体和补充必须来自同次 lowering，不将 fresh builder 的后续事实拼到旧冻结 source 上。
捕获失败、JSON 恢复失败、编译失败分别保留状态；消费方同时验证状态、身份和检查点完整性，
不能依据脚本退出码为 0、残留文件或空 supplement 推定成功。
每次取证使用新目录，不覆盖旧证据。

## 7. 分步实施与验收

| 阶段 | 工作 | 验收后才可继续 |
|---|---|---|
| A 关联可行性实验 | 追踪标记、官方 pass 对照、同步落点、实际 copy 分类 | BMM 的所有相关发布/复用同步能定位；另外三例及四个原回归例完成等价性与关联清单。任何被消费的关联必须唯一可解释；标记不能改变最终 IR。不能关联的形式列明，不能宣布已支持 |
| B 合同与接线 | 中央记录、身份、编解码、显式模式、来源显示 | schema 往返、身份错配拒绝、补充同步不重复、缺失补充不静默回退；原高级 IR 入口不变 |
| C1 完整 CTA | BMM 实际 copy 组、wait、发布和循环复用进入现有事件图 | BMM 同步及访问版本验证完整、官方 TileSight 输出有限正 latency；禁用同步对照不能得到同一份“完整”同步证明 |
| C2 部分 actor / 混合提交区 | GLA 的参与域；Mamba 和 Conv2D 的并行存储、普通存储及 mbarrier/commit 归属 | 三例逐项校验动作数量、线程域、组完成、发布和工作量唯一计费；属于本方案的阻塞解决。若出现其他失败需给出具体首个阻塞及证据，不能标端到端完成 |
| D 合并回归与审阅 | 受影响 17 例 + 四回归例、相关测试一次；独立代码审阅 | 新支持路径语义/工作量/同步/TileSight 消费闭合；四个原回归例无未解释退化；审阅通过后才安排全仓扫描 |

A 没有通过时，停在实验结果和修订设计，不先实现 B/C 的推测逻辑。
A 的结果必须列出获准接线的结构/操作/配置范围和未通过范围。
BMM 关联通过只允许对应完整 CTA 子范围，不能顺带许可尚未证明的 partial actor 或 mixed-source 处理。
开展 C2 前必须有对应关联证据，并确认其满足本节门槛；若需改变关联机制或接线边界，应先修订设计再审阅。
C 阶段不能仅移除 `actor:generic` 限制：
必须按参与线程的组和完成范围消费，并保持具名 barrier 的到达计数及 generation 约束。
混合 mbarrier 与显式 commit 只能在两者归属被证明时接入，不直接删除原来的拒绝检查。

Stage D 后全仓模型扫描一次，沿用固定 272 项清单，逐项输出新旧状态与耗时；
不重新采集 NCU/CUPTI，不借本轮修同步扩展到所有剩余问题。
如果实现审阅修改影响了某组，重跑该组；不在每个小提交后重复全仓扫描。

### 必要反例，不扩展成无边界加固

- wait 没有相应已提交组；有 wait 但缺发布；slot 提前覆盖。
- 同一提交组的多个 copy、空组、wait(N) 保留最近 N 组。
- 128 线程 actor 与全 CTA 同步不混用；参与数不符不计为已发布。
- 一处转换成功、一处普通存储；同一 origin 混合则明确不支持。
- 构造真实普通 managed `T.copy` 的 injector 未转换、实际同步 fallback 的小例，
  以官方 lowering 输出核实；不能只用 parallel 的 Mamba/Conv2D 替代。
  验证普通工作量仍保留、不生成 async completion、周围空 commit/等待得到正确处理。
- 关闭 ThreadSync、关闭自动 async、普通 managed copy 的显式语义三种配置不混淆。
- 标记遗失/复制不明/同步落在展开内部不明/配置或 IR 摘要错配，均不能静默接入。

用小型构造覆盖这些合同；真实 BMM/GLA/Mamba/Conv2D 验证其适用性。
不是为每个 kernel 追加一种规则。

## 8. 基线、耗时和结果解释

四个回归例及上一轮中间层预测值（µs）：

| case ID | kernel-body latency |
|---|---:|
| gemm-ws-f16-8192 | 2356.0859203220186 |
| gqa-ws-f16-s8192-h16-kv4-d128 | 856.0179174004867 |
| gelu-regcopy-bf16-67108864 | 71.2313904761905 |
| sum-simple-f16-8192x8192 | 36.0492 |

无新同步/搬运事实时，工作量、依赖及 Timing 应相同；浮点比较 `rel_tol=1e-9, abs_tol=1e-12`（秒）。
若真实编译证据要求改变结果，必须逐项展示新增/改变的事实、边和 Timing 影响并经审阅，
不能简单改期望值，也不能为了保持旧数值忽略真实同步。

复用上一轮 196 passed / 1 skip 的测试清单并加入新合同测试；这是相关回归基线，不冒充全仓测试。
全仓 272 项中间层扫描的原始基线是 191 complete；它不同于高级 IR 路径的扫描结果，不混用分母。
测试中保留 semantic/work/sync/native 四个独立状态。

lowering 时间、关联时间、建树/工作量时间、TileSight 时间分别记录；
逐 CTA 不重复 lowering 或建图，补充记录按编译输入复用。
审阅期间只读旧证据，禁止反复重跑昂贵扫描。

实验仍在 dirty worktree：记录基线 commit 与实际修改文件 SHA256，
不伪装成干净 commit。183 的五文件 preview 兼容覆盖在实施前列明并记录 hash；
不据此声称 wheel 安装一致。本轮不处理发布或 push，另需用户授权。

## 9. 暂不纳入本方案

多 launch、一般非连续地址证明、其他 CTA 状态/工作量缺口、精细寄存器或指令成本、
新成本定标、数值误差校准、全仓 NCU/CUPTI 重采集。
IR 布局 JSON 往返缺陷单列 open question；本轮使用 fresh builder 不代表它已经修复。

Stage A 若暴露无法保持语义的标记机制或难以关联的编译变换，先报告事实、修订本方案并再审阅，
不不断叠加启发式来宣称成功。
