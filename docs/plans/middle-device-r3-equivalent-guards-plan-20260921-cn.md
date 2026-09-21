# R3 子项：等价守卫下的私有标量 reaching-store 证明

日期：2026-09-21。状态：**调查完成，待独立 DESIGN REVIEW；未实施产品修改。**

范围仅为 `shared-expert-dense-down` 与 `shared-expert-dense-gate-up` 在 R1 新图中保留的一个输出写写冲突。不覆盖 MLA、FP8 的依赖问题，不增加 device 同步、成本模型、kernel 类别分流或任意谓词求解器。

## 1. 证据身份与实际访问

只读输入：`tileops-dev:/home/ang.gao/r1-occurrence-20260921-fRF8zO/r1-semantic-replay/{case}/bundle.json.gz`、同目录 `result.json` / `capture.json`，及此次回放实际使用的 `tools/tileops_cases/sources/src/tileops/kernels/grouped_gemm/template.py`。调查没有调用 builder、lowering、codegen、NVCC、GPU 或 latency。仅解码现存 bundle，查询 AccessRelationIndex、SourceAccessProofs 和 project_dependencies。

| 输入 | SHA256 |
|---|---|
| down / bundle.json.gz | `2619db4453bd767557797e901012aaea0f24401e5cb4b4f7a9164cd10915f2ae` |
| gate-up / bundle.json.gz | `54c41dfbd48464662ad4e7160d4f009009d8134f63dc8523a8ea83228e44cee8` |
| template.py（本地与回放副本相同） | `5ced9a9f69ff283a44b0481d8f379c0ca42545e3230d5bb69bb67370e8601400` |
| dependency_proofs.py | `4f7cf97aa41e64d4904d3025c205c0cc667c22e3fa61d4fb45aa1f258c49c4ba` |
| access_relations.py | `b8b3ad0e87e8a270c6442e781cf7d761dc627519c1aea990f7557e0b40ef37bf` |
| dependency_projector.py | `cf164d4588c2bd2d7bb325d7bbe2d7a1933b37664a4bbace6bfb0a3ff567127e` |

原始只读查询日志：同远端工作目录下 `shared-expert-proof-details.txt`、`shared-expert-investigation.txt`；查询脚本 `probe_shared_expert_proofs.py`、`inspect_shared_expert_r3.py` 只读取事实。这些是调查辅助文件，不是产品入口。

两例的 spec 都是 DENSE、block_m=128、block_n=256、block_k=64、num_stages=3、num_math_threads=256、num_sms=132、activation=none。A 为 1024×128；down 的 B/C 列数128，gate-up 为256。此处“gate-up”是测例名称，不代表开启 fused activation。

每CTA线程数384：tx∈[0,127] 为 TMA producer，tx∈[128,255] 为 math组0，tx∈[256,383] 为 math组1。两个 math组的输出写入分别为：

| action / operation | 访存 | 缓冲区及存储 | 范围与归属 |
|---|---|---|---|
| 0047 | access:0066 读；access:0067 写 | C_s0 / buffer:0009 → C / buffer:0002 | C 行起点 expr:0287，列起点 expr:0288；形状64×256；region:0135，math组0 |
| 0071 | access:0102 读；access:0103 写 | C_s1 / buffer:0012 → 同一个 C / buffer:0002 | C 行起点 expr:0443，列起点 expr:0444；形状64×256；region:0205，math组1 |

C 是 global、storage:0002；C_s0/C_s1 是两个独立 dynamic_shared 存储（storage:0009 / storage:0012），不是彼此别名。两个 `t_row0` 是独立的 local allocation：buffer:0030/storage:0030 与 buffer:0041/storage:0041；同名不代表同一值或同一存储。

`template.py:255` 在 dense resolve_tile 中写 `t_row0[0] = m_blk[0] * 128`；`:501` 加 `wg * 64`；`:388` 起的 store_tile 写对应64行。数学上两个写范围分别是：

```text
组0：[128*m0, 128*m0+64)
组1：[128*m1+64, 128*m1+128)
```

它们对任意整数 m0、m1 都不相交。证明只需起点模128分别为0和64，不需要把两个线程组的私有标量视作同值，也不需要假设两个串行循环迭代对齐。down 的列方向64×256 tile超出实际128列，已有边界裁剪不影响行方向的保守不相交证明；本子项不改访存裁剪语义。

## 2. 同步与循环关系

两例共有8个逻辑tile、132个CTA，`w` 每组循环extent=1，活动守卫为 `pid < 8`。每个math组在各自的K循环后 `tl.wait_wgmma(0)`，再释放对应empty barrier、执行warpgroup fence并进入epilogue。实际保存的控制：

- 组0：control:0032 / region:0118 为 wait_wgmma(0)；control:0036、0038 为 `tvm_storage_sync('shared', 8, 128)`，夹有 `fence_proxy_async`。
- 组1：control:0056 / region:0188 为 wait_wgmma(0)；control:0060、0062 为 `tvm_storage_sync('shared', 9, 128)`，夹有 `fence_proxy_async`。

barrier 8和9各服务128个线程，不能被误当成两个math组之间的共同顺序。两个C写之间没有需要补出的先后关系：它们应由真实地址范围证明不相交。跨线程组分支继续不能用普通 if/else 互斥删去冲突。

## 3. 为什么当前查询拒绝

对两例读取既有图，`project_dependencies` 均只报告：

```text
VNEXT_ACCESS_ORDER_UNRESOLVED
hazards = ((buffer:0002, action:0047, action:0071),)
```

AccessRelationIndex.compare(access:0067, access:0103) 返回 `unknown / unaligned_or_unknown_coordinates`。两个phase的actor分别为 `source.thread_partition.control:0014.true` 和 `.false`；两个方向的 semantic_region_precedes 均为False。project_dependencies拒绝凭词法顺序跨actor排WAW是正确的。

根因位于现有 `SourceAccessProofs._reaching_store` 对守卫的过强身份要求（`dependency_proofs.py:184`）：它要求store的 `(control_id, expression_id, arm)` 集合是load的集合子集。中间IR将同一个 `pid < 8` 拆成多个独立If，因而值相同、有效条件相同却有不同control/expression ID。

| 私有标量链 | store所在守卫 | load所在守卫 | 其他前置条件 |
|---|---|---|---|
| access:0040 / region:0091 → access:0058 / region:0124 | control:0022, expr:0173, true | control:0025, expr:0194, true | 同一local元素；唯一写；store先于load；loop上下文相同；无别名；effects_described=True |
| access:0076 / region:0161 → access:0094 / region:0194 | control:0046, expr:0325, true | control:0049, expr:0346, true | 同上，各自位于另一个math组 |

四个守卫都是同一个 `axis:0000` 的 `pid < int32(8)`；绑定axis身份已在表达式source.details中保存。外层thread分支在每条store/load链内完全一致。当前唯一不通过的候选条件是上述branch tuple子集。

现有整数余数查询已经可以对两个store RHS `expr:0177` / `expr:0329` 返回 `(modulus=128, residue=0)`。它在load处由于reaching-store失败降为 `(1,0)`，继而无法推出右侧加64后的分离范围。无需新建余数算法或解释整个scheduler。

## 4. 最小系统修复接口与边界（待审）

在现有 SourceAccessProofs 中增加内部“load守卫保证store守卫”的证明查询，替换候选store处的原始tuple子集判断。该查询仅用于**同一私有标量实例的reaching-store资格**，不改变跨线程组互斥、跨actor排序或通用控制依赖。

建议内部接口：`_guard_coverage(store_region, load_region) -> tuple[evidence_id, ...] | None`。`None` 表示不能证明；空元组可表示全部由原有相同control/arm身份直接覆盖。新匹配结果必须返回涉及的store/load control、predicate、定义及axis/输入身份事实，随reaching-store/余数证明传入最终AccessRelation.evidence_ids，避免只有“已证明”布尔值而丢失来源。允许最小调整内部 `_reaching_store` 返回值来携带此证据，不扩张公开schema。

守卫覆盖算法：store的每一个支配分支条件，都必须在load的分支条件中找到同一控制身份与分支臂，或找到**相同分支臂、可证明不可变且结构等价的类型化谓词**。load可以多有条件。新等价仅比较条件值，不合并两个实际控制出现位置。

首版类型化谓词等价限定：

1. 按literal的实际类型/值/dtype、opcode/dtype及有序operand递归比较；不做代数重写、不交换操作数、不做区间蕴含或SMT。
2. 变量使用已绑定axis事实身份或中央显式输入身份，不能按显示名、source_path、stable_id、IR对象或wrapper身份判断等价。直接支持block/thread坐标及不可变标量输入；新等价规则不把时间循环变量当作公共恒量。
3. 可以追溯VariableDefinitionFact，但首版只接收 call-free、无load、无未知值、叶子都在上述域内的有限标量整数/bool原生表达式；采用显式原生运算白名单。即使call标记exact且只有PURE_VALUE_EFFECTS，也不进入新结构等价证明。重复名称或重绑定不能替代定义链证明；保留循环依赖检测与有界遍历。
4. 新匹配明确拒绝BufferLoad、依赖可变内存的值、未知call、向量/浮点谓词及无法证明不变性的表达式；本例只需要 `lt(bound block axis, int32 literal)`。现有相同control身份的结构路径仍按原规则处理。
5. guard的true/false极性必须一致；不能仅因两个条件表达式相同就覆盖相反分支。

**保留全部其他reaching-store前置条件**：local且local_allocation、唯一storage identity且无别名、read/write种类、固定相同标量元素、无额外predicate、唯一访问归属、store词法先于load、相同loop上下文、所有其他writer要么在候选前要么在load后、已描述所有内存写效果。不得删除这些检查，也不得把该查询推广成共享内存跨actor的支配证明。

预期链路：guard coverage通过 → 原reaching-store成立 → 既有_residue分别得到0/64 mod128 → 既有modular_disjoint返回 integer_residue_rectangles → dependency_projector跳过真实不相交的C写对。没有新增WAW边、没有删除需要保留的实际依赖、没有barrier推断或device信息补丁。

## 5. 正反例与验收gate

定向正例：

- 最小两个独立 `if pid < 8`，前者写private local scalar `m*128`、后者读后写global半tile；另一math组加64，确认真实access pair为disjoint并携带双方guard/定义证据。
- 两个内容等价但独立的predicate表达式；纯Bind传播；load多一个更内层条件；原相同control身份路径继续通过。
- 任意m0/m1及未对齐循环次数不应要求同一个row base；mod128证明保持保守的unaligned-iterations范围。

定向反例（不得以“不抛异常”作为通过）：

- store `pid < 8`、load `pid < 9`；相反分支臂；不同bound axis或不同外部参数但显示名相同；必须仍无法证明该guard coverage。
- 两处条件显示相同但来源为BufferLoad，或其间重绑定到不同值；unknown/effectful call、浮点/向量条件，均不进入新等价规则。
- 条件相同但store在load之后、不同loop上下文、有插入writer/atomic/未知写效果、有storage别名、非local或非local_allocation、不同元素/非固定下标、访问归属不唯一；原拒绝必须保留。
- 两组global写行偏移从64改为32、两边均为0、或tile高度超过64；不能得到本例余数不相交证明。thread分支相反本身不能解除global/shared冲突。
- 用相同guard但具有真实shared内存交互的两个actor验证不会新生词法边或误判普通分支互斥。
- 修改/删除guard、定义或axis事实后，旧证明不得继续复用；对序列化往返后的同一bundle重新查询应得到相同关系与可追溯证据。

验证顺序：

1. 设计独立通过后再实施内部proof与定向测试；运行既有 `test_source_dependency_closure.py`、access relations、语义依赖与相关纯度检查，保留已有private/alias/unknown-effect反例。
2. 先对本记录冻结的两份bundle重新计算AccessRelation和project_dependencies，无需重新编译；目标hazard消失必须有disjoint证明，且其他依赖集合逐字段对照，不能笼统只报complete。
3. 从原始测例参数重新capture+build_source_dag，对两例确认source/IR身份不变、操作/访问/工作量不变、两条C写归属不变，assessment不再因该hazard为partial。后续阶段的新阻断单列；不承诺两例native一定完整。
4. GEMM/GQA/GELU/Sum四代表沿用R1已经通过的固定输入、配置及新版manifest身份。结构、工作量、依赖、驻留、Timing与latency精确回归；若出现必要数值变化先解释，不更新期望掩盖。
5. 独立CODE REVIEW核对证明条件、证据引用、反例与实际两例结果。仅当本小组完成才进入下一组；MLA的WAW/零距离环、FP8的其他buffer hazard继续分开调查。

若实现证明必须依赖更强的任意条件蕴含、mutable state执行、跨迭代支配、device同步或通用访问版本新合同，应停止本子项实施并补充设计，不沿本方案扩大支持。
