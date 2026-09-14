# 剩余依赖顺序闭合设计草案

状态：**独立设计审阅 DESIGN PASS；实现及 101 最终 C 合同 30/30 通过，真实依赖已闭合；BMM 完整延迟仍受独立异步投影缺口阻断**。审阅见 `source-dependency-closure-review-20260914-cn.md`。工作分支 `fix/source-shuffle-dependencies-20260914`，数学修复基线 `474b45b`。本方案处理两个 C 组输入的源依赖证明；shuffle 调用扩展独立设计，不借本方案改变调用效果分类。

最终重放中，TopK 为 complete；BMM DAG 为 complete（79 phases / 63 dependencies / 8 carries / 5 pipeline buffers），但完整 profile 为 `projection_unsupported`、`latency=null`，原因包含 `async_projection_pending` 与 `nonuniform_cta_pipeline_branch:control:0002`。这是依赖闭合后暴露的异步周期投影边界，本轮仅记录，不 hotfix，也不声称四个输入均取得完整延迟。独立代码审阅通过；公共四示例最终回归逐字段不变，详细证据见[实施摘要](../validation/source-dependency-closure-implementation-20260914-cn.md)。

只使用源 TIR、词法定义、访问与控制事实。禁止按 kernel 名称豁免、直接移除 unresolved 检查、按打印顺序强加跨 actor 边，或调用数值 Work resolver 给可变地址编造共同值。

## 1. 冻结证据及问题拆分

输入 `0da827b99fd6fcc9`（BMM FP8）与 `161b04a0e2630a1c`（TopK）的源树、失败 profile 和 `incomplete-facts-audit.jsonl` 位于仓库外 `tilesight-scan-101-20260911/incomplete-diagnosis`。冻结数据保留不变。

| 输入 | 冻结 unresolved hazard | 缺口 |
| --- | --- | --- |
| BMM FP8 | 64条 | local 地址内 load 的执行归属、local 私有实例分支互斥、1对 global 输出矩形不相交证明 |
| TopK | 4条 | local 私有实例上的两臂互斥 |

TopK 的四对为：`my_scores` 上 action 0004/0005、0007/0011、0009/0011，`my_biased` 上 0010/0012。它们来自 `expert_idx < 8` 的两臂；前者包含赋值或 `val = my_scores[j]`，后者写负无穷。条件随 lane 改变，当前 `regions_mutually_exclusive` 因检测到 thread 变量而拒绝；但 `local` 的每线程存储实例不同，不能把不同线程的两个实例当作同一地址冲突。

BMM 的63条 local hazard 分布为 `bs` 18、`ms` 15、`ns_` 12、`swz_m` 9、`swz_n` 9。源代码在 `tx<128`、`128<=tx<256`、`256<=tx<384` 三个分区分别更新这些线程私有坐标。这里还存在独立归属缺口：TMA/copy 的 region 最小坐标读取 `bs[0]`、`ms[0]`、`ns_[0]`，但 builtin tileop 的主访问列表只列 src/dst region。`_region_access` 创建了这些地址 load；`AccessUseIndex` 未从主访问的 index roots 找回执行 owner，`_actions` 因而把它们输出为无来源 region 的独立 action。

冻结 action 0079..0090 共12个额外地址读，对应 bs 五个、ms 四个、ns_ 三个；其与三个分区写入配对产生36条未定关系，剩余27条是 local 分区互斥。该拆分来自源代码和冻结 hazard 交叉核对，实施前只需重建这两个源 bundle 验证逐 action/access/region 对应，不需全仓扫描。

最后1条是全局 `c` 上 action 0032/0048。两个 consumer 可以并行，不能把这两个 global 写当成整 CTA 互斥，也不能按两个 `w` 的相同名字假设它们同步。源地址分别为 `(bs, ms, ns_)` 与 `(bs, ms+64, ns_)`，矩形均为 `(1,64,256)`；每个有效 `ms` 写入都是 `128 * swz_m`。因此行坐标模128的覆盖分别为 `[0,64)`、`[64,128)`，任意两个 actor/迭代也不会写同一行。这是源整数同余证明，不需要求出 swizzle 的数值。

## 2. 直接地址 load 的唯一执行归属

扩展现有 `AccessUseIndex`，作为提取、action origin、依赖投影、验证及补充访问计数共同消费的索引，不新增按 occurrence 文本猜 owner 的第二套规则。

1. 保留显式 `operation.access_ids` 的直接归属。在这些访问的 `index_root_ids`、非空 `predicate_expr_id` 中查找直接执行的 BufferLoad；必要时沿该 BufferLoad 自己的地址/谓词事实递归，覆盖嵌套间接索引。
2. 普通表达式只沿 `operand_ids` 前进；遇到 `definition_id` 立即停止。`idx = table[i]; copy(A[idx], ...)` 的 `table[i]` 仍由前面的 Bind 执行，不能在 copy 再记一次。也不追溯 BufferLoad 值的 reaching writer 来发现“额外执行访问”。
3. 新 load 使用实际 operation 的 ID、region、地址或谓词角色，并记录主 access、表达式路径等 evidence。已有直接 owner 不被后来引用覆盖；多个无法统一的 owner 保持多义，不能选首个。
4. 控制与 loop header 沿同一直接-load walker 处理嵌套地址，但保留其 header owner 和 `loop_bound_axis_ids` 语义。最小值/extent 的 load 仍在 For header 执行，不能迁入 loop body 后乘上该 loop extent。

在 `extract.py::_actions` 中，operation action 的 access IDs 取“主 operation.access_ids + 索引证明由该 operation 唯一执行的地址/谓词 load”的稳定去重并集；随即加入 assigned 集合。这些 load 不再进入末尾的孤儿 action 分支。control action 同理保留直接控制归属。确实没有 owner 的访问继续保持明确未解析，禁止赋一个根 region 蒙混。

**执行归属不等于 tile operand 归属。** 本轮不把附属地址 load 塞入 `SemanticOperationFact.access_ids` 的 src/dst 列表。否则 copy conversion 等解释器会把 local 索引读错当第三个数据 operand，改变既有 workload 合同。实际 phase 通过 candidate action 的直接 access origin 拥有附属 load；主 operation 仍只解释原 tile/scalar 数据 operands。

## 3. Work 和访存计数守恒

ownership 查询不新增 access fact、compute operation 或执行次数。原纯操作的表达式直方图及主数据访问计数预期不变；地址求值内部的整数算术仍遵循既有地址成本边界，不能因归属修复自动变成新的逐元素 CUDA FLOPs。

现有 `memory_costs._standalone_access_projections` 以“不在 semantic operation.access_ids 中”的访问作为补充访问，并通过 `PhaseFactIndex` 找唯一 phase。这个计数划分仍可保留：归属修复把附属 load 的 phase 改为真实父操作 phase，不把它同时算进主 operation footprint。接口说明宜明确该路径也包含附属地址访问，不再暗示它必须独占 action。

对 global/shared 附属 load，还必须通过同一个 `AccessUseIndex` 取实际 owner 的 Work accounting disposition。`predicate_disabled` 若由外层 region/零 trip 证明整操作不执行，可以继承；控制/header load 保留独立执行归属，不能因此被抹去。`unused_local_work` 必须由包含附属读取的整操作纯性/可消除性证明支持，不能删除有副作用的访问。`structural_zero` 当前只说明主 compute/access 投影为零，**不能单独证明附属地址 load 不执行**：仍应投影附属访问，若非零，在其 disposition 中明确保留 work。只有独立证明完整执行域为空时才可以清零。`_access_dispositions` 与实际 service 使用同一判断。对多个不兼容 owner 不合并计数，保持明确失败。

BMM 的12项均为 local，沿用 `local_no_service`；不因此增加 DDR/shared 字节。正常执行的非本地间接地址 load 必须仍逐 access ID 计一次，其总 service 只可能因恢复真实 region/multiplicity 而产生可解释变化。验收比较每 access 的处置、字节与次数，不要求错误的孤儿 phase 数保持不变。

## 4. local 私有实例上的两臂排除

新增带访问上下文的排除证明，供同一个 access-relation 查询消费。不要仅在最终 diagnostic 输出处过滤。首次范围限规范化 `scope == local` 且来源证明为线程私有分配的访问；不自动覆盖 `fragment`、`scalar_state`、global/shared/tensor memory。`local.fragment` 在提取后是逻辑 fragment，不能仅凭字符串将其视作某个 lane 的独占元素。

可证明的第一轮规则：两个访问位于同一 conditional control 的相反分支，访问同一 local 分配，且条件对每个线程在相关存储生命周期/未对齐循环中不改变。线程身份由 axis ID 及词法 definition 解析，不按 tx/lane_id 的名字推断。

本轮条件不变证明可保守限制为：只依赖同一 CTA/thread 的绑定坐标、常量、稳定输入或已证明 extent=1 且 minimum 不变的坐标；单位 extent 本身不够，`axis_min` / `axis_min_expr_id` 也必须对未对齐外层迭代不变（例如 `for k: for j in serial(k,k+1)` 的 j 仍变化）。不含可变 BufferLoad、不明 effect、未解析表达式或未对齐的可变循环坐标。TopK 的单位 j 域与固定 lane、BMM 外层 thread 分区满足此边界。若以后需要支持真正随迭代变化的条件，必须另有同迭代对齐或 carry 证明，不能在这轮默许。

证明结果带 control/branch/access/buffer/axis IDs，以及明确的私有实例与迭代作用域。它可使该对 access 返回 disjoint，并统一影响 hazard 检查、RAW/WAR/WAW frontier 和 relation 验证。不能把“不同 actor 名字”直接当作私有实例证明；两个有重叠线程域的 sibling guard 仍可能访问同一线程实例。

typed explicit/derived dependency 与 loop carry 仍独立保留。反例 `for i: if i == 0: local[0]=... else: use(local[0])` 的条件随迭代变化，不能套用该排除规则；不得以 local 分支互斥为由删除它的跨迭代依赖。已有 unrelated uniform-branch 逻辑不在此轮全面重写。

## 5. global 矩形的源整数同余证明

保持现有 `AccessRelationIndex` 的默认 `same_cta_unaligned_iterations` 合同，不将 thread/serial 坐标按相同 fact ID 对齐。保持 `test_region_query_does_not_execute_mutable_state_solver`：关系查询不得调用 `WorkloadValueResolver.evaluate`，也不求值任何输入张量。

增加一个保守的整数同余辅助查询，用源表达式证明“任意可能值的余数约束”，而非构造具体可变状态值：

1. 首轮处理整数常量、词法定义引用、加减和常量乘法；表达式的未知项可保持未知。例如 `unknown_integer * 128` 仍证明可被128整除，无需读取 unknown_integer 对应 buffer 的数值。未证明的 cast、非线性操作、类型范围保持 unknown。
2. 若地址根包含 local 标量 BufferLoad，仅允许读取其证明完整的 reaching store 的**表达式结构**。首轮可限制为同一私有实例、相同精确元素、有控制支配关系的唯一有效先行 store，且无可能介入写入、未知别名/effect；沿定义/地址树记录证据，循环或歧义返回 unknown。不使用全局“最后文本 store”，不把另一个 actor 的 store 当成自身初始化。
3. BMM 两个输出点各有同 actor/同 w 内先行的 `ms = swz_m * 128`，不需要继续解释 swz_m 的分支或值。由该结构得到两侧独立的 `(modulus=128,residue=0/64)`，不声称两侧 ms 相等。
4. 模数来自表达式常量和两个对齐约束的共同约数，不写死128。首次可限能证明保持的二次幂整数模数，明确处理整数位宽；不能用无界 Python 整数证明替代未证明的源溢出/截断语义。
5. 每个矩形维度的 extent 必须是已知非负整数。对公共模数 M，若各自余数区间均不绕回且完全不交，即可证明整个矩形 disjoint；区间覆盖边界不明或绕回可先返回 unknown。例子中 M=128、长度64、余数0/64；不同 w 和不同 actor 的商可以任意，不影响结论。

关系 reason/evidence 应包含同余、source store 与 load、表达式、dimension/extent 来源。`left_covers_right` 仍为 false；同余 disjoint 证明不提供完整 overwrite 证明，不能借此削减仍可能有效的 frontier writer。

反例包括：第二块偏移改32、第一块长度改65、基址倍数从128改64、支配写入缺失、途中写入未知值、通过非保真 cast 改变余数。这些必须回到 may_overlap/unknown，保留依赖或 unresolved。shared/global 的相反 thread 分支写同一实际位置也必须继续冲突。

## 6. 验收与交付

先重建两个冻结 builder，核对原 config/TIR SHA，导出完整 semantic/action/access-use 映射。逐条给出原64+4条 hazard 的处置：恢复真实顺序、私有实例排除或全局同余不相交；每项附相关 fact IDs。不得只检查 diagnostic 数量归零。

最小定向合同：

- 间接 index/predicate 与嵌套地址 load 具有唯一真实 owner；Bind 引用不迁移先前 load；已有直接 owner 不被覆盖；For header 不乘内层 extent。
- 附属 global/shared 地址 load 与主数据访问不重复计数，父操作禁用时不留孤立 service；local 地址读仍有事实/依赖与 local_no_service 处置。
- local 两臂、线程变量改名与单位 loop 正例；shared/global、fragment、重叠 sibling guard、迭代变化条件反例；已有 carry 不消失。
- 通用矩形同余正反例，继续通过既有 thread/serial 动态实例不对齐、部分覆盖不能杀死前写入、禁止 Work resolver 求值的测试。
- 两个真实输入进入正式模型；分别记录语义完成、官方成本绑定和完整时间状态。若闭合依赖后暴露独立成本缺口，单列处理，不能称本方案已完成全链路。

图结构变化以原始 access/operation 身份守恒和证据为准：合并12个地址孤儿 action 可能改变 phase 数与 ID，这是归属修复的预期结果，不能用旧错误 phase 数作硬断言。复用最近的数学/collective/有效访存/observable Work 回归；只有新差异需要扩大检查，不做全仓 CUPTI。

完成后独立代码审阅；原诊断和新结果分目录保存，功能提交与 shuffle 分开。主会话与独立审阅者已通过设计，实施边界包括：单位 loop 必须同时具有不变 minimum；主 structural_zero 不自动消除附属地址读取。实施摘要见 `../validation/source-dependency-closure-implementation-20260914-cn.md`。
