# S2 访问集合方案：独立设计审阅

日期：2026-09-22。审阅者：独立 session `/root/identity_test_fixture`。
审阅基线：`e4f60976be09d8d7bc50c31002b8f8c889af6fa8`，加已审阅、未提交的 generic 前置修复。
最新结论：**S2a 限定 DESIGN PASS，可以实施。**批准范围为方案新增 §9.3/§10 的完整矩形 div/mod 联合证明；不批准把本结论扩展为全部 S2 或 54 项完成。原整批格式/跨 view 意见及本次复审说明见下文。

本次只读产品和保存的取证文档，未执行产品测试、lowering、GPU、NCU 或 CUPTI，未修改产品。
本文件是独立审阅记录，不替代实现方案。实现负责人暂因 session thread limit 无法恢复，先由主 session 协调修改方案。

## 1. 已核对的材料与已认可边界

已完整阅读：

- [54 项总方案](middle-ir-semantic-pipeline-remediation-20260922-cn.md)。
- [generic 前置实现验证](../validation/middle-ir-generic-prelude-validation-20260922-cn.md)。
- [S2 访问集合方案](middle-ir-access-sets-design-20260922-cn.md)。
- [S2 真实取证](../validation/middle-ir-access-sets-investigation-20260922-cn.md)。

核对了 `contracts/source/access.py`、`pipeline_data.py`、`access_frontier.py`、
`ordered_async.py`、`copy_groups.py`、`cta_memory_independence.py`、`access_relations.py`、
`dependency_proofs.py`、`transfer_requests.py`、buffer 提取及最终 finite Tensor order 消费。

以下设计是正确且必要的，不要求重新讨论：

1. 访问集用于几何/版本证明，重复请求量仍由 Work 计数，不由集合去重反推。
2. 精确集合不能被 min/max 包围盒替代；`//128` 和 `%128` 必须联合保留同一变量关联。
3. 部分写只覆盖对应部分；多个有序写可联合覆盖，read_write 不用自身写证明自己的读。
4. 原端点 happens-before 和已证明的访问级 WGMMA 顺序继续生效，几何不创造完成边。
5. 不提高笛卡尔枚举上限，不实现任意多面体，不改成本/Work/参与数/周期分组。
6. attention bwd 的三对无序 frontier 不属于已证明的几何错误；S2 必须保留它们的拒绝。

前置 11 项仍全部 unsupported，这不是新的 latency 覆盖。本批与最终 54 项完成状态继续分别记录。

## 2. 必须补齐 R1：冻结记录与旧版本解码的实际落点

当前方案已给出 `AccessImage` 的概念字段，但 `OrderedAsyncAccessRelation` 写的是“摘要/具体集合”，
proof 的“显式版本”没有指定承载位置。现有 `SourcePipelineDataProof`、access instance 和 relation
都是 dataclass，没有方案中假定的独立版本字段。这个选择不能留给每个消费者自行决定。

最小补充要求：

- 给出三类记录的最终字段签名及版本所在的中央 owner：`AccessImage`、
  `PipelineAccessInstance`、`OrderedAsyncAccessRelation`，以及实际保存/回读这些记录的入口。
  relation 选择携带 typed image 或受校验的 image identity 其中一种，不同时保留未定义的两种路线。
- 明确 `exact`、`bounds_only`、精确空集的表示。建议 bounds_only 不携带假装完整的 pieces；
  多片段或空集合不能因丢 image 而退化为旧 `intervals=()` 的“合法矩形”。
- 明确旧记录无 image 时只能走旧版本单矩形解释；新版本缺 image 报错。
  若 proof 从未支持独立离线重建，应如实规定新保存格式，不宣称已有解码接口。
- 查询返回合同写清楚：exact 的 `subtract/covered_by_union` 返回精确余集/判定；未知几何返回 unknown。
  bounds_only 可证明包围范围不相交，但不能给初始化覆盖的正面证明。
- storage view 的 stride、elem_offset 是**元素单位**，跨 view 公式为
  `byte_offset = (elem_offset + sum(index_i * stride_i)) * element_bytes`，单元素占半开字节区间。
  明确动态 shape 的既有表达式引用来源；未知宽度/布局不猜测。不要复制第二套 shape/dtype 值。

必要验证限于：旧单矩形回读、新单/多片段/空集回读、单位错误、删 image、relation image 不匹配。
无需为此新增通用 provenance 或第二套解释器。

## 3. 必须补齐 R2：统一比较身份和消费者的提前过滤

只把 `overlap` 换成集合函数不足以接通当前代码，因为有些访问在调用几何前就已被过滤。

| 真实代码位置 | 当前行为 | 方案需明确的最小变更 |
| --- | --- | --- |
| `AccessRelationIndex._compare` | 不同 buffer_id 立即返回 `distinct_storage_identity` | 先区分已知不同 storage、同 storage 的不同 view、缺 storage 证据；只有第一种可直接不相交。 |
| `prove_cta_memory_independence` 的 `written` 集及访问循环 | 只访问名字出现在 written buffer_id 集中的访问；同 storage 的只读 alias 在比较前被跳过 | written/候选访问按 storage 归组；只读 alias 也进入跨 CTA 写读比较。未知 view 不给独立性证明。 |
| `pipeline_data` / dense fallback / `access_frontier` | 都按 buffer_id 分组，private 再按 actor 分组 | 明确统一 state-space key 与何时转换到共同字节域，不能有一层仍按旧 buffer_id 隔离版本。 |
| `CopyGroups` | tuple 为 `(buffer_id, intervals)`，不同 ID 直接不重叠 | 选择明确的新 destination 类型/适配函数；unknown overlap 仍阻止提前访问，wait/publish 不变。 |
| `OrderedAsyncAccessIndex` | 建链及 `precedes` 都用 actor/buffer/intervals 校验 | 新字段进入链身份和两端精确相等检查，保留单 operation、同 access、单 warpgroup 等协议前提。 |

统一 key 至少要区分：同一 view 的坐标空间、已证明共同 backing storage 的字节空间、private 实例域。
不要求本批新做逐线程私有版本分析：对现在无法表示的 per-thread address versions，继续明确拒绝即可。
现有 generic/concrete private 域不兼容检查也不能因转字节而消失。

补上一个漏列的最终消费者：
`model/backends/tilesight/source_pipeline.py::validate_ordered_async_resource_orders`
会再次构建 `OrderedAsyncAccessIndex` 并检查官方 Tensor 资源顺序。接线必须保留此最终检查和 relation digest；
不是只在数据证明层接受新 image 就结束。

静态 `dependency_proofs`/transfer selection 仍不能消费某个具体迭代的结果冒充静态证明。
方案可明确首版仅放开静态可证明的布局关系；其它情况保留原拒绝，不需要扩大到新的同步协议。

必要反例：同 storage 不同 buffer_id 的跨 CTA 写读；同偏移不同 dtype；不同 private 域；
未知 view 的 CopyGroups 访问；新 image 下反转最终 Tensor order 仍拒绝。

## 4. 必须补齐 R3：首批解析规则的适用域与真实输入对照

取证已证明当前错误发生在同一 fused 轴的 `//128`、`%128`；但记录明确说实际 extent/start 仍待核对。
方案的“大域优先识别有证明的连续仿射/整除余数关系”尚不足以决定首版具体支持哪些式子。

最小补充即可：

- 固定首版匹配的表达式结构、除数条件、真实轴范围/步长、参与域、每维访问宽度及其它维是否已绑定。
  例如先只支持完整连续整数区间 `[L,U)` 上的 `(x//N,x%N)`，`N>0`，
  其余维固定或已证明独立，访问宽度为 1；允许解析成首段/整行/尾段至多三片。
  是否接受负数、非单位步长、额外仿射缩放由现有 opcode 语义决定；未覆盖就 unknown，不能端点采样。
- 加两条独立手算例：`[0,2048), N=128` 得 `16×128`；非对齐起止保留首尾空洞。
  真正对角/稀疏集合不得合并成矩形。小域穷举是对照，不是大域算法。
- 把 DeltaNet/GatedDeltaNet/GLA 的实际 start、extent、参与集合与命中规则填进取证表。
  原 B1/B2/B3 五项仍缺对应表达式/布局表时，明确哪些先实施、哪些仅待取证；
  不因为第一条 fused 规则通过就授权猜测其它 sparse/storage-view 写法。

GLA 的非同形部分覆盖采用设计中已有集合差/多版本方案即可，不要求新增分析体系。
attention bwd 仍作为“几何成功也不能自动放行顺序”的负回归，当前三对具体 witness 保留。

## 5. 通过条件与下一步

把 R1–R3 的接口选择和真实适用域补回主设计后，进行一次限定复审即可；不要求新增 GPU 数据、
全 54 项重跑或更多历史架构盘点。之后可按现有三步切分实现并分别记录真实阶段结果。

此次没有发现需要推翻 exact 有界矩形并集、恢复旧高层 fallback 或修改 TileSight 的理由。
本次暂不通过是为了避免消费者继续以不同口径解释同一访问，不是要求无限加固。

## 6. 第二轮复审：S2a 限定通过

主 session 接手实施后，方案补充了 §9/§10。本次完整读取新增内容，并对照前次已核代码。
本次没有重新运行保存件探针；真实轴范围依据主 session 在 §9.3 记录的复查结果。

**S2a DESIGN PASS。**最小改动可按以下已确定边界立即实施：

- 只证明非负、步长 1 的完整连续空间域，配对操作为同一 axis fact 的 floordiv/floormod，
  同一正整数除数；两个表达式可以有不同 ID，不能按显示变量名配对。
- 起止均按除数对齐，两个 index width 都为 1；允许各维加已绑定整数 offset。
  商/余数之外的维度必须固定或由既有规则证明与该轴独立，不能漏掉其它相关维度。
- 示例 `[0,2048), N=128` 的 image 是精确 `16×128`，仍输出原 intervals，
  不新增 schema、AccessImage 或任何 bounds-only 记录。
- 复用既有表达式定义/引用和 resolver；不能用首尾采样或“表达式看起来相似”证明。
  额外缩放、截断/非保持值的 cast、不明确整数语义、未知谓词或无法证明的参与子集均不进入快路径。
- 已绑定 CTA/时间轴不重复展开；空间 x 不因 128 个参与线程而乘或除 128。
  私有存储和线程域原拒绝条件保持，不能在新增提前返回位置绕过它们。
- 未命中返回 None，继续原精确路径或原错误；不提高旧枚举预算。
  多片段、不对齐边界、部分覆盖、跨 view、WGMMA/TMA 顺序一律不在 S2a 中放宽。

§9.3 已补四个实际测例的 parallel 轴 start=0、extent=2048、时间轴 kt 已绑定，
shared/global 对应固定维和 offset + `x//128,x%128`。这足以制定当前一条精确规则，
无需等待原五项的其它几何/布局取证后才实施它。

实施验证采用 §10 清单：小域穷举对照、对齐大轴不枚举、非零对齐起点、offset、
改名与不同轴同名；不对齐/稀疏/未知或部分线程子集拒绝；原初始化及无序冲突检查不退化。
四个真实例应分别记录新数据证明和下一阻断；仅消除 correlated image 错误不等于 native complete。
四 examples 回归使用原参数，必要变化独立解释。实施后仍需代码审阅。

### S2b 后续，不阻塞 S2a

§9.1 已选择 typed relation image、v1/v2 和新增实际 decoder，明确空集/精度/单位，回应 R1；
§9.2 已纳入 CTA written 提前过滤和最终 Tensor order 消费，回应 R2。
在开始新格式/多 view 阶段前，仍需核其实际编码入口、private/state-space key 与各消费者接线；
若分阶段实施，须防新 multi-piece record 流入未迁移的 legacy consumer。
这些属于 S2b 的代码/接线审阅范围，不要求 S2a 提前改 schema 或 storage。

原 B1/B2/B3 未取证项、GLA 部分覆盖及 attention bwd 无序 frontier 继续保留在总台账。
本次不是新 latency 结果，也不改变 54 项分母。
