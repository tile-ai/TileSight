# S2：共享访问集合与读写版本的最小合同

日期：2026-09-22。状态：主会话接管；S2a 和 S2b-1 已设计/代码审阅通过，其他子集待实施。
接续已审前置区域批次；总范围、输入与基线见 `middle-ir-semantic-pipeline-remediation-20260922-cn.md`
及 `middle-ir-remediation-scope-20260922.json`，仍为 54 项，不另建测试输入表。

## 1. 当前问题与边界

第一批 11 项均已越过缺前置操作的同步问题，但仍有 6 项访问证明、5 项重复轴/barrier
对齐问题。本批只处理访问集合及读写版本；不修改 `periodic_projector.py`、角色联合分组、
成本模型或 kernel，不新增 NCU/CUPTI、CUDA 编译，不自行 commit/push。

现有代码已核对：

| 所有者 | 当前合同与缺口 |
|---|---|
| `pipeline_data._rectangular_intervals` | 每维分别枚举相关空间轴，最多 4096 个组合；要求每维稠密且影响各维的因素互不相交。因此 `x//N,x%N` 即使联合为完整 tile，也因共用 x 被拒绝。 |
| `PipelineAccessInstance` | `intervals` 表示一个精确笛卡尔矩形，不能拿稀疏集合的包围盒替代。 |
| `access_frontier` | 相同或互不重叠矩形可高效处理；部分覆盖退到小规模成对证明。 |
| `_prove_dense_access_pairs` | 非 entry read 要求至少一个写完整覆盖；多个有序写的并集覆盖尚不能证明。 |
| `CopyGroups`、CTA memory independence | 直接消费矩形，必须与数据版本使用同一访问解释，不能单独放宽。 |
| `extract._add_buffer` | 已用真实 buffer.data 识别 storage；shape/stride/elem_offset 参与区分 view，但 stride/offset 没有作为可求值布局完整传出。 |
| `access_relations`/`dependency_proofs`/`transfer_requests` | 仍有按 buffer_id 判不同存储及对同 storage 多 view 直接拒绝的边界，须与新共享查询对齐。 |

所有访问几何证明均在中间 IR 的逻辑存储空间内，不声称恢复 shared 的物理 swizzle、
bank 或运行时不同参数实际是否别名。保持已有外部参数身份假设并明确报告。

## 2. 两个概念必须分开

**访问集**是所有实际触及位置的并集；**访问量**是执行操作累计处理多少字节。
同一位置重复读 10 次，访问集可只有一段，但 Work 必须保留 10 次。本批不从去重集合
反算 Work，也不改已有线程参与数口径；前置批次发现的分支 Work 乘数另行处理。

精确访问集可用于覆盖/初始化证明；保守包围范围只能用于“可能相交”或证明不相交。
不能把两维分别的 min/max 拼成精确集合，不能用包围范围证明读已有写来源。

## 3. 中央数据合同

在既有 `contracts/source/access.py` 定义小型不可变访问集记录，和原 access instance
一起序列化/摘要化，不另建万能 IR 或第二套求值器。

```text
AccessImage
  space_id          # 一个逻辑 buffer 坐标域，或已证明的 backing storage 字节域
  unit              # element_coordinates / bytes，禁止隐式混比
  precision         # exact / bounds_only
  pieces            # 有限个精确矩形；字节域是一维半开区间
  bounds            # 包围范围，只作快速排除，不代替 pieces
  evidence_ids      # access/表达式/域/布局事实
```

首轮以有界矩形并集实现，不新增任意 polyhedron/Presburger 求解器。非连续集合保留空洞；
相关多维集合保留矩形片段之间的关联。片段规范化仅合并被证明相邻且并集无空洞的矩形，
不得只因包围盒相接就合并。片段数/比较次数有预算；超限明确 unsupported，不升上限绕过。

原 `intervals` 仍只能表示一个精确矩形。新增 instance/image 字段采用显式版本兼容：旧
记录转换为原 buffer 坐标域的单 exact 矩形；新记录不可将 bounds 填入旧 intervals
让旧消费者误以为精确。拟定最小 wire 落点（仍待独立审阅）：

- `PipelineAccessInstance.image: AccessImage | None = None`；保留原字段位置。新投影
  总是填 image；仅单 exact 矩形时也填兼容 intervals，其他情况 intervals 为空。
- `OrderedAsyncAccessRelation` 同样绑定 image 摘要/具体集合，不将多片段压成包围盒。
- 统一 `access_image(record)` 适配旧 typed 记录：image=None 时只能按原 intervals
  的旧 buffer 坐标域解释。新集合所有消费者使用此入口，不再自行读 intervals 猜精度。
- 验证 image/legacy intervals 一致、piece秩/单位/有序范围合法；篡改精度或丢掉多片段
  image 不能解码成合法旧空集合。proof wire 明确版本，历史旧矩形由旧版本规则解码。

存储视图在既有 semantic buffer 所有者处补齐中央定义的布局信息：storage identity、
shape、stride、elem_offset、element bytes 及必要 expression IDs。常量直接保存，符号
通过现有 resolver 在实际使用位置/输入/迭代状态求值，不解析打印字符串。
缺布局的历史记录只能在其原 buffer 坐标域比较，不能据此建立跨 view 等价。
拟在 `SemanticBufferFact` 附加可选 `storage_view`，类型定义与该 semantic buffer
共同维护，包含 storage_id、stride expression IDs（空表示 TIR 默认紧凑布局）、
elem_offset expression ID；shape/dtype不另复制。新旧 storage identity 同时存在时
必须相同。原节点的常量 stride/offset 也通过原 `_expression` 登记为元数据表达式，
不能从 identity_key/打印文本反解数值。codec登记和schema版本随字段变更统一更新。

## 4. 一个共享投影器，不再每维丢失关联

输入：semantic access/operation、已有 query、真实参与线程域、当前时间/CTA坐标、
可用布局；输出 AccessImage 或明确原因。缓存键包含解析位置、绑定值/有限状态、参与域
与布局身份，不能仅以 actor 名称或首个线程值复用结果。

顺序：

1. 复用已有 resolver 求所有动态标量；固定时间轴及 CTA 坐标不再次展开。
2. 对已证明独立、稠密的仿射轴保留解析矩形快路径；用现有表达式树定义/引用关系识别，
   不靠端点采样推断线性。正负步长、非零起点和元素宽度均纳入证明。
3. 对相关因素，在同一组绑定下联合求整个 index tuple。小域保留预算内的联合枚举，
   再精确合并矩形；不能分别求各维集合后做虚构笛卡尔积。
4. 大域优先识别有证明的连续仿射/整除余数分块关系。例如完整范围的
   `(x//N, x%N)` 根据实际除数、起止、整块/尾块产生有限矩形，不枚举所有元素。
   第一轮只实现真实取证命中的规则；其余保留 unsupported，不新建通用符号执行。
5. 谓词和线程成员过滤使用已有 query/domain。不能对未证明的 active subset 使用完整
   CTA 集合作 exact；未知数据地址或未知谓词仍不完整。

只要仍在同一 view，坐标域 exact 集合即可比较。跨 view 比较必须先用完整 stride、
offset 与 dtype 字节宽度映射到共同 storage 字节域。连续尾维解析折叠；有界非连续行
形成区间并集，不枚举行内元素。无法在预算内映射则 unknown，不把不同 buffer_id 视作
不相交，也不直接合并整个同 storage。

## 5. 统一几何查询与版本证明

共用查询：`equal`、`overlap`、`covers`、`subtract`/`covered_by_union`。
返回 proved / disproved / unknown（或同义的显式状态），不把 unknown 转成安全 true。
不同明确 storage 可证明不相交；同 storage 的未知 view 必须保留潜在冲突。
private storage 还须保持已有 actor/线程实例空间，不能因字节偏移相同就跨线程共享版本。

数据版本沿用真实 endpoint happens-before 和已审 OrderedAsyncAccessRelation：

- 按实际 storage/private 实例域比较，重叠写和读写必须已有顺序，几何不制造执行顺序。
- read 可由多个前置写的精确并集覆盖；用有界集合差确定仍未初始化的部分。
- 新部分写只覆盖对应片段，旧整体初始化在其余区域仍是来源；保留多个版本 ID。
- 同一 instance 的 read_write 读取此前版本再写入新版本，不用自己的写证明自己已初始化。
- 未覆盖部分只有合法 global input entry 可以提供；workspace 不默认初始化。
- 如果有无序冲突，仍返回 incomplete；不能通过选择一个拓扑排列创造合法先后。

`access_frontier` 的同形/不相交快路径保留；对新精确片段可先规范分割为有界原子区域
后复用同一 endpoint frontier。超预算回到明确 unsupported，不展开成无限成对查询。
小规模 fallback 同样改用共享集合查询，而不是另写覆盖规则。

## 6. 消费者一次接全

| 消费者 | 接入要求 |
|---|---|
| `pipeline_data` | 生成共享 image，按实际 storage/private 域分组，版本与冲突共用几何。 |
| `access_frontier` | 保留端点顺序算法，接 exact image/有界区域分割；bounds 不证明初始化。 |
| `ordered_async` | buffer/矩形相等条件转为已证明同一具体访问集，原单source WGMMA/线程组等准入不放宽；不是新异步同步规则。 |
| `CopyGroups` / `synchronization` | 目的与访问 footprint 使用同一 image，未知重叠继续拒绝；不改变 wait/发布语义。 |
| `cta_memory_independence` | 按 storage 比较每 CTA 精确 footprint；读写 view 不因ID不同漏检；未知映射不能给 placement 安全证明。 |
| `access_relations` / `dependency_proofs` / `transfer_requests` | 静态上下文可证明的布局/范围复用相同 storage 查询。只解除有证明的 view 拒绝；缺少上下文不引用具体实例结果伪装静态证明。 |
| codec / offline proof | image、布局和单位进入原证明摘要；旧矩形明确解码为旧坐标域，不默许篡改/丢字段。 |

不修改 kernel、成本、Work次数、同步/周期分组，也不将内存集合大小当带宽需求。

## 7. 实施切分与验收

先完成真实失败表达式台账和本方案审阅，再实施：

1. 访问集中央合同/几何查询，联合小域投影及实际大域解析规则；保留旧矩形快路径。
2. 布局提取和 byte-view 投影；实例/静态消费者接同一几何，完成版本集合覆盖。
3. 本组真实回放及原成功非退化；独立代码审阅后再向下一组推进。

必要 CPU 测试：对小域穷举的 exact 集合相等；相关二维与对角/空洞反例；大轴不按元素
枚举；转置、offset、stride、dtype不同、同 storage不同 view、未知布局；多个写并集
覆盖、部分覆盖后旧版本保留、read_write初始值、无序冲突、不同private域；CopyGroups
完成与发布负例；CTA跨view读写冲突；codec roundtrip/篡改；统计预算。

真实目标首选原 B1/B2/B3 五项及第一批六项访问缺口，并复用 S0 的同类失败结果。
每项保存阶段耗时、源/配置摘要、访问/表达式位置、集合表示及下一阻断。
进入新的 barrier/periodic 缺口不算 latency 恢复，不为本批修改角色联合归组。
四 public examples 使用既有各自参数，原结果不变或逐字段解释经审阅的合理变化。

本批不得因访问变化而缩小54项分母。未知layout/过大非连续集合等具体能力缺口可保留，
但保留即代表对应目标尚未完成，不能改名为成功。

## 8. 当前进度

- 已完整读取统一方案/54项scope及前置验证，未改产品。
- 已读共享访问、版本frontier、CopyGroups、CTA独立性及语义buffer提取实现。
- 已完成首轮保存 bundle/profile 只读探针，复用原 value_analysis，不重新lowering。
  DeltaNet/GatedDeltaNet/GLA 确认相关坐标为同一 fused 空间轴的 `//128` 与 `%128`，
  GLA 另有非同形重叠；attention bwd 的无序frontier独立保留，不能假设几何一改就通过。
- 新建及复用独立 reviewer 均遇 agent thread limit，已请主会话协调；未获得审阅前不实施。

## 9. R1–R3 的具体选择（主会话修订，待复审）

### 9.1 记录、版本和单位

中央 owner 仍为 contracts/source/access.py。不是所有现存内部proof都有离线decoder，
不得声称已有；集合记录阶段新增严格的 encode/decode_source_pipeline_data_proof，
只接受数据，不导入编译器。最终签名固定如下（在原字段后追加默认字段，不移动旧位置）：

```python
AccessImage(space_id, unit, precision, pieces, bounds, evidence_ids=(), schema_version=1)
PipelineAccessInstance(...原字段..., image=None, schema_version=1)
OrderedAsyncAccessRelation(...原字段..., protocol=原默认, image=None, schema_version=1)
SourcePipelineDataProof(...原字段..., schema_version=1)
```

新集合生产端统一发instance/relation/proof v2；v2缺image拒绝。AccessImage自己的格式
为v1。旧无version wire仅在明确legacy解码分支解释成v1：非空合法单矩形、buffer坐标域。
v1的intervals不能为空；v2单exact片段兼容intervals等于该片段，多片段、空集及bounds_only
的intervals必须为空。v2不能被悄悄降为v1；relation携带typed image，不另存未校验的摘要引用。
proof验证所有record版本、source/target image及原operation/domain身份；完整record进入原digest。

exact空集为pieces=(),bounds=()；bounds_only的pieces只能为空，bounds必须为合法非空矩形。
exact非空bounds必须等于pieces精确包围范围。空间秩/单位由space合同确定，bytes空间只接受一维。
subtract返回exact余集，covered_by_union以exact余集空为proved；任一不完整几何时为unknown。
bounds_only仅可辅助证明不相交，不能证明equal/cover/初始化来源。

SemanticBufferFact追加可选StorageView(storage_id,stride_expr_ids=(),elem_offset_expr_id=None)。
shape/dtype沿用原字段，不重复保存；空stride表示该TIR buffer的默认紧凑布局；显式未知不能编码成空。
新增表达式通过已有_expression登记和resolver求值，不能解析details中的旧字符串。
byte_offset=(elem_offset+sum(index_i*stride_i))*element_bytes，stride/elem_offset都是元素单位。
只有静态或当前上下文中可完整求值的view参与跨view映射；未知shape/dtype/stride保留unknown。

### 9.2 同一存储身份必须贯穿提前过滤

比较key=(space_kind, storage_or_view_id, private_domain)，不能只替换overlap函数：

- 同一view可直接在element_coordinates比较；已证明同backing storage的多个view先转共同bytes。
- 无layout的旧同view仍可比较；缺storage证据不是已知不同storage。保留原独立外部参数假设，
  不把任意缺证据buffer自动划成独立存储。
- private_domain沿用actor身份及既有generic/concrete冲突约束，不增加逐线程私有版本推理。
- AccessRelationIndex先查storage再判disjoint；CTA written集合按storage纳入只读alias；
  pipeline_data/frontier/dense fallback按相同key分组。
- CopyGroups目的类型改用typed image；unknown overlap继续拒绝。wait/publish不改。
- ordered_async保存typed image并校验访问相等；最终source_pipeline.validate_ordered_async_resource_orders
  使用同一image key与relation摘要，反向Tensor资源顺序仍拒绝。
- 静态dependency/transfer消费者不调用某一轮的绑定结果冒充通用证明，只用其当前静态query。

### 9.3 第一条相关索引规则及真实范围

先支持非负连续空间轴x∈[L,U)，整数步长1、N>0的floordiv/floormod配对。
两维允许各加一个已完整绑定的整数offset；索引宽度为1；同一轴必须从fact身份对应，
两个use的expression ID可不同。其它维是固定值或与该轴独立的已证明矩形。
不支持truncdiv负数语义、额外缩放、非单位步长、对角线冒充矩形、未知predicate或裁剪后的未知参与域。
未命中继续现有精确小域算法/拒绝，不能端点采样。

完整对齐范围[L,U)且L%N=U%N=0，联合图像为[L//N,U//N)×[0,N)，可沿用旧单矩形合同。
不对齐情况在集合阶段分首段/整行/尾段至多三片；在单矩形阶段仍拒绝。
手算：[0,2048),N128→[0,16)×[0,128)；[127,258)→{(0,127)}、[1,2)×[0,128)、[2,3)×[0,2)。

主会话复查保存件：DeltaNet fp32、GatedDeltaNet fp32/native、GLA fp32四例均为
axis:0017 parallel，start=0、extent=2048；axis:0016 kt start0、extent8，在实例中已绑定。
tx256、ty/tz1；对应操作在consumer的128线程域，但x是逻辑空间轴，不乘线程数。
shared索引(kt%2,x//128,x%128)，global索引(bx,by,kt*16+x//128,x%128)，每维width1。
参与域只用于确认无未解释线程谓词，不将它替换x的2048元素域。
原B1/B2/B3五例尚需分别填表达式/view表，不因本规则通过而宣称其适用。

## 10. 可立即实施的 S2a（待复审批准）

为避免把确定可修的相关索引和全部格式迁移绑成一次大改，先实现9.3的**完整矩形**规则：

1. 在model/queries中定义共享的精确轴拆分证明，输出旧intervals或None。
2. pipeline_data._rectangular_intervals先尝试此规则；仅完整exact矩形进入原合同。
   CopyGroups等已有调用者自然复用。旧schema、digest、storage比较、版本顺序完全不变。
3. 先修上述四例相关索引拒绝，验证进入后续阶段及四examples不退化；随后完成集合/多view阶段。

这不是用bounds填intervals，也不将S2a当整个S2完成。它不需要9.1新字段提前落地。
所有多片段、partial coverage、storage-view、无序WGMMA问题仍在54项账本中继续处理。
测试：对齐大范围无枚举、非零对齐start、固定offset、轴重命名、相同变量名不同ID、
负数/不对齐/稀疏/线程过滤负例；小域精确穷举对照，初始化和顺序拒绝不得消失。
