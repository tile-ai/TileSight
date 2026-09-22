# 中间 IR 覆盖扩张 S4a：同 view 稀疏条带访问集合

日期：2026-09-22。状态：DESIGN REVIEW REQUEST，未实施产品修改。

## 1. 基线、范围及统计身份

工作区 `tilesight-middle-coverage-20260922`，分支
`feat/middle-ir-coverage-20260922`，冻结提交
`cc51c9f4ee47b0099ffff1bcf3b5ae201e7424ed`，产品起点
`bd19a9ed86f0fdebf99a2a93c222edd16eb314df`。
旧 recovery 工作区不动，不迁入其 source fallback。模型继续仅消费现有中间 IR 主入口。

固定 54 原检查点为 31 complete / 18 unsupported / 4 failed / 1 timeout，
是 e4f6097 派生未提交文件快照，不是当前冻结 commit 的全量重跑。
该扫描早于最后的 S3b publication 校验与 S3c wait-count 修补。
S3c 后 GDN DH 的首阻断已变为 314368 bytes（307 KiB）shared 容量，
不能再立项为 waitN 上界缺口，也不能据此改写旧检查点汇总。

当前余项诊断分组（原 23 项不增删）：访问集合/版本 7、有限同步 4、
同 storage 不同 view 1、CTA 上下文/状态/边界 3、容量 2、逐实例 Work 1、
required Work 2、语义/依赖 2、native timeout 1。
容量两项原失败保留，标明 kernel/config 问题后跳过；不改 kernel、不加替代配置。
其它解析失败或未知错误不归因于 kernel。

本步只处理有限同步组中 GEMV 两个原配置的首个稀疏集合拒绝：

- `gemv-smallbatch-m1-n2048-k8192`
- `gemv-smallbatch-m2-n2048-k8192`

这不是按名称选择产品行为；产品按 typed access、buffer scope、有限 actor 域识别。
GEMM periodic grouping 由另一会话负责，公共入口/manifest/report/joint 由主会话负责。
其余组继续排队，本步不捎带空间 mask、storage alias、上下文 Work 或依赖修复。

## 2. 可复核的取证

历史远端只读 artifact 根：
`/home/ang.gao/middle-main-20260922-RX6Blh/artifacts/fixed54-s3b-checkpoint-r1`。
manifest SHA256：`f2184e425dfc404425fc75f222466cb7a01fa2af7f38baf7e8c85117e6373cf7`。
results SHA256：`d7c7a39060283890155ead3e6de12e0464a94abec1c1ada0bb93a25d20a76cef`。
两项 bundle 压缩文件的 SHA256：

| 原测例 | bundle.json.gz SHA256 |
|---|---|
| GEMV m1 | `06742387838cfdd1c2ecc5389cd90dc582a991b9ab1da6f4dc9f51849b5a9eb7` |
| GEMV m2 | `14bc6d5eea1803d7827238acf8bce860fc5e9107bc67da9b6344981fd360605d` |

两 bundle 的 `access:0013` 读取 `buffer:0004`，region_shape=(1,1,1)，
index roots=(expr:0051,expr:0052,expr:0057)。根表达式链明确为：

- expr:0051 = floormod(var:bk [axis:0014], 4)。
- expr:0052 = 0。
- expr:0057 = add(mul(var:tk [axis:0001], 8), var:_k [axis:0021])。
- tk 为 128 线程；_k 是每个有限 source 实例已经绑定的 serial 坐标。

所以单个实例访问 `{(bk%4,0,8*t+k) | t=0..127}`，不是 `[0,1024)`。
不得把不同 k 的时间实例先取并集；这会消除真正的版本/冲突边界。
原检查点进程墙钟约 m1 8.48 s、m2 8.38 s；仅是历史数据，不是本轮测时。

当前拒绝链：`synchronization.py` 的 active copy-group 检查 →
`pipeline_data._rectangular_intervals` → `sparse_access_image`。
移除这一检查不安全：后续 `PipelineAccessInstance`、frontier 与 dense fallback
也仍只有单矩形接口，不能将几何证明缺口误写成同步/读版本已经成立。

## 3. 最小语义扩张：精确单变化维条带，而非通用新解析器

保留现有 S2a aligned-divmod 和 S2b-1 rectangle-frontier 路径。
先调用原单矩形证明；只有其明确拒绝 `sparse_access_image` 时，尝试新查询。
新查询限定同一 source buffer view 的 shared/dynamic_shared access：

1. 同一有限实例的 CTA、serial/temporal 坐标和 finite-state 保持原绑定。
   完整枚举相关 actor 参与坐标，不能以代表线程替代；线程轴缺域直接拒绝。
2. 索引相关、尚未绑定的空间轴可按已有精确 extent/min 有限枚举。
   不把未绑定 temporal 轴当空间轴。联合坐标笛卡尔积上限仍为 4096，
   不是每维各 4096 后隐式扩张；空参与域或未知 extent 拒绝。
3. 联合求值所有地址根；恰好一个维度有多个起点，其它维度必须固定。
   此步不接纳两个变化维、相关二维图像、跨 view、private/global sparse 集合。
4. 每个点贡献其原正整数 region_shape 宽度；只在变化维合并相交/相邻区间，
   生成排序、去重、互不相交的精确矩形条带。保留空洞，不用 bounding box。
   不枚举矩形内每个 tensor 元素；最多 4096 个条带，超限明确 unsupported。
5. 显式 access predicate 和 enclosing branch 必须对完整相关参与域为所需真值。
   增加 guard-only 相关轴到联合枚举预算；部分/未知 guard 仍拒绝，不在本步实现过滤。
6. 复用现有 resolver 求值，不新写表达式求值器。全部地址表达式中间结果须为精确整数，
   且符合原 dtype，防止数学整数求值掩盖溢出；有限状态 definition 使用实例当前值。
   判定失败保留原因，不回退到代表 lane 或猜测常量。

这是 bounded exact finite-image proof 的窄子集，识别条件与 kernel 名称无关。
Work、流量重复次数和 cost 不由集合 cardinality 重新推导。

## 4. 一份集合，两个消费者；不改变完成/发布规则

### 4.1 数据契约

为 `PipelineAccessInstance` 追加默认空的 `interval_pieces` 字段
（tuple[rectangle,...]），旧单矩形保留 `intervals` 不变。
多条带时 `intervals=()` 且 `interval_pieces` 非空；集中 helper 取得权威 pieces。
构造/消费时拒绝两者冲突、混合 rank、非整数/非正区间及未规范化的条带。
原 rank-0 scalar 单矩形 `intervals=()` 与非空 pieces 要明确区分。
不将 sparse pieces 放进旧 intervals，不用 bounding box 作为兼容字段。

只给这一有限数据证明记录增加几何字段，不改 source semantic schema、原访问 ID、
原 workload owner、source phase、有限实例 ID 或 projection 边。
检查现有 codec 对默认追加字段的兼容性；需要改外层 codec 时先协调，不顺手改报告协议。

### 4.2 copy 同步检查

同步检查与 data proof 调用同一精确查询。
`CopyGroups` 已接受 `(buffer_id, rectangle)` 的序列：可把同一次访问的 pieces
展开为同一个 request 的多个 destinations/检查区域，保留同一个 completion token。
无需更改 commit/wait/publish 状态机，不把一个 copy 拆成多个 commit group。
hole 不应阻断无交集访问；任一 piece 与未完成或未发布 destination 相交仍拒绝。
wait_group(N)、空 commit ordinal、CTA publication 与真实 source HB 原封不动。

### 4.3 版本与冲突

frontier 以每个 piece 加入现有 rectangle partition，仍携带同一个原始
`(position, access)`；最终读版本按原 position 合并。
复用已有 endpoint DAG、cell/membership/order/query budgets，不增加默认上限。
统计 memberships 时包括所有 piece；一个 read 任一 piece 缺生产者仍 unresolved。
多个 piece 可来自多个真实 writer，但不制造 completion edge。

为减少 proof surface，本步 sparse buffer 若 frontier 不适用，直接保留
`access_frontier_unsupported`；不得进入只懂单矩形的 `_prove_dense_access_pairs`。
原全单矩形 buffer 的 bounded dense fallback 不变。
`ordered_async` 明确不接纳 `interval_pieces`，维持既有单矩形 WGMMA contract；
即使 sparse 目前只限 shared，也防止未来空 intervals 被当作相等 accumulator。

## 5. 文件边界与协作

预计产品改动只涉及：

- `contracts/source/access.py`：追加几何字段及一致消费 helper（或同 package 小模块）。
- `model/queries/access_images.py`：新增窄精确稀疏查询，保留已有 S2a 行为。
- `model/graph/pipeline_data.py`：接线查询、记录 pieces、屏蔽 sparse 的旧 dense fallback。
- `model/graph/synchronization.py`：同查询接线并将 pieces 展开供原 CopyGroups 检查。
- `model/graph/access_frontier.py`：piece → 原 access membership，原版本合并规则不变。
- `model/graph/ordered_async.py`：显式拒绝 sparse contract。
- 对应 tests 与本阶段 validation 文档。

`copy_groups.py` 原协议应无需产品修改，只增加 hole/交集测试。
不改 api/preparation/manifest/report/joint、periodic_projector/partition/native/periodic、
SourceDAG source_evidence、normalization 字符串、transfer_modeling/transfer_requests 来源选择、
device_execution source_evidence 或高级 IR input_preparation。
发现必须跨此清单或另一任务正在改的文件时，先通知该负责人并抄主会话。

## 6. 分阶段验收与停止条件

设计由主会话独立 review PASS 后才实施，完成后另一个会话独立 code review。

1. 纯 CPU 单测：128 lane 固定 k 的 128 pieces；改变 k 保留不同 image；宽度合并精确；
   不规则 actor 域；代表 lane 陷阱；跨维相关拒绝；private/global sparse 拒绝；
   guard 部分/未知、未知地址、溢出、空域、未绑定 temporal、联合预算超限拒绝。
2. 协议与版本：hole 无交集、任一 piece 真冲突、wait 未 publish 仍拒绝；
   多 writer 分片覆盖、单洞未初始化、partial overwrite、unordered conflict；
   原 access 回调身份和版本聚合；无新增 Work/phase/HB；partition budget 不回退绕过；
   sparse 不进入 dense/WGMMA 旧合同。保留 S2a/S2b/S3c 与 ordered_async 回归。
3. 独立远端部署当前批准的代码快照，固定 183 CPU-only 环境，
   `CUDA_VISIBLE_DEVICES=`、V2P_NUM_SMS=132，不修改其它任务部署或正在跑的扫描。
   先对两项原 manifest 参数跑正式 prepare/profile 入口，不用改造 bundle 代替真实解析。
   单测不替代这两项端到端；历史 skipped 测试不冒充新通过。
4. 两项分别登记输入/代码摘要、capture/lowering/建树/Work/synchronization/data/native
   各阶段可取得状态、错误与测时，进程墙钟及最终 latency（若成立）。
   阶段时钟无现成数据则明确 unavailable，不以总时间填每个阶段。
   首阻断消失但后续失败是进展而非 complete；新阻断先取证/另审，不按目标结果放松条件。
5. 小规模既有通过回归按单测结果选定，至少覆盖 copy pipeline 和矩形 Work 不变；
   如最终两项 complete，只报定向 2 项结果，不更新原固定 54 的 31 检查点。

出现硬件容量/确定非法配置按用户规则记录跳过；配额/权限失败立即报告，不绕过。
不 push、不跑 GPU、不新增合法补充 case；不改 cost/吞吐或必要依赖。
