# S2b-1：单视图精确矩形的部分覆盖

日期：2026-09-22。状态：独立设计及代码审阅通过；GLA 数据证明和正式 latency 已通过。实施者：主 session。
这是 S2 访问集合计划的独立、无 schema 变更子集；不代表多 view/稀疏 image 已实现。

## 真实输入和缺口

GLA 保存件 `s1-prelude-11-r1/gla-decode-fp32-b64-h16-d128`：
`q_shared` 257 条记录包含一个 `[0,128)` 的整体访问及每个单元素区间两次访问。
每条记录已经是精确矩形。同形/互不相交 frontier 拒绝部分覆盖，而旧成对证明仅允许最多
256 条记录。不能升这个阈值或依靠一次排序制造先后。

## 方案

只在 `prove_access_frontier` 同 buffer、同 private 实例域内，对已经证明 exact 的
矩形发生部分覆盖时，按所有矩形的各维边界切分成不相交单元。每个原矩形只加入被它完整
覆盖的单元，不加入空洞。对每个单元运行已有 endpoint frontier，合并 read 的版本来源。

- 沿用原 `PipelineAccessInstance`，不修改 intervals，不产生新 Work/phase/edge。
- 单元列表保存原 `(position, access)` 引用。`access_precedes` 必须收到原访问对象，
  不能用伪造的小 intervals 匹配 ordered-async 协议。整访问有序意味着其片段有序。
- read 的版本为各单元的 latest writer ID 并集，确定性排序。任何单元没有前置 writer，
  仅原 entry_version 允许 external_entry；否则整个 read 仍 unresolved。
- 同 instance read_write 不以自己的写作为输入版本。冲突仍通过真实 done/start 或既有
  ordered-async 合同证明；一个拓扑排序本身不是顺序证据。
- private/generic 域规则、storage/view 的现有拒绝、最终 Tensor order 校验不变。
- 原相等/不相交快路径不变。仅 `non_equal_overlapping_rectangles` 尝试切分；
  mixed rank、未知几何和比较预算耗尽不被转换为安全结果。
- 切分采用有限预算（最多 4096 个单元、200000 个原访问/单元关联），生成前按每个矩形
  的分段数计算上限。超限明确 unsupported；不枚举 tensor 元素。
- 不新增 AccessImage/wire/storage_view 字段。本子集的所有公开输入/输出仍为原 exact
  矩形与原 read_versions；S2b 的多片段和跨 view 留在后续单独接线，不伪装成已完成。

## 验证

整体初始化后局部更新；多个分区写联合覆盖整体读；读保留旧初始化的未覆盖部分；
覆盖存在孔洞仍拒绝；部分范围无序读写仍拒绝；private 不串域；read_write 不自初始化；
预算上限；记录排列变化不改变版本语义。小规模以逐坐标独立参考实现对照。
确认 ordered-async callback 接收原对象、最终 Tensor order 反转仍拒绝。

GLA 重放应通过 q_shared 数据证明并记录下一阻断，随后正式入口及四 examples 回归。
其它小规模部分覆盖原本成功的测试应继续通过。新增 latency 数以正式执行结果记录。
