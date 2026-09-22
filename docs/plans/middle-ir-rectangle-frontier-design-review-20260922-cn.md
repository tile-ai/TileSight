# S2b-1 单视图矩形切分：独立设计审阅

日期：2026-09-22。审阅者：独立 session `/root/identity_test_fixture`。

结论：**限定 DESIGN PASS，可以实施。** 本结论只覆盖 [矩形 frontier 方案](middle-ir-rectangle-frontier-design-20260922-cn.md)，不批准新 schema、跨 storage/view 推理、稀疏包围盒或同步顺序放宽。

## 核查依据

完整阅读本次方案，并对照 `model/graph/access_frontier.py`、`pipeline_data.py` 的调用和失败回退，以及 `tests/test_pipeline_access_frontier.py` 的原版本参考证明。

GLA 的 257 条 `q_shared` 记录已经是精确矩形，问题是整体与局部记录有部分重叠，而不是缺少地址信息。按所有矩形边界分割，能够构造访问域的精确不相交单元；无需把源访问改成新对象，也无需提高旧 256 条 dense fallback 阈值。

## 已认可的实施合同

1. 先保留原 buffer/private 实例域分组和同形/不相交快路。只在 `non_equal_overlapping_rectangles` 时尝试切分；mixed rank、未知几何、原比较预算耗尽不转换为切分成功。
2. 切分只加入原矩形完整覆盖的单元。每个单元继承原 `(position, access)` 引用，调用已有 endpoint frontier；拓扑排序只用于找到候选前后者，实际有序仍须 done/start 可达或原访问级协议证明。
3. `access_precedes` 收到原对象，不能给它换成片段 intervals。原 ordered-async access identity、协议前提及最终 Tensor order 校验均不变。
4. 每个原 read 的结果是各单元最新 writer instance ID 的并集，确定性排序。实现时应按原 position 累加，不能让后一个单元覆盖前一个单元的版本。任何单元无初始化仍须保留 unresolved；只有原 entry_version 能贡献 external_entry。
5. 同 instance 的 read_write/atomic 写不能作为自己的输入版本。局部新写只替换覆盖的单元，未覆盖单元继续保留此前初始化来源。多个有序分区写可以共同初始化一个整体 read。
6. 单元和原访问关联预算在物化之前预检，物化期间保留累计计数，避免多个矩形分别低于阈值而总体超限。超限明确返回 budget 原因；当前 `pipeline_data` 已禁止对带 budget 的原因再走 dense fallback。无数据安全结论可从预算耗尽推出。

## 验证要求

方案所列正反例足够，无需扩大到新的证明框架：整体初始化加局部更新、多个分区联合覆盖、孔洞、无序部分重叠、private 域隔离、read_write 自初始化拒绝、预算、输入排列无关、小域逐坐标参考。

小域对照应比较最新版本并集与 unresolved，而非继续把旧 dense 参考中“必须有一个完整覆盖写”的限制当作正确答案。原相等/不相交行为继续用既有参考测试；新联合覆盖由独立逐坐标参考验证。

保留原对象回调和最终 Tensor order 反转负例。真实 GLA 应单独记录 q_shared 是否解决及下一阻断；不能将一个数据证明通过写成完整 latency 成功。

本次为设计审阅，未实施产品、未新增 GPU 测试、未改变 54 项范围。实现完成后仍需独立代码审阅。
