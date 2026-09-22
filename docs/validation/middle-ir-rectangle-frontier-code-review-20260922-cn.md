# S2b-1 矩形 frontier：独立代码审阅

日期：2026-09-22。审阅者：独立 session `/root/identity_test_fixture`。

结论：**限定 CODE PASS，未发现必须修改项。** 只覆盖同 buffer/view、现有 private 域内的 exact 矩形部分覆盖证明，不代表全量 S2 或 54 项已经完成。

## 审阅范围与结论

对照 [已通过设计](../plans/middle-ir-rectangle-frontier-design-review-20260922-cn.md)，审阅当前 `model/graph/access_frontier.py` 修改、`tests/test_rectangle_frontier.py` 新增测试，以及 `test_pipeline_access_frontier.py` 中旧 partial overwrite 的断言迁移。

- `_partition_rectangles` 以所有维度端点形成单元，每个矩形仅加入它完整覆盖的单元；不生成包围盒内的空洞，不枚举 tensor 元素。
- memberships 在物化前按各维分段数的乘积、原访问记录数量预检；唯一 cells 在实际插入前检查。预算对象跨 buffer/private 域累计，超限终止并返回明确 budget 原因。
- 单元内仍保存原 `(position, access)`，ordered-async callback 收到原对象；没有修改 intervals、Work、phase、同步边或协议身份。
- 原 read 的版本按 position 维护集合，各单元来源并集后确定性排序；局部新写不会清除其它单元的旧初始化，任何未初始化单元仍贡献 unresolved。原 entry_version 才能贡献 external_entry。
- read_write 不用本 instance 写初始化自己的读。排序只选择候选相邻访问，实际接受仍取决于完成可达或现有访问级协议，不由拓扑排序推导完成顺序。
- 只有原几何结果为 `non_equal_overlapping_rectangles` 才切分。mixed rank、未知值及原预算耗尽仍拒绝；private/generic 域隔离不变。
- 旧 partial overwrite 测试保留原 dense 版本结果断言，改成 frontier 直接返回相同版本，并非删除版本检查。

## 独立 CPU 验证

设置 `PYTHONPATH=src;runtime/src`，执行：

```text
python -m pytest -q tests/test_rectangle_frontier.py tests/test_pipeline_access_frontier.py tests/test_ordered_async_access.py tests/test_source_pipeline_contracts.py tests/test_managed_copy_groups.py --tb=short -rs
```

结果：**108 passed，11 skipped，1.78 秒**。跳过原因是本地缺少 pinned TileSight checkout 或 TileLang，不计为验证通过。

新测试包括 20 组二维随机矩形的逐坐标最新版本参考、输入记录重排、联合覆盖、空洞、局部覆盖、read_write、自有/外部初始化、private 域、预算和原对象回调。未以旧 dense 的“必须存在单一覆盖写”限制作为新联合覆盖的参考答案。

另外独立执行四项探针，均通过：

1. 整体初始化之后，两个互不重叠且彼此没有依赖的分区写，通过各自 done→read 联合提供整体 read，版本为两个写的并集。
2. 删除其中一个 done→read 后，仍因实际无序访问拒绝，而不是接受当前拓扑排列。
3. 两个 private 域各需 7 个 memberships，累计预算 13 明确失败。
4. 相同输入累计预算 14、cells 预算 6 精确通过，统计量分别为 14、6。

## 真实输入及边界

主 session 报告保存的 GLA 输入同步与 data 均 complete，包含 1222 条访问，下一阻断为 fold 的 unaligned time axis。本次独立审阅没有重复运行真实保存件，仅将该状态作为主 session 的验证证据，不据此声称正式 latency 成功。

不对齐/稀疏 image、多 storage view、byte-layout 转换及无序 WGMMA/TMA 仍属后续边界。本轮没有改 schema 或最终 Tensor order 校验；相关官方环境测试跳过情况已如实列出。

仅新增本审阅记录；未修改产品或测试，未启动 GPU/NCU/CUPTI，未提交或推送。
