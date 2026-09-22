# S2a-3 单维商余投影：独立代码审阅

日期：2026-09-22。审阅者：独立 session `/root/identity_test_fixture`。

结论：**限定 CODE PASS，未发现阻断项。** 范围仅 `model/queries/access_images.py` 与 `tests/test_aligned_access_images.py` 的单分量扩展及固定维整数检查；依据 [已通过的设计](../plans/middle-ir-fused-projection-design-review-20260922-cn.md)。

## 核查结果

- `parts == 1` 只接受已有完整、非负、对齐平行轴上证明出的商或余数像。其它地址维必须是当前上下文中完全确定的整数；并非取每维上下界拼包围盒。
- `parts == 2` 仍要求同一 axis 身份、相同正除数及商余配对；双商、双余数和第三相关维不放宽。零个分量也不走此规则。
- 固定维同样经过 `exact_integer_offset` 的完整表达式子树类型范围检查。即使最终整数合法，内部乘法溢出后抵消也不能被当成合法固定坐标；本次单分量扩展没有绕过 S2a-2 的拒绝。
- thread 地址拒绝、完整 guard/参与域、fragment actor 隔离等原规则不变。没有增加同步边或修改版本顺序。
- 返回值仍只有精确地址集合 intervals，没有 Work 次数。测试保留原 operation 与完整 axis.extent；8192 次读取的重复地址集合变成 64 个元素，不代表把读取计数降为 64。

## 独立验证

本地执行：

```text
PYTHONPATH=src;runtime/src
python -m pytest -q tests/test_aligned_access_images.py tests/test_rectangle_frontier.py tests/test_pipeline_access_frontier.py tests/test_source_pipeline_contracts.py --tb=short -rs
166 passed, 3 skipped, 3.19s
```

3 项 skip 均缺固定官方 TileSight checkout，不计作通过。另以临时只读 CPU 探针验证 5 项：非零对齐起点的单商/单余数各自独立穷举相等、固定维溢出抵消拒绝、单分量部分 mask 拒绝、移除完成顺序后的单分量访问仍因 `unordered_access_conflict` 拒绝。

真实 GDN h 正式结果由主会话另行记录；本审阅不把几何通过登记为 latency 完成，也没有采集 GPU 数据。
