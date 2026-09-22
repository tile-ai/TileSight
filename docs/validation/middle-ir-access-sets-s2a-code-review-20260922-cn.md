# S2a 完整矩形访问证明：独立代码审阅

日期：2026-09-22。审阅者：独立 session `/root/identity_test_fixture`。

结论：**限定 CODE PASS，未发现必须修改项。** 只批准完整对齐 fused div/mod 矩形规则及其现有消费者接线；不代表 S2b、54 项全量修复或新增 latency 覆盖完成。

## 审阅范围

基线为 `e4f60976be09d8d7bc50c31002b8f8c889af6fa8` 加当前未提交修改。本次审阅：

- `model/queries/access_images.py`：解析式 exact rectangle 证明。
- `model/graph/pipeline_data.py::_rectangular_intervals`：调用并返回原 intervals。
- `tests/test_aligned_access_images.py`：正反例、独立枚举及下游数据证明。

此前 generic 前置修改不在本次重复审阅范围。审阅遵循 [S2 设计](../plans/middle-ir-access-sets-design-20260922-cn.md) §9/10 和 [限定设计审阅](../plans/middle-ir-access-sets-design-review-20260922-cn.md)。未修改产品或测试，未调用 GPU、lowering、NCU、CUPTI。

## 关键核查

1. 对同一个未绑定 parallel axis，在非负完整区间 `[L,U)`、`L/U` 都整除正整数 `N` 时，`(x//N,x%N)` 的像确实为完整矩形，不是包围盒。代码检查两根的 axis fact 身份和除数，不按变量显示名称合并。
2. 两个相关维度宽度必须为 1，额外维度必须能由既有 resolver 确定为固定整数；不能丢弃第三个相关维度。CTA/时间 offset 复用当前绑定，不重复展开。求商、取余、加法和变量区间受整数 dtype 范围检查；cast、额外缩放等没有被当成等价变换。
3. 只接受 global/shared/dynamic_shared。索引包含 thread axis 时，即使代表线程已绑定，也不进入快路径；local/register/fragment 保留原证明路径。
4. 显式访问谓词以及所有祖先分支均须证明对完整访问域成立。有线程谓词时检查参与域的每个坐标；没有参与域或存在不满足谓词的参与线程即返回未命中。不能拿 thread=0 的结果代表完整 actor。
5. 未命中返回 `None`，继续原精确证明或原拒绝；没有增加旧枚举预算，没有引入新 schema、storage identity、Work 数量或同步边。
6. 下游仍执行原版本初始化及 happens-before 检查。测试将原完成端点改为 issue/start 后仍得到 `unordered_access_conflict`，几何成功不会自动证明异步完成。

## 独立验证

在本地设置 `PYTHONPATH=src;runtime/src`，执行：

```text
python -m pytest -q tests/test_aligned_access_images.py tests/test_source_pipeline_contracts.py tests/test_managed_copy_groups.py tests/test_pipeline_access_frontier.py tests/test_ordered_async_access.py --tb=short
```

结果：**142 passed，11 skipped，3.49 秒**。跳过项不计为通过；此结果不是完整依赖环境验收。pytest 另提示 `parametrize` 使用 `itertools.product` 迭代器将在未来弃用，目前不影响结果，非本次阻断项。

新增规则包含 45 组小域独立穷举对照、大域禁止枚举、非零起点、offset、不同表达式同轴和不同轴反例；还有非对齐、负域、未知/部分 mask、私有 scope、整数溢出及不支持表达式反例。

另外运行 5 个独立祖先条件/参与域探针：在 `tid < 128` 的 true 分支，参与线程 `[0,128)` 接受、`[0,256)` 拒绝、参与域缺失拒绝；在 else 分支，`[128,256)` 接受、`[0,128)` 拒绝。探针保持代表线程绑定为 0，确认实际使用完整参与坐标，五项均通过。

## 保留边界

多片段、不对齐、部分写联合覆盖、storage byte view 及跨 view 提前过滤仍属于 S2b。本次没有解决或放宽它们。Attention bwd 的无序 WGMMA/TMA、WGMMA/elementwise 也不由本规则放行。

四份保存的真实 bundle 及其下一阻断由主 session 单独记录；本次独立审阅没有重跑这些输入，也不把消除 correlated-image 错误表述成 native complete。主线后续应继续使用同一固定 54 项台账记录进展。
