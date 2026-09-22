# S2a-2 平移与 fragment：独立代码审阅

日期：2026-09-22。审阅者：独立 session `/root/identity_test_fixture`。

结论：**限定 CODE PASS，未发现阻断项。** 对照 [设计审阅](../plans/middle-ir-fused-image-extension-design-review-20260922-cn.md)，审阅 `access_images.py` 及 `test_aligned_access_images.py` 本次增量。

## 核查结果

- sub 只解析已证明分量减 exact offset，未接受反向减法或额外缩放。
- exact_integer_offset 复用中央 children 和当前 query，检查固定子树内每个表达式值为整数且处于该节点 dtype 范围。add 与 sub 均使用它；component 链各结果区间仍单独检查。
- cancellation 负例使用 extent=128、divisor=128，使 quotient=0、row=maxint 本身合法；最终减法为 -1，但 offset 的 `2**30*2` 先溢出，因此拒绝。此反例确实隔离了中间溢出，未因前面的 row 已越界而误通过测试。
- fragment 只加入几何 scope 白名单；thread 索引、全域 guard、axis 身份和配对证明未改，local/register 仍不进入快路。下游 buffer/actor 版本域和完成顺序规则未改变。
- 新 fragment 正例同 actor 版本完整，改为另一个非 generic actor 后仍缺初始化；没有借几何成功合并私有状态。

## 独立验证

设置 `PYTHONPATH=src;runtime/src`：

```text
python -m pytest -q tests/test_aligned_access_images.py tests/test_rectangle_frontier.py tests/test_pipeline_access_frontier.py tests/test_source_pipeline_contracts.py --tb=short -rs
```

**157 passed，3 skipped，2.97 秒**。三项跳过依赖 pinned 官方 TileSight。另有既有 `parametrize(product(...))` 的 pytest 未来弃用提示，非本次功能失败。

另外独立执行三个 fragment 探针：完成依赖改为 start/issue 后仍报 unordered_access_conflict；部分 spatial mask 不进入 exact 快路；索引包含已绑定代表 thread 的第三维仍拒绝。三项均通过。

主 session 固定环境 `s2a2-contracts-r1.xml` 为 **129/129 passed，3.57 秒**，该结果单列，不与本地测试数量相加。

真实 DeltaNet carry/GDN recurrence 的正式终态另记；数学几何成功不是成本、周期或端到端成功。未修改产品/测试、未执行 GPU/NCU/CUPTI、未提交或推送。

## 后续真实结果

主 session 返回：DeltaNet backward carry 的访问证明已全部通过，但最终 device shared allocation 为 288 KiB，超过目标 H200 容量，原测例仍失败，不计 complete。是否另增合法配置由用户决定，不能改写原失败记录。

GDN h recurrence 推进到 access:0037：固定 t 下 shared `g_c[t%2, x//128]` 的单维商投影。该项进入独立 S2a-3 设计，不把原 S2a-2 扩展验收当成完整成功。
