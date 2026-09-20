# Named barrier 代次修正：实施与验证

日期：2026-09-20。基线：`9065a32` 加上下文循环 Stage A；分支 `fix/contextual-loop-execution-20260920`。
方案与审阅分别见[设计](../plans/named-barrier-generation-20260920-cn.md)、[独立审阅](../plans/named-barrier-generation-review-20260920-cn.md)。

## 1. 实际修改

- `model/graph/named_barriers.py`：只对 named 动态事件做有预算的全可达顺序探索，压缩普通事件前置关系；不同代次匹配、阻塞、超额或预算耗尽均明确 incomplete。
- `model/graph/synchronization.py`：named 不再进入原每线程 ordinal 分组；mbarrier、TMA、WGMMA、cp.async 原规则保留。
- `contracts/source/synchronization.py`：集中维护可选搜索统计、协议识别、唯一事件归属、等待归属及真实前代 release 路径检查。JSON 回读使用同一检查；完整结果不能含 incomplete 的 named generation。
- `tests/test_named_barrier_generations.py` 与原同步测试：覆盖同组/异组启动、无启动阻塞、歧义、预算、防跨代、末尾 partial、协议隔离、篡改 JSON，以及动态 ID 排序不影响代表坐标。

没有修改 kernel、成本、驻留策略、官方 TileSight 或正式非均匀数量准入条件。
没有把旧 persistent 成功测试改成 unsupported/skip。

## 2. GPU 与真实高层 TIR

GPU 协议证据见[前置排查](persistent-load-and-barrier-triage-20260920-cn.md)：原始旧 persistent kernel 和两种启动通知的最小对照均执行成功。
本次解析验证本身设置 `CUDA_VISIBLE_DEVICES=''`，禁止 compile/lower/CUDA 初始化；只使用同一原始 get_tir 输入。
TIR SHA256：`d636eb7b89fc69285fc8f0e4589133e71d4f5d0ee6d2ef5a47d0502fd397721d`。

| 项目 | CTA 0 | CTA 124 |
|---|---:|---:|
| 每逻辑流 KV 迭代 | 34 | 17 |
| 动作数（与 Stage A 相同） | 2129 | 1074 |
| 上下文循环访问记录 | 21 | 12 |
| named1 / named2 完成代 | 各 34 | 各 17 |
| named1 最后无等待者的 partial | 1 | 1 |
| query 收尾 named3 / named4 完成代 | 各 4 | 各 2 |
| 搜索访问状态 | 230 | 114 |
| 待探索状态峰值 | 58 | 28 |
| 唯一终止状态 | 1 | 1 |
| 状态预算 | 20000 | 20000 |
| 同步结果 | complete | complete |

named3/4 是原高层 TIR 中每个 consumer 在 query 收尾执行的 `storage_sync(...,3/4,128)`，不是本轮添加的同步。
最后 partial 不产生 release。所有实际等待均具备完成关系，原先错误的同步环消失。
这里只分析两个代表 CTA，不声称已遍历 132 个 CTA，也未得到该 persistent 的正式 latency。

## 3. 回归结果

183、TileLang 0.1.12 的完整依赖环境运行以下六个文件：

```text
test_named_barrier_generations.py
test_source_synchronization.py
test_source_finite_state.py
test_source_async_scope.py
test_contextual_loop_execution.py
test_source_pipeline_quantity_context.py
```

最终结果：**75 passed，7.80 秒，无 skip**。本地实现者与独立审阅者的定向测试也通过；本地缺 TileLang 的跳过不作为 GPU/依赖环境通过证据。

四个正式 `examples/python_api.py` 源分析示例均禁用缓存、重新取得 TIR，使用官方 TileSight `48e4158`，模型结果完整且与 Stage A 基线精确相等：

| 示例 | 修改前/后预测时间（µs） |
|---|---:|
| GEMM 8192³ | 2671.755831318539 |
| GQA sequence=8192 | 502.6986365502127 |
| Sum 8192×8192 | 36.62140952380952 |
| GELU 67108864 元素 | 71.23139047619047 |

GQA 仍走原周期分析，没有改走有限串行 fallback。这些是模型回归，不是新 CUPTI 精度比较。

## 4. 本轮发现并修正的回归

首个版本按动态 action hash 选 generation 的代表事件，导致不同迭代可能选到不同 actor 的坐标，正式 GQA 报 `finite_interior_is_not_translation_invariant`。
修正为：在全路径唯一性已证明后，仅对发布的成员/代表采用稳定 actor、源事实、端点优先排序，动态 ID 仅最后区分身份。未改搜索选择、真实依赖和周期折叠规则；新增反转动态 ID 的回归。

独立审阅还发现 JSON 可以将 named generation 降级为 incomplete 并删除 join 输入，而整体仍宣称 complete；已增加 named-only 合同拒绝和回读反例。未继续扩展其他协议的加固。

诊断脚本首版漏列已有 named3/4，造成 CTA0 计数表断言失败；产品同步结果已完整。核对原 TIR 后补齐独立预期，最终两个 CTA 脚本均通过。原失败输出保留，不隐去。

## 5. 证据和版本

仓库同级 `contextual-loop-validation-20260920/` 保存脚本和原始产物：

- `named-real-final-20260920/`：两个真实 CTA 的完整 JSON 和汇总。
- `named-examples-final-comparison.json`：四个正式示例精确比较；完整报告保存在 183 本轮任务目录 `named-examples-final-20260920/`。
- `named-final-targeted.xml`：最终 75 项测试。
- 早期 `named-real-20260920/`、`named-real-tail-20260920/` 保留诊断过程证据。

实际生成最终真实 TIR / 四例结果的求解器与接线文件和最终工作区相同；之后 contracts 只新增重复等待、负代次和 complete/incomplete 回读拒绝，不改变生成结果。最终合同以这些已保存 JSON 重新校验，并通过完整依赖环境 75 项测试。
最终本地与 183 三个产品文件 SHA256 完全相等：

```text
contracts/source/synchronization.py b259fb96bbb736f7f2f522543f4d451322d97ae1146feb510a3b8a2627ccb801
model/graph/synchronization.py      1182f16b43e73c79c5ad1041a874105439eda9626b7d4aa005a34bee7e5e115c
model/graph/named_barriers.py       fee71047948706a6a75497b38a0e64c1658436dbff4f7c92c4746bc703f6141a
```

## 6. 尚未完成

上下文循环计划 B/C：将逐 CTA 实际实例接入 Work、访问/版本依赖、有限 DAG 和最大完整 CTA 时间组合，再迁移原 10 函数/13 条失败的有效测试职责。
本轮没有重跑全仓测试、wheel 或全仓 CUPTI，也没有 commit/push；不以本子问题通过声称整个计划完成。
