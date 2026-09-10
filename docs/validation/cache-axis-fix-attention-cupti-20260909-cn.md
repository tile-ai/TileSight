# Cache 坐标映射修复与 Attention / CUPTI 对比

日期：2026-09-09。基于 `feature/ir-python-tilesight-h200` 当前工作树。

## 结论

修复了没有显式 swizzle 时，cache 坐标顺序与 IR launch 轴绑定不一致的问题。
非方形 GEMM 的最佳预测由 3.837733 ms 降为 2.417245 ms，CUPTI 为 2.414159 ms，
误差从 +58.97% 降为 +0.13%。没有调整官方吞吐数据、定标、occupancy 或测例参数。

Attention/GQA 的最佳预测没有因此改变，四个测例仍高估 32%–37%，尚未满足 10% 要求。
本轮只是重新运行模型，并与原来身份匹配的 CUPTI 数据比较，没有重新采集运行时间。

## 修复方式及边界

旧实现把逻辑 `(M,N)` 网格直接交给 `PanelTraversal(row_panel=1)`，
实际是 M 优先，却在报告中称为默认 row-major。两个冻结 GEMM 的 IR 中，
`blockIdx.x` 对应 N，`blockIdx.y` 对应 M；原来的转换没有保持这一对应。

现在采用统一规则：

1. 从 semantic axis 的 `binding_tag` 获取 `blockIdx.x/y/z` 绑定。
2. 无显式 swizzle 时，使用明确声明的 x 最快、y 次之、z 最慢的线性化假设。
3. TileSight `RowMajorTraversal` 的最后一个坐标变化最快，因此同时重排 grid 维度、
   坐标标签和访问索引映射；不能只改遍历对象或只交换尺寸。
4. 普通访问投影和 contraction 访问投影使用同一个 launch 轴排序规则。
   这里根据访问语义处理，不根据 kernel 名称或算子类别处理。
5. `CacheTraversalSnapshot.coordinate_bindings` 保存 cache 坐标与 IR launch 轴的对应，
   报告明确记录：这是建模假设，不是观察到的 CTA 执行顺序。
6. 显式 swizzle 仍走已有的 panel 处理，不在本轮重新解释。

没有引入 CUDA、PTX、SASS 或二进制依赖。IR 能证明坐标绑定，不能证明实际 CTA 的全局执行顺序。
官方 cache 采样仍为 `sample_budget=512, seed=0`，没有为这两个测例切换为全量采样。
因此本次吻合不等于所有 cache 容量、采样与调度假设都已经验证。

修改位置：`lowering/cache_projection.py`、`lowering/cache.py`；对应回归在
`tests/test_cache_projection_contracts.py`。

## 条件与完整结果

模型运行于 183 的独立目录 `/home/ang.gao/tilesight-cache-axis-fix-hkFeEe`，
经正式 `profile_source_primfunc` 入口，使用 TileSight 官方计算、访存和 DAG/native 分析。
TileSight revision 为 `48e4158459bee5df830ae4ab7dda541edaa3dc4d`，
TileOps revision 为 `95ba6cae78856ec2f610535fde3d44df198d39e8`，TileLang 0.1.12。

CUPTI 来自原冻结实验：H200 GPU 1，SM 1500 MHz、显存 3201 MHz，
GPU UUID `GPU-3a3112ff-837c-3b87-38d1-cb203d656589`；每测例三组、每组 20 次。
复用已有地址准备和计时协议，不增加 L2 flush。汇总程序重新检查 PrimFunc 身份、
原始计时统计与本轮模型源码摘要。16384³ GEMM 的设备稳定性未通过，仍不计精度。

单位为 ms，误差是 `(模型最佳预测 / CUPTI - 1)`。

| 测例 | 已搜索顺序的最佳—最差预测 | CUPTI | 最佳预测误差 |
| --- | ---: | ---: | ---: |
| GEMM 8192³ | 2.417245–2.617043 | 2.418751 | −0.06% |
| GEMM 16384³ | 23.687439–29.714683 | 计时不稳定 | 不计 |
| GEMM 16384×4096×8192 | 2.417245–2.417245 | 2.414159 | +0.13% |
| MHA，S=8192 | 1.157993–1.337750 | 0.868106 | +33.39% |
| MHA，S=16384 | 4.609253–5.330035 | 3.355848 | +37.35% |
| GQA，S=8192 | 1.157993–1.337750 | 0.874394 | +32.43% |
| GQA，S=16384 | 4.609253–5.330035 | 3.379096 | +36.40% |
| Add，2²⁶ 元素 | 0.112971–0.112971 | 0.097855 | +15.45% |
| Add，2²⁷ 元素 | 0.225715–0.225715 | 0.193199 | +16.83% |

全部为 FP16。GEMM tile=128×128×64、stages=3；Attention/GQA B=1、Hq=16、D=64、
非 causal，MHA Hkv=16、GQA Hkv=4，tile=64×64、stages=2、threads=128。
Attention 使用 TileOps `GQAPrefillDenseFwdKernel`，不是独立的 FlashAttention-3 库实现。
Add 为 register_copy、threads=256、每线程 4 元素。

9 个测例都有完整时间；8 个可比较，其中 2 个最佳预测在 10% 以内。
周期顺序搜索仍标为 `search_complete=false`：表中是已搜索顺序的最好和最差结果，
不是全局最优/最差保证，也不是统计置信区间。时间数值完整与搜索穷尽是两件事。

完整参数、各 phase timing、有限循环与尾波、源码身份、原始 CUPTI 身份检查见
[结果 JSON](../manifests/large-kernel-cache-axis-fixed-cupti-20260909.json)。

## Attention 接下来查什么

以 MHA S=8192 为例，当前一轮 DAG 的最佳 II 为 559.880 ns：

| 当前模型中的量 | ns |
| --- | ---: |
| CUDA resource service 合计 | 447.825 |
| Tensor resource service 合计 | 165.767 |
| SFU resource service 合计 | 149.055 |
| SMEM resource service 合计 | 220.500 |
| L1.5 resource service 合计 | 188.351 |
| DDR resource service 合计 | 17.164 |
| 资源下界 | 447.825 |
| recurrence / credit 下界 | 146.762 / 146.762 |
| 已搜索最佳 II | 559.880 |

这些是提交给 TileSight 的模型值，不是单独实测的 phase 延迟，资源合计也不能直接相加为 II。
本次 cache 映射修复没有改变其最佳 II；因此不能把 Attention 的剩余偏差继续归因于
刚刚修正的 GEMM 遍历错误，也不能仅凭总时间认定官方吞吐数据不准。

下一步优先核对：

1. CUDA 算术、归约和 SFU 的语义工作量与资源映射，特别是归约是否重复计数、
   哪些工作被串行化；当前 CUDA service 是最大的资源下界。
2. DAG 依赖与顺序搜索是否引入不必要的限制。当前搜索未穷尽，最佳 II 不能当作理论最短 II。
3. source-level residency、有限循环和 grid 组合是否与采用的抽象一致。
   当前 S=8192 为 2048 CTA、128 次内循环、16 个 wave，完整时间为
   `16 × 72.374571 µs = 1.157993 ms`。

上述是待验证方向，不是已经查明的误差根因。本轮不调整这些部分。

## 验证与复现

- cache 坐标回归：非方形网格、交换 x/y 绑定、普通三维访问、显式 panel swizzle。
- 本地 cache/source binding/schedule 三组测试：65 passed，4 subtests passed。
- 183 正式 native 模型入口测试：1 passed，5 subtests passed，17 个无关测试未选中。
- 修改的 cache 文件及测试 Ruff 检查通过；`git diff --check` 无差异格式错误。
- 不重复全仓扫描，不修改 CUPTI，不变更官方 cost，不为 kernel 名称增加路由。

模型运行使用 `tools/compare_corrected_large_kernel_model.py` 和原冻结 manifest。
本地原始报告在工作区相邻目录 `tilesight-cache-axis-fixed-results-20260909/`，
远端原始报告在上述实验目录的 `comparison-fixed/`。

```powershell
$env:PYTHONPATH='src'
python tools/summarize_corrected_large_kernel_comparison.py --models ../tilesight-cache-axis-fixed-results-20260909 --captures ../tilesight-cupti-evidence-formal-gpu1-20260909/capture/formal-gpu1 --source-reference current --output docs/manifests/large-kernel-cache-axis-fixed-cupti-20260909.json
```

旧 CUPTI 归档 SHA256：`0f40c699208771f754357018dd86bae570209741ade3ed2bcaf22b574d12c667`。
汇总中的 `periodic_dag_and_ii_unchanged` 沿用原工具字段，部分为 false 是因为本轮
cache timing/II 确实改变；本轮没有宣称所有 timing 保持不变。
