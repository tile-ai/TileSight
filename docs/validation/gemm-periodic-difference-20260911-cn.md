# GEMM 转置配置的预测差异：隔离对照

日期：2026-09-11。仅诊断，不修改正式成本、依赖或缓存规则；没有新增 CUPTI 测量。

## 同配置比较

两者均为 FP16、A 不转置、B 转置，M=N=K=8192，CTA tile=128×128×64，流水深度为 3，当前按 H200 WGMMA 单 CTA/SM 假设分析。

| 实现 | 当前预测 | 历史 CUPTI | 相对误差 | 最佳 II |
|---|---:|---:|---:|---:|
| 仓库 examples/kernels/gemm.py | 2615.295 µs | 2063.353 µs | +26.75% | 626.970 ns |
| TileOps GemmKernel，FP16 NT | 2417.244 µs | 2416.447 µs | +0.033% | 579.996 ns |

TileOps 对照从 Python builder 重新取得 TIR 并走正式模型入口。TIR SHA256 为 `942ed47f4712589fdf8e26c50909482b8abf2755eec11750ffcbb86037bd6371`，与冻结测例 `137d960a69ab53c9` 一致。禁止 JITImpl.compile；没有读取 CUDA 或二进制作为模型输入。

历史 CUPTI 并非本次同会话重新测量，不能把不同测量时段的差异视为受控性能实验。本次可直接确认的是当前模型输入及模型输出的差异。

## 结构与成本

示例使用高层 T.Pipelined/T.copy/T.gemm；TileOps 在源码中显式表达 producer/consumer、TMA、WGMMA 及同步。两者主计算均为 A load、B load、MMA，128 次 K 迭代；输入 buffer 的模型容量均为 3。TileOps 另有控制节点。

示例具有 A→MMA、B→MMA 数据依赖，没有额外 A→B 或 B→A 数据依赖；还具有 MMA 跨轮自依赖。不能据此宣称两份完整依赖图完全等价。

| 输入成本 | 示例 | TileOps FP16 NT |
|---|---:|---:|
| A load completion | 188.351 ns | 188.351 ns |
| A DDR service | 10.030 ns | 0（没有 DDR ResourceUse） |
| A L2 service | 37.762 ns | 21.524 ns |
| B DDR service / completion | 262.218 ns | 264.023 ns |
| B L2 service | 215.244 ns | 215.244 ns |
| MMA tensor service / completion | 331.534 ns | 331.534 ns |
| MMA SMEM service | 176.400 ns | 176.400 ns |

以上服务需求的 offset 均为零。示例最优排队顺序中，B 先占用 DDR，A 因其非零 DDR 需求，要到约 262.218 ns 才能开始；TileOps 的 A 不占用 DDR，可以在 B 的 L2 服务结束、约 215.244 ns 开始。这不是两次加载之间新增了数据依赖，而是资源服务组合产生了等待。

## 隔离实验

将冻结示例 DAG 重建为官方 TileSight PeriodicDAG，保持其他输入不变，分别改变一项：

| 诊断变体 | 最佳 II | 最差 II |
|---|---:|---:|
| 不修改 | 626.970 ns | 626.970 ns |
| 仅移除 A 的 DDR ResourceUse，保留 A completion 和其他 service | 579.996 ns | 626.970 ns |
| 仅移除 MMA 跨轮自依赖 | 626.970 ns | 626.970 ns |

三个搜索均完成。不修改时复现冻结 II；移除 A 的 DDR 后最佳 II 与 TileOps 几乎一致（约 10^-6 ns 数值差）。因此这一项足以解释两份模型的最佳 II 差异，不能归因于转置本身或 MMA 自依赖。

这不是修复建议：不能为了降低预测时间强行删除 DDR 需求。仍需追查为什么两份源程序得到不同的 A 复用/流量成本，以及将层级服务投影成相同开始偏移的方式是否符合预期。两者完整 kernel 的时间差异还涉及有限循环与边界组合；本实验没有重算修改后的完整 grid 时间，也没有解释示例相对 CUPTI 的全部误差。

## 证据与复现

- 诊断工具：`tools/probe_gemm_periodic_difference.py`。
- 本地原始证据：`artifacts/wgmma-residency-policy-20260911/gemm-dag-difference/`（TIR、正式 profile）。
- 隔离实验：`artifacts/wgmma-residency-policy-20260911/gemm-dag-difference-replay/comparison.json`。
- 183 工作目录：`/home/ang.gao/wgmma-residency-policy-20260911-90WFaw`。
- TileOps：95ba6cae78856ec2f610535fde3d44df198d39e8；TileSight：48e4158459bee5df830ae4ab7dda541edaa3dc4d。

第一次脚本已完成计算和原始 profile 保存，但汇总中的 mappingproxy 不能直接 JSON 编码。诊断脚本改为显式 dict，并通过 `--reuse-profile gemm-dag-difference --output gemm-dag-difference-replay` 复用原始结果，仅重放三个小 DAG；没有重复运行正式 profile。

## 继续追查：访问编号进入缓存抽样，造成同义输入结果不同

用户指出上述消融还不是根因。继续通过 `tools/probe_gemm_cache_inputs.py` 截获正式 memory binder 的 CacheProblem，得到更直接的证据：

1. 两份问题都成功走 regular contraction projection。
2. 两份 CacheProblem 除访问名字外完全相同。诊断中将示例的三个访问名字替换成 TileOps 名字，再对两个完整 dataclass 的 asdict 结果作精确相等断言，通过。
3. A 名字分别为 `access_0001_read` 和 `access_0005_read`；不同来自语义访问编号，不代表不同的访存需求。
4. 我们固定设置 `sample_budget=512`。官方 `cache/legacy_volume.py::_sampling_plan` 用 `sha256(seed + access.name) % period` 选择抽样起点；`tile_reuse_distance.py` 复用该方法。
5. 只更换名字，不改变缓存语义，示例的缓存输出就完全切换为 TileOps 结果；关闭抽样，两者输出一致。

| 对照 | 两个 load 的聚合 L1.5 hit rate | 聚合 DDR miss rate |
|---|---:|---:|
| 示例，原编号，512 点预算 | 41.2281% | 23.7921% |
| TileOps，原编号，512 点预算 | 45.0000% | 23.0733% |
| 示例，仅换成 TileOps 编号 | 45.0000% | 23.0733% |
| 示例，不抽样 | 43.1885% | 25.3877% |
| TileOps，不抽样 | 43.1885% | 25.3877% |

其中 A 的 DDR miss rate 在 TileOps 名字的抽样下为 0，不抽样时为 2.2940%。因此此前准确的 TileOps 结果不能用来证明其缓存抽样正确。抽样误差造成有/无 DDR resource 的差别，又经相同起点的多资源排队放大为 II 差别。

已确认的根因是缓存抽样对审计编号敏感，以及这种差别会影响正式 DAG 的排队约束；不是转置改变计算量，也没有证据将其归咎于 T.Pipelined 未识别。它解释两份模型的缓存与最佳 II 差别，但不解释所有模型对 CUPTI 的偏差。

候选处理方式（未实施）：在这个规模上先使用官方不抽样模式验证输入稳定性；若后续保留抽样，需要语义无关重编号不改变结果的规则和收敛验证，不能挑一个更接近 CUPTI 的编号或强设 A DDR 为零。不抽样只消除抽样误差，不表示缓存模型就是实测真值。

证据目录：`artifacts/wgmma-residency-policy-20260911/gemm-cache-name-control/`，含两份原始 CacheProblem、绑定、缓存输出和 `counterfactuals.json`。本段实验没有改变正式产品路径。

## 官方 API 独立最小复现：抽样确实漏掉了未命中事件

工具 `tools/reproduce_tilesight_cache_sampling.py` 仅导入官方 TileSight，读取已经捕获的 CacheProblem，不调用 TileLang 或 adapter 的构图/成本代码。

官方抽样使用 `index % period == offset`：总预算 512 分配给 A/B/C 三个访问记录，A 每 24 次访问取一个样本，起点由 `sha256("0:" + access.name)` 确定。对于示例 A，起点为 3；对于 TileOps A，起点为 19。

| A 的访问名称 | 抽样序号开头（从 0 起） | 实际 A 样本数 | 样本中非零 DDR 未命中概率事件数 | A 的 DDR miss rate |
|---|---|---:|---:|---:|
| access_0001_read | 3, 27, 51, 75, … | 171 | 3 | 1.7530% |
| access_0005_read | 19, 43, 67, 91, … | 170 | 0 | 0% |
| 不抽样，任一名字 | 0, 1, 2, 3, … | 4096 | 94 | 2.2940% |

诊断用 Python 调用跟踪读取官方不抽样执行中的每个 A 请求的距离及模型命中概率，不修改官方实现。再按官方抽样序号从这份完整序列选取样本，重算平均值，与直接调用官方抽样模型的结果完全吻合（绝对容差 1e-12）。因此没有证据指向抽样路径的距离查询实现错误；已确认的是样本选择产生的估计偏差。

预算增加也不保证当前等间隔抽样单调接近完整结果：

| 总预算 | 示例名字：A DDR miss rate | TileOps 名字：A DDR miss rate |
|---|---:|---:|
| 512 | 1.7530% | 0% |
| 1024 | 1.7530% | 0.8798% |
| 2048 | 1.1703% | 3.8059% |
| 不抽样 | 2.2940% | 2.2940% |

准确表述：名称参与每个访问流的随机种子本身并不必然构成算法错误；当前接入的问题是固定稀疏抽样、没有检查估计稳定性，并把“样本没有未命中”产生的零值直接作为 DAG 中不存在 DDR 服务的依据。稀疏未命中事件和确定性等间隔抽样可能产生严重偏差。这里的完整序列与命中率仍是 TileSight 模型输出，不是 GPU 真值，也不表示模拟了全部 128 轮 K 的真实缓存轨迹。

独立输出：`artifacts/wgmma-residency-policy-20260911/cache-sampling-independent.json`，含 4096 个 A 请求的模型概率、八个对照及抽样参数。没有修改正式配置或重新测量 CUPTI。

## 用户批准的不抽样端到端对照

随后用户要求试用不抽样。实验分支唯一新增的产品改动为 `backends/tilesight_h200/memory_costs.py` 中 `sample_budget=512` 改为 `None`；官方 TileSight 源码、成本公式和其余模型配置不变。

`tools/recheck_gemm_unsampled.py` 重建两份 FP16 NT、8192³、128×128×64、3-stage TIR，调用正式 `profile_source_primfunc`。禁止 JIT 编译，禁用 GPU 可见性；两例均 complete，并确认正式 memory binder 的四次缓存调用全部不抽样。

| 实现 | 原抽样预测 | 不抽样预测 | 历史 CUPTI | 不抽样相对误差 |
|---|---:|---:|---:|---:|
| 仓库 GEMM 示例 | 2615.295 µs | 2677.401 µs | 2063.353 µs | +29.76% |
| TileOps FP16 NT | 2417.244 µs | 2671.756 µs | 2416.447 µs | +10.57% |

两者不抽样后的最佳/最差 II 均约 642.132 ns，相差约 10^-6 ns；两者仍按显式 WGMMA 假设传入 1 CTA/SM。取消抽样消除了名称导致的命中率和 II 差异，没有使预测更接近历史实测。因此之前 TileOps 的极小误差并不能代表这条估计链路已准确；剩余差异必须继续分析，不能恢复抽样以保留好看的结果。

验证与限制：

- 两例 TIR SHA 与冻结输入一致；循环内 phase ID、依赖、token buffer、迭代次数和 stages 全部相等。
- source assessment 除 bundle digest 外相等。完整 bundle digest 在重放中变化（示例两次同配置重放也变化）；尚未追查来源，保留为独立问题，不声称整个语义包逐字相等。
- 正式产物：`artifacts/wgmma-residency-policy-20260911/gemm-unsampled-v3/`，含两份 profile、cache evidence 和 summary；同级保存执行日志。
- 首次脚本完成示例计算后，cache evidence 中冻结 Mapping 的 JSON 保存失败；改用现有 canonical_json。第二次保留完整 profile 后在 bundle digest 比较中停止；第三次显式记录摘要差异并逐项检查循环结构，完成两例。中间产物保留，未用其声称通过全部一致性检查。
- 运行 `test_source_pipeline_cost_entry.py` 和 `test_cache_projection_contracts.py`：30 passed、2 failed。两个失败位于旧完整入口的 `native.full_kernel`/可选编译合同；以旧预算 512 重跑同一组测试，仍为同样的 30 passed、2 failed。未修复这两个既有失败，也未声称全套回归通过。基线日志：`cache-test-baseline-full.log`。
- 本次没有新增 CUPTI 测量，表中实测值复用对应冻结测例的历史数据；没有进行全仓性能回归。
