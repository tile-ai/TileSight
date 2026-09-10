# 工作量计数修正：实施与验证报告

日期：2026-09-10。状态：设计审阅、实施、代码复审和本轮验证完成；尚未 commit/push。

## 1. 结论与范围

本轮修正了工作量、缓存输入和官方操作成本之间的重复计数与遗漏。没有调整 TileSight H200 的
吞吐、带宽、0.9 利用率或完成时间常数，没有增加 kernel 类别路由，也没有读取 CUDA/PTX/SASS/二进制。

过程按[方案 v0.2](../source-work-count-correction-plan-cn.md)执行，先取得
[独立设计审阅通过](source-work-count-design-review-20260910-cn.md)，再实施并取得
[独立代码审阅通过](source-work-count-code-review-20260910-cn.md)。代码审阅提出的两项问题均已修复。

12 个选定测例的最终模型重算均返回完整结果，另检查了非方形 GEMM 和 16K Attention。
GEMM、Attention/GQA、ReLU、Reduce 对照的预测时间未退化；若干重复计数导致的数量级错误已经消除。
这不是全仓重新验收，也不表示预测误差已全部达到 10%：TopK、Engram、Delta FP16 等仍有明显差距。

## 2. 修改内容与边界

| 位置 | 本轮职责与改动 | 不负责什么 |
| --- | --- | --- |
| `semantic_extractor.py` | 用 TVM Var 身份建立表达式到循环轴事实编号的绑定，按词法作用域保存与恢复 | 不按变量显示名称识别线程，不读取 lowering 产物 |
| `semantic_values.py` | 已有统一索引增加 `bound_axis_ids()`，沿表达式和定义引用查询轴身份 | 不创建第二张变量表 |
| `lowering/work.py` | 在操作固有数量外补计 Work 拥有的祖先循环；同步更新 FLOPs、bytes、逐访问数量和证据 | 不把固有 shape 改大来伪装重复，不重复计入已由周期/外层区域拥有的次数 |
| `lowering/cache.py` | 增加 `CachePhaseAccessWork` 与可选请求字段 `phase_access_work`，校验 access/operation/phase 归属并纳入摘要 | 不计算成本；旧独立 cache 请求仍保留兼容能力 |
| `backends/tilesight_h200/memory_costs.py` | 正式入口总是传解释器给出的逐访问字节数和次数归属记录；校验访问条数与 kind/scope/dtype | 不用 buffer 名称聚合后猜测分摊 |
| `lowering/cache_projection.py` | 使用已解释数量；不能从循环域重建缺失数量；缓存遍历也服从次数归属 | 不精确模拟有限循环的完整地址序列 |
| `backends/tilesight_h200/operation_costs.py` | typed 操作按重复数累加官方 count/FLOPs/service；实际 Timing 使用该结果 | 不调整官方成本参数；pointwise 直方图不再次乘次数 |

正式数据流为：

```text
Python/TIR → 语义树、统一变量/轴索引、执行区域
           → 操作固有 workload × 尚未计入的 Work 执行次数
             ├→ 逐访问 bytes + 次数归属 → 官方缓存/带宽成本
             └→ 官方计算操作 + 明确重复数 → 官方计算成本
           → 实际 Phase Timing → TileSight DAG/有限区域 → kernel 时间
```

对于 cache，正规矩阵访问几何若不能与传入 Work 数量一致，尝试通用投影，而不是覆盖 Work。
通用投影缺失数量时返回不完整；正式后端原有 streaming 后备路径仍消费同一份 Work footprint。
有限循环地址推进仍有近似，已写入假设；cache 原始汇总流量不能无条件当作完整 kernel 流量。

## 3. 从真实测例核对数量

| 核对对象 | 修正后的含义 |
| --- | --- |
| Delta FP32 的 k/q 标量读取 | 单次各 4 bytes，而不是各 256；state 单行 256 bytes，而不是 16384；外层 64 次仍由有限循环表达 |
| Delta FP16 的复制 | `op0003`、`op0013` 的对应 global/shared payload 为 8192 bytes，即 2048×4；Work 内重复不再漏掉 |
| GEMV collective copy | tile 复制保持 4096 bytes，不因为物理线程域再乘一次 |
| GEMV 线程标量 shared 读取 | 16×32×8 = 4096 bytes，不再只计 16 bytes |
| GEMV 线程归约 | 固有 shape=32，每组 31 次合并；8 个独立组共 248，而不是再次乘归约轴 |
| Work 内重复的 MMA | 固有矩阵形状不变，官方 workload service 乘 16；合同测试同时检查实际 binding 数量与 service |
| 已折叠次数的 cache 请求 | 256 bytes 已含 k=64 时，cache inner_iterations=1，不再展开 64 次 |

线程归约与 cache 遍历重复是代码审阅发现并要求补正的两项问题。最终结果采用补正后的重算，
没有把第一轮 GEMV 的中间结果当作最终值。线程归约的 combine/finalize 等计数字段也一起更新。

## 4. 代表测例结果

下表单位为 µs；误差为 `(修改后模型 / 冻结 CUPTI - 1) × 100%`，负数表示低估。
本轮不重新采 CUPTI，实测值来自既有全仓扫描。模型修改前后的 PrimFunc 摘要逐项核对相同。
完整构造参数、kernel 配置、case ID 和摘要见[逐测例 CSV](../manifests/source-work-count-comparison-20260910.csv)
及 [JSON](../manifests/source-work-count-comparison-20260910.json)。

| 测例 | 修改前 | 修改后 | 冻结 CUPTI | 修改后误差 |
| --- | ---: | ---: | ---: | ---: |
| GroupConv1d，64 组、窗口 31 | 17.200 | 0.572 | 2.720 | -78.97% |
| Delta decode，B8192/H4/D64，FP16 | 207.850 | 597.396 | 1297.991 | -53.98% |
| Engram，B8192 | 199345.095 | 416.010 | 1298.791 | -67.97% |
| TopK，序列 8192、topk=32 | 3.736 | 541.911 | 4878.124 | -88.89% |
| Reduce，128×8192 | 1.369 | 1.369 | 无有效值 | 不比较 |
| ReLU，67108864 元素 | 75.164 | 75.164 | 65.440 | +14.86% |
| AdaptiveMaxPool2d，C128，55×57→7×7 | 117.583 | 1.725 | 4.896 | -64.77% |
| GEMM，8192³，BF16 | 2417.244 | 2417.244 | 2414.783 | +0.10% |
| GQA，B1/H8/Hkv4/S8192/D64 | 563.405 | 563.405 | 407.405 | +38.29% |
| GEMV，8192×8192 | 36.642 | 42.805 | 55.536 | -22.92% |
| Delta decode，FP32 | 9847.979 | 1160.736 | 1400.407 | -17.11% |
| MaxPool2d，窗口 3×3 | 94.220 | 13.119 | 17.392 | -24.57% |

补充公开入口对照：

- FP16 GEMM 16384×4096×8192：模型仍为 2417.244 µs，既有 CUPTI 2414.159 µs。
- MHA B1/H16/S16384/D64：模型仍为 3385.087 µs，既有 CUPTI 3355.848 µs；
  原调度范围 3385.087–4170.697 µs 同样保留。

这两项基线来自[此前变量表验证结果](../manifests/large-kernel-variable-table-cupti-20260909.json)。
表中 Reduce 的无有效 CUPTI 没有被转换成 0 或误差达标。

## 5. 怎样验证，而不是重复全仓扫描

先通过已有 Op→kernel 桥接器捕获代表测例，使用正式 Python/TIR 分析入口导出语义包、实际官方
成本绑定与模型结果。审阅修正后，从这些语义包重新调用正式 `schedule_source_dag`、
`build_execution_region_plan` 和 `model_source_native_latency`，不另建一套公式。
最终源码摘要与重算 manifest 完全一致。历史包缺少新轴身份时，需要重新提取，不能按名称补猜。

新增工具在 `tools/`：

- `check_source_work_counts.py`：通过已有导出/桥接入口逐测例捕获，保存参数、命令、环境、源码摘要和结果。
- `replay_source_count_reference.py`：从正式编码的语义包重算模型，不运行目标 kernel、不采 CUPTI。
- `summarize_source_count_correction.py`：核对 PrimFunc、完整状态和控制组不变，连接冻结实测表；
  导出[实际提交的阶段 Timing](../manifests/source-work-count-phase-timings-20260910.csv)。

环境：183 的 H200 GPU 1，132 SM；记录的 SM/显存频率为 1500/3201 MHz。
GPU UUID：`GPU-3a3112ff-837c-3b87-38d1-cb203d656589`。
TileOps：`95ba6cae78856ec2f610535fde3d44df198d39e8`；
TileSight：`48e4158459bee5df830ae4ab7dda541edaa3dc4d`。
新目录隔离部署，未覆盖原扫描环境，也未改变频率或重新进行全仓实测。

## 6. 测试与打包

| 检查 | 结果与限制 |
| --- | --- |
| 最终本地相关测试，含工作量、变量表、cache、官方接口和报告 | 72 passed、36 skipped、9 subtests passed；跳过主要因为本地缺 TileLang/固定官方 checkout，不能视为通过 |
| 183 新增工作量合同测试 | 9 passed，含官方 MMA 成本绑定，不再跳过本地缺依赖的项 |
| 独立审阅者复跑新增测试 | 8 passed、1 skipped；另手工复核两个审阅修正 |
| wheel 构建、全新环境隔离安装 | 通过；包从 site-packages 导入，正式 source CLI `--help` 正常 |
| wheel 与最终源码一致性 | 包内 157 个 Python 文件逐字节匹配当前源码；最终模型重算的源码摘要也匹配 |

远端扩大到旧测试时仍有三项失败，已在本轮修改前的原部署中复现，未改 expected 来消除：

1. Attention pointwise 的 `proved_broadcast` 断言。
2. Attention `op0101` 手工公式子测试，98304 与 65792 不同。
3. optional compilation 不可用时旧 formal-profile 路径的观察回调断言。

因此本报告不宣称全仓测试全部通过。部署初次缺少历史文档 fixture 的错误通过补齐该文件解决，
没有用修改产品逻辑绕过。三个既有失败保留在后续测试维护清单中。

## 7. 可追溯产物

| 文件 | 内容 | SHA256 |
| --- | --- | --- |
| [最终重算归档](../manifests/source-work-count-reviewed-replay-20260910.tar.gz) | 审阅修正后的 12 例模型结果、源码摘要及两项补充对照 | `9da259549c9bd594cd6cc6441f885416d6d02b6a3400c1dda684494fb9c9fa6d` |
| [初次捕获归档](../manifests/source-work-count-initial-capture-20260910.tar.gz) | 原始语义包、环境、公开入口记录；其中中间 latency 被最终重算取代 | `814561dc0f8369a0e73ba3003ca8b0729f6ddf0fb4f1f2a0661b45927ad2aea0` |
| 本地 `artifacts/source-count-correction-20260910/before-src-tests.tar.gz` | 实施前精确 src/tests 基线，用于区分既有未提交修改 | `c14defb7cc017072bad56247d56d8a42c62b82788c7452b7345ba81f8688e30c` |
| 本地 `artifacts/source-count-correction-20260910/dist/tilesight_for_tilelang-0.3.0-py3-none-any.whl` | 已隔离安装验证的 wheel，不作为源码文件提交 | `4abdb489edbce0ab7f772ee777ffd002fda591fe794cc1cc1102499695ad3329` |

比较基准为实施前精确工作树，不是仅看 HEAD 的差异。实施没有撤销此前报告、CLI、变量表等未提交工作。

## 8. 尚未解决的问题

- TopK 的可变状态与轮次、互斥分支、剩余零成本阶段需要单独核对。本轮增加次数后仍大幅低估，
  不能把“所有调用都有语义”当成全部控制与成本均已正确。
- Engram、Delta FP16 的间接地址、有限循环缓存复用、计算/访存组合仍需进一步归因；表中的差距不是已证明单一根因。
- GroupConv、AdaptivePool 等总耗时只有数微秒，删除虚增 workload 后，原先被遮住的完成时间与调度问题更加明显。
  本轮未调固定开销来补偿。
- GQA 的现有流水组合和 38.29% 偏差原样保留；ReLU 的 +14.86% 也未通过修改带宽利用率来对齐。
- 复杂线程谓词使用明确记录的全活跃上界；有限循环地址变化不是精确缓存模拟。
- 三项既有测试失败需另行整理，不能据本轮通过推断所有历史路径都正确。

下一轮应从这些已记录问题中选定独立主题，先设计后修改；不在本次计数修正内继续无限加固或调参。
