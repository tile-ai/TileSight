# H200 admission 与 TileSight body 可加性验证（P3 v2）

日期：2026-09-04
状态：**FAIL，保留证据并进入系统归因；未修改任何产品参数。**

## 1. 本轮回答的问题

P1 已经在独立确认集上验证了 H200 device admission surface。本轮只验证：对于语义与正式 Work calibration 一致的非零 workload，下面的组合能否重建 CUPTI 记录的 GPU kernel activity：

```text
A = admission_v2(grid, threads, resident_ctas_per_sm)
B = TileSight model_native 计算的完整 grid body
N = CUPTI 测得的 nonzero kernel activity

prediction = A + B
```

同时，每个 nonzero kernel 都有完全相同 launch topology 的 zero-work 对照 `Z`，用来区分 admission surface 误差与 body/additivity 误差：

```text
paired body observation = N - Z
paired residual         = N - Z - B
product residual        = N - A - B
```

本轮不是新的 calibration，也不是完整 TileOps kernel 验收。204 个非零点全部是预先冻结、未参与拟合的 validation cases。

## 2. 冻结的实验合同

- 设备：三张 H200；GPU UUID、设备名、每次采样的时钟状态均保存在原始证据中。
- 时钟：SM 1500 MHz，显存 3201 MHz。
- 计时：CUPTI kernel activity；未使用 CUDA Event，也不包含 Python、CPU 或 host dispatch 时间。
- workload：每 CTA 由全部语义线程以 lane-major 连续地址写出 2、16 或 64 KiB。
- 物理域：17 组 `(resident_ctas_per_sm, threads_per_cta)`。
- grid 位置：约三分之一 wave、恰好一 wave、恰好三 wave、三又三分之二 wave。
- 总数：`17 × 4 × 3 = 204` 个独立 zero/nonzero pair。
- 每个 pair：5 次 warmup，随后 20 次 counterbalanced CUPTI 测量。
- SASS gate：zero kernel 无数据访存；nonzero kernel 只有声明的 global store，没有未声明的 load、TMA 或 atomic。
- body owner：正式 `TileLangWorkloadCostOracle -> TileSight model_native`。
- admission owner：已独立确认的 `h200-admission-capacity-wave/v2`。
- 精度 gate：每个点、每个物理域、每个 payload 的最大绝对相对误差都必须不超过 25%。
- 系统偏差 gate：整体和每个 payload 的 paired/product median signed-error bootstrap 95% CI 必须完整落入 ±12.5%。

冻结身份：

| 对象 | 身份 |
|---|---|
| P3 inventory digest | `2897806d2c3e438120ad3d6c7db9e096c7f1b6388304dbc06289f89b140f6074` |
| P3 analysis digest | `b1145c3ac497d5b9306ce731475a28f3082e8deb353e9e54627afe9b3e4e57ea` |
| TileSight revision | `c8be8db3e0230cb739effeae01fc65a5fd981561` |
| Work profile | `h200-sm90a-1500mhz-work-v1` |
| Work profile digest | `60c104a0f6ec0fd4dda28c13d41c484f3ffdfdb87f38ba61598e1ec899c2d8ef` |
| Adapter source-tree digest | `8d58ffd70cf05f7da62e74b1d6bf0f901af9138371233a611604bfdbda244ef6` |

完整逐点结果见 [正式 JSON 产物](../manifests/h200-admission-additivity-v2-20260904.json)。约 243 MiB 原始 CUPTI、GPU 状态、编译和 SASS 证据保存在本地隔离证据目录，不进入 Git。

## 3. Gate 结果

| Gate | 结果 |
|---|---|
| 204/204 pair 完整、可比较且均由正式模型给出 body | PASS |
| 正式 backend/provenance 与冻结 digest 一致 | PASS |
| 10,000 次冻结 bootstrap | PASS |
| timing owners 互斥 | PASS |
| 所有 bias CI 完整落入 ±12.5% | PASS |
| 每个点误差不超过 25% | **FAIL：44/204 失败** |
| 每个物理域的最大误差不超过 25% | **FAIL** |
| 每个 payload 的最大误差不超过 25% | **FAIL** |
| 总体验收 | **FAIL** |

总体统计：

| 指标 | 数值 |
|---|---:|
| pair 数 | 204 |
| 中位绝对相对误差 | 11.741% |
| P90 绝对相对误差 | 49.003% |
| 最大绝对相对误差 | 98.131% |
| 超过 25% | 44 |

系统偏差通过了预设的 practical-equivalence gate，但不是零偏差：

| 统计对象 | paired median signed-error 95% CI | product median signed-error 95% CI |
|---|---:|---:|
| 全部 204 点 | [-7.625%, -6.916%] | [-7.716%, -7.050%] |
| 2 KiB | [-9.196%, -8.098%] | [-8.800%, -8.266%] |
| 16 KiB | [-3.180%, -1.604%] | [-3.220%, -1.755%] |
| 64 KiB | [-8.524%, -7.498%] | [-8.611%, -7.574%] |

所有区间都严格为负且不包含 0，说明 `A+B` 存在约 7% 的系统低估；只是该偏差仍完整落在预先冻结的 ±12.5% practical-equivalence 区间内。同时，它不能覆盖若干物理域。系统偏差 gate 通过不能替代逐点产品精度合同。

## 4. 失败分布

### 4.1 按 payload

| 每 CTA payload | 失败数 / 68 | 中位绝对误差 | 最大误差 |
|---|---:|---:|---:|
| 2 KiB | 20 / 68 | 17.791% | 84.058% |
| 16 KiB | 12 / 68 | 11.649% | 95.450% |
| 64 KiB | 12 / 68 | 8.113% | 98.131% |

### 4.2 按物理域

| 物理域 | 失败数 / 12 | 中位绝对误差 | 最大误差 | 主要方向 |
|---|---:|---:|---:|---|
| residency 1, threads 8 | 12 / 12 | 95.223% | 98.131% | 严重低估 |
| residency 1, threads 128 | 12 / 12 | 47.342% | 75.350% | 低估 |
| residency 1, threads 256 | 6 / 12 | 25.261% | 61.680% | 低估 |
| residency 3, threads 128 | 3 / 12 | 17.470% | 51.882% | 三分之一 wave 低估 |
| residency 7, threads 128 | 1 / 12 | 7.930% | 25.279% | 2 KiB 高估 |
| residency 8, threads 256 | 2 / 12 | 8.074% | 31.478% | 2 KiB 高估 |
| residency 10, threads 128 | 2 / 12 | 9.661% | 38.798% | 2 KiB 高估 |
| residency 12, threads 128 | 2 / 12 | 11.260% | 42.767% | 2 KiB 高估 |
| residency 16, threads 128 | 2 / 12 | 12.393% | 49.631% | 2 KiB 高估 |
| residency 32, threads 32 | 2 / 12 | 8.454% | 49.061% | 2 KiB 高估 |

其余 7 个物理域的 84 个点全部在 25% 以内。44 个失败中，33 个是低估，11 个是高估。

### 4.3 GPU 与 payload 的混杂

本轮三个 capture partition 分别运行在三张 H200 上，而每个 partition 恰好只包含一种 payload。因此：

```text
一张 GPU：16 KiB 的全部 68 点
一张 GPU： 2 KiB 的全部 68 点
一张 GPU：64 KiB 的全部 68 点
```

所以“11 个高估全部属于 2 KiB”是原始结果支持的描述事实，但 2 KiB 与其中一张 GPU 的个体身份完全重合。本轮不能把 payload effect 与 GPU-to-GPU effect 分离。下一轮 calibration/holdout 必须让每张 GPU 都覆盖多个 payload，或在同一张 GPU 上完成用于比较的完整 payload crossover；在此之前，“高并发短传输导致高估”只是一项待验证假设。

## 5. 系统归因

### 5.1 低并发域：body 模型遗漏线程、发射或并发敏感代价

33 个低估点全部位于有效 CTA 并行度很低的配置：residency 1 的全部失败，以及 residency 3、但 grid 只有一个 CTA/SM 的三分之一 wave。

最明确的反例是 `residency=1, threads=8`。模型只根据总字节数和 4.2 TB/s 带宽计算 body；真实 kernel 中每个线程必须循环发出大量 scalar/vector stores。即使 payload 增大，线程数仍只有 8，无法形成模型假定的整机带宽服务：

| payload | TileSight body B | CUPTI paired body N-Z | `(N-Z)/B` |
|---|---:|---:|---:|
| 2 KiB/CTA | 0.021–0.236 µs（随 grid） | 2.416–9.696 µs | 约 38–113× |
| 16 KiB/CTA | 0.172–1.888 µs | 18.592–74.367 µs | 约 36–108× |
| 64 KiB/CTA | 0.687–7.552 µs | 74.080–295.616 µs | 约 36–108× |

P1 admission surface 已在独立确认集通过，而本轮 paired observation `N-Z` 与 body `B` 在低并发域相差显著。33 个低估失败中 `|A-Z|/N` 最大只有 1.36%，11 个高估失败中最大只有 0.65%，并且 product 与 paired error 的方向完全一致。因此证据足以把主要问题定位到 body/additivity 一侧，也足以否定“`semantic_threads` 不影响这项 transfer cost”的声明。但本轮不能唯一判断缺项究竟是 dependency completion、每线程 store issue/loop、低并发下的有效 resource service，还是它们共同作用。下一轮至少需要把以下两类量分开测量：

```text
completion latency
  ← participating threads
  ← requests per thread
  ← vector width / transaction formation
  ← dependency or issue loop

resource service
  ← transferred bytes
  ← memory path and sustainable aggregate service rate
```

这不是重新拟合 admission 的依据，也不能把缺失代价塞回 admission owner。

### 5.2 高并发 2 KiB 分区：简单线性带宽服务出现高估，但原因尚未识别

11 个高估失败全部位于 2 KiB/CTA 分区，并且出现在较高 residency、恰好三 wave或三又三分之二 wave的位置。此时模型 body 大于 paired observation `N-Z`。但该分区只在一张 GPU 上采集，因此“短 payload、高并发”与 GPU 个体效应尚未分离。

如果 crossover 复现实验仍得到同样结果，才说明短传输不能无条件按“总逻辑字节全部经 4.2 TB/s HBM 服务，再按 wave 线性累计”解释。届时需要区分：

- 写请求主要在更靠近 SM 的层级被接受，CUPTI kernel completion 不等于数据最终落入 HBM；
- 多 CTA 的短 store completion 可以形成比当前 grid composition 更强的流水重叠；
- 当前 phase-local `service = bytes × active_sms / bandwidth` 与 TileSight grid 调度的组合存在重复串行化。

GPU 个体差异以及上述三种机制都是下一轮独立 microbenchmark 要区分的候选解释，不在本轮用 11 个 validation points 拟合修正值。

### 5.3 为什么不能只修 Oracle 的最终输出

失败方向同时包含：

- 低线程、低并发时最多约 98% 的低估；
- 高并发、短 payload 时最多约 50% 的高估。

一条按 payload、kernel 名或最终误差拟合的 residual 会掩盖两个相反机制，也会破坏 TileSight DAG 的资源重叠语义。修复边界应位于 Work facts、calibration 与 grid composition 之间，而不是最终报告层。

## 6. Microbenchmark 为什么是独立技术难点

项目需要的不是“测一个小 kernel 有多快”，而是得到能跨 kernel 组合和迁移的 Phase 基础代价。其核心是三个建模问题：

1. **代价分解**：同一个 workload 要同时给出 dependency 使用的 completion latency 和资源互斥使用的 service demand。CUPTI zero/nonzero 配对及 admission 剥离只能先得到总 body observation，是进一步分解的必要测量手段；它本身不能区分 completion、issue 与低并发 service。
2. **可迁移参数空间**：需要识别 threads、vector width、requests/thread、residency、dependency chain 等真正影响代价的维度，并决定哪些进入 calibration key、哪些允许公式缩放、哪些不能外推。
3. **内存层级语义**：需要区分 TMA、普通 LD/ST、shared、L2 与 HBM，并说明 kernel completion、请求被某层接受和最终数据落入 HBM 分别由哪个 cost 表达；不能把所有逻辑字节都解释成同一种带宽服务。

benchmark workload 与 Phase/Work 的对应关系属于 semantic tree 到 TileSight 的建图问题，不重复计入 microbenchmark 难点。calibration/holdout 隔离、版本绑定和证据追溯仍然是必须实施的工程防护，但也不把它们包装成建模问题。

因此，microbenchmark 是连接“Semantic Work”和“TileSight DAG scheduling”的一个核心技术难点，而不是测试阶段的附属脚本。

## 7. 下一步允许做什么

本轮失败后，禁止：

- 修改 P1 admission surface；
- 用这 204 个 validation points 拟合 calibration；
- 为 `r1.t8`、2 KiB 或具体 kernel 名增加旁路常数；
- 放宽 25% gate 或只报告整体中位数；
- 在最终 Oracle 输出上乘一条经验系数。

下一步应先冻结一套独立的 transfer calibration/holdout inventory，并分别验证：

1. **completion 实验**：固定总字节，扫描 participating threads、requests/thread、vector width 和 dependency chain；
2. **service 实验**：保证足够并行度，扫描 payload、CTA residency、grid wave 与不同 memory path；
3. **composition 实验**：验证 completion 和 service 如何映射成 TileSight phase 的 `latency` 与各资源 `service time`；
4. **独立 holdout**：通过后废弃本 P3 清单，冻结新 P3 清单并从头采集，最终仍以逐点、逐域、逐 payload 25% 为准。

在新 calibration 及其独立 holdout 通过前，不接入 `DeviceExecutionResidualBinding`，正式产品路径保持现状。
