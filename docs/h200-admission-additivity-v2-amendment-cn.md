# H200 admission 可加性验证 v2 修订

日期：2026-09-04

状态：独立设计初审 `CHANGES_REQUESTED` 后的 v0.2。本文只修订 P3 的验证工作负载和验收统计，
不修改 P1 已通过的 admission v2 公式，也不批准任何产品路径 owner。

## 1. 已经得到的事实

P1 v2 已经在锁频 H200 的独立确认集上通过。17 个物理分域、102 个未参与拟合的 zero-work 点全部
低于 25%，最大误差 11.978%。因此下面只讨论 admission 与非零 TileSight body 能否相加。

P3 v1 使用与 zero-work 严格配对的 `observable_store`：每个 CTA 只有 thread 0 写一个 `int32`。
adapter 把它临时表示成 4-byte `fragment -> global` transfer，并通过正式
`TileLangWorkloadCostOracle -> TileSight model_native` 调度。337 组配对的结果是：

| 数据 | 配对数 | 完整 activity 中位误差 | P90 | 最大误差 | 超过 25% |
|---|---:|---:|---:|---:|---:|
| 原训练清单 | 116 | 14.800% | 19.471% | 23.546% | 0 |
| 原留出清单 | 119 | 13.935% | 19.814% | 27.076% | 1 |
| 新独立确认清单 | 102 | 14.115% | 18.931% | 24.501% | 0 |

但是现有 transfer 模型给出的完整 grid body 只有 0.67–64.37 ns，而 CUPTI 中
`observable_store - zero_work` 的中位增量约 0.21 µs、最大约 1.24 µs。337/337 个 interaction
residual 的逐点 95% 区间都不包含 0。因此 P3 v1 的正式结论是 **FAIL**，不能据此冻结 owner。

正式失败产物见
[h200-admission-additivity-v1-20260904.json](manifests/h200-admission-additivity-v1-20260904.json)。

## 2. 失败说明了什么

### 2.1 控制 body 与被调用的 Work 模型语义不一致

`transfer.copy.fragment-global.v1` 表示由活跃线程共同完成、地址连续且可按合并 transaction 服务的
fragment-to-global workload。P3 v1 的 body 却是：

```text
if threadIdx.x == 0:
    output[blockIdx.x] = value
```

它只有一个活跃 lane，只写 4 byte，主要观察到的是单条 store 的可见完成、CTA 退休以及下一波 CTA
admission 之间的耦合，而不是 4.2 TB/s 的合并访存服务。把它标成普通 coalesced transfer 本身就是
错误的 Work 语义，不应该通过修改正式带宽参数来掩盖。

### 2.2 该极小 body 不是可独立相加的 phase 证明

相同物理波数下，单 store 增量会随强制 residency 的 dynamic shared-memory 配置明显变化。例如
residency=1 的长 grid 增量达到约 1.1–1.25 µs，而高 residency 域大多约 0.2–0.35 µs。这个变化远大于
4-byte data service，说明它包含了控制 kernel 特有的退休/调度 interaction。

因此，这批数据的用途是反例：它证明“任意极小可观察指令都能作为通用 phase additivity probe”不成立。
它不能用于：

- 拟合或修改通用 fragment-to-global calibration；
- 再造一个按 kernel、算子或控制 body 名称选择的 residual；
- 把 interaction 重新命名为 admission；
- 放宽 P1 admission 的独立确认结论。

### 2.3 原来的逐点置信区间 Gate 不符合预测精度合同

产品合同是每个受支持案例绝对相对误差不超过 25%。如果一个独立留出点误差为 10%，CUPTI 重复测量
又非常稳定，则它的逐点 residual 置信区间自然不会包含 0；这不等于它违反 ±25% 的预测合同。

所以“每一点的 95% 区间都包含 0”错误地把一个允许有限误差的预测模型，当成了要求逐点统计无偏的
精确物理恒等式。v2 仍保存每点 residual 区间，但不再用它代替精度 Gate。

## 3. P3 v2 的验证对象

新验证只回答下面的问题：

```text
对于语义与现有 Work calibration 完全一致的非零 workload，
TileSight scheduled body + 已独立确认的 admission surface
能否在未参与拟合的案例上重建 CUPTI kernel activity？
```

它不是新的产品 calibration，也不读取 134 个 TileOps kernel 时间。

### 3.1 三组独立的严格配对 body

每个 launch 配置和 payload 都顺序测量一个独立 pair：

1. `zero_semantic_work`：与 P1 相同，无 global/shared data service；
2. 对应的 `coalesced_store_<payload>`：每 CTA 分别写出 2、16 或 64 KiB。

三个非零 body 都由每个 CTA 的所有语义线程共同写出互不重叠、连续的 global 区域。2 KiB 是
`threads=512` 时每 lane 至少写一个 `int32` 的最小统一 payload；16 KiB 覆盖中间区；64 KiB 让 bandwidth
service 成为显著主体。这样可以区分 completion-dominated、混合和 service-dominated 区域，不能只靠
大传输掩盖短 body 的可加性问题。

两者必须具有完全相同的：

- grid、threads、cluster；
- dynamic shared memory 和经 CUDA occupancy API 验证的 residency；
- 编译器、架构、时钟、GPU 隔离和 CUPTI capture 合同。

输出值依赖 block/thread/loop index，防止编译器删除。store 地址必须使用下面冻结的 lane-major 公式，
不能使用会让相邻 lane 跨大步长访问的 thread-major 排列：

```text
elements_per_cta = payload_bytes / sizeof(int32)
linear           = i * threads_per_cta + threadIdx.x
if linear < elements_per_cta:
    out[launch_base_element
        + blockIdx.x * elements_per_cta
        + linear] = value(blockIdx.x, threadIdx.x, i)
```

`launch_base_element` 必须按至少 128 byte 对齐；CTA 区间、launch 区间和 allocation 区间均由 manifest
生成器用整数区间证明不相交。该公式让同一个 `i` 下相邻 lane 写相邻 `int32`，同时保留越界 predicate，
覆盖不能整除 `threads_per_cta` 的情形。

每个非零 body 的 5 次 warmup 与 20 次 capture 使用完全不重叠的输出区间；runner 必须保存 allocation
bytes、每次 launch 的 base offset 和不相交证明。最大域 `(residency=32, threads=32)` 的
`3+2/3 wave` grid 为 15,488；64 KiB/CTA 单次输出 1,015,021,568 byte，25 个不重叠 launch 共需
25,375,539,200 byte（约 23.633 GiB）。因此 P3 使用独立于产品扫描器 16 GiB 限额的 **32 GiB benchmark
output budget**。每个 case 启动前必须预计算所需字节并确认不超过 32 GiB，且 CUDA 查询的当时可用显存
至少为 `required_bytes + 16 GiB`；不满足时标记 `resource_exhausted`，不能缩小或复用地址来“做绿”。每个
case 结束后释放整块输出，禁止多个 case 的输出常驻。该预算只属于隔离的 H200 calibration runner，不能
提高产品入口的显存上限。每个结果必须记录计算出的 allocation bytes、32 GiB budget、分配前
`cudaMemGetInfo` 的 free/total bytes、实际 allocation bytes 和释放成功证据。不得循环复用同一地址，
也不得用 L2 flush 来替代地址不重叠。

### 3.2 SASS 与语义 Gate

`zero_semantic_work` 继续要求没有 LDG/STG/LDS/STS/TMA/atomic 数据指令。

三个 `coalesced_store` body 必须分别证明：

- 有 global store，且没有未声明的 global load/TMA/atomic；
- store 地址由 block、thread 和静态循环索引构成；
- 每 CTA 的逻辑写出量分别精确为 2,048、16,384、65,536 byte；
- 没有跨 CTA 地址重叠；
- 编译产物和源文件 digest 与每个结果绑定。

若编译器改写导致上述事实不能由生成器和 SASS gate 共同证明，该 case fail closed。
其中生成器负责对冻结公式、区间不相交和 128-byte 对齐作结构证明；SASS gate 负责证明目标 kernel 中
存在与 payload 相容的 global store，且不存在未声明的 load/TMA/atomic。SASS gate 不承担从机器码反推
完整高层索引公式的职责，但 source digest、binary digest 和 kernel symbol 必须把两类证据绑定为同一产物。

### 3.3 TileSight body

每个非零 body 固定映射为：

```text
Work(
    kind="transfer",
    bytes=<2048 | 16384 | 65536>,
    source_scope="fragment",
    target_scope="global",
    engine="copy",
    dtype="int32",
    semantic_threads=<threads_per_cta>,
    dependency_pattern="acyclic",
)
```

它必须由正式 `transfer.copy.fragment-global.v1` calibration 解析，并经 TileSight `model_native` 产生
完整 grid 的 `kernel_body_s`。调用时保持：

```text
kernel_launch_s = 0
host_dispatch_s = 0
small_tile adjustment = neutral
resident_ctas_per_sm = CUDA occupancy 实测值
```

禁止写一条旁路公式冒充 TileSight body。

在产生验证 CUPTI 时间前，manifest 还必须冻结实际消费的
`calibration_packs/h200-sm90a-1500mhz-work-v1/manifest.json` 的 profile ID、profile digest 和文件 SHA-256，
并冻结 `TileLangWorkloadCostOracle`。只冻结 component ID 不够，因为同一个 component 可以由不同版本的
cost pack 解析；任何 profile 身份变化都使整批 P3 v2 测量退役。

同理，manifest 必须冻结 `src/tilesight_for_tilelang` 中所有 Python 文件的确定性 source-tree SHA-256，
以及 `tilesight_for_tilelang.lowering.costs.TileLangWorkloadCostOracle` 的模块/类身份。analyzer 不仅检查
外部 TileSight checkout 的 revision 和 clean 状态，还要检查实际导入的 TileSight 与 adapter 关键模块
确实位于各自冻结的 source root，并重新计算 adapter source-tree digest。这样测量后修改同名 oracle 或
预先导入另一份 `tilesight`，都不能生成正式 PASS。

测量清单还必须在任何 P3 v2 CUPTI 时间产生前冻结三份直接影响结论的程序字节：CUDA control source、
capture runner 与 analysis program。runner 启动时重新核验前两者；analyzer 启动时重新核验三者。
GPU monitor 中的 `clock_valid` 只作为采集端判断结果，analyzer 必须从每个原始 `gpu_state` 样本重新核验
GPU UUID、设备名、1500 MHz SM 时钟和 3201 MHz 显存时钟，不能相信自报布尔值。

## 4. 测量清单与防泄漏

在任何新 CUPTI 时间产生前，冻结 manifest 和 digest。每个现有的 17 个
`(resident_ctas_per_sm, threads_per_cta)` 物理分域选择四个位置：

```text
约 1/3 capacity wave
exact 1 wave
exact 3 waves
3 + 2/3 waves
```

每个位置包含三个独立 pair，每个 payload 都有自己同 run 的 zero body，共
`17 × 4 × 3 × 2 = 408` 个 case、204 个 pair。zero 观测不得跨 payload pair、grid、GPU 或 run 复用。
若整数 grid 与既有值冲突不影响本实验，因为它不是 P1 留出集；但同一
`(domain, grid, payload, body)` 不得重复。

所有 204 个非零点都是 P3 的独立 validation，不用于修改 admission 或 transfer 参数。若失败，只能按第
6 节分类后回到相应模型重新设计；修改任何模型后，本清单立即退役，必须先冻结新清单再测量。

## 5. 修订后的 P3 Gate

每个案例报告：

```text
cupti_zero_s
cupti_nonzero_s
admission_surface_s
tilesight_scheduled_body_s
predicted_cupti_activity_s = admission_surface_s + tilesight_scheduled_body_s
signed_relative_error
absolute_relative_error
paired_interaction_residual_s
  = cupti_nonzero_s - cupti_zero_s - tilesight_scheduled_body_s
product_prediction_residual_s
  = cupti_nonzero_s - admission_surface_s - tilesight_scheduled_body_s
paired_interaction_residual_empirical_interval_s
product_prediction_residual_empirical_interval_s
```

每个 pair 在同一进程内先各做 5 次不计时 warmup，再做 20 个 measurement repetition。20 个 repetition
按冻结的 counterbalanced order 交替执行：偶数 repetition 为 `zero → nonzero`，奇数 repetition 为
`nonzero → zero`。第 `i` 个 zero 与同 repetition 的第 `i` 个 nonzero 构成一个原始观测 tuple
`(z_i, n_i)`；CUPTI activity 仍逐 launch 独立记录，不能把两次 launch 合成一个 activity。

点估计和符号在此冻结：

```text
Z = median(z_i)
N = median(n_i)
A = admission_surface_s            # fixed model value
B = tilesight_scheduled_body_s      # fixed model value

paired_interaction_residual_s = N - Z - B
product_prediction_residual_s = N - A - B

paired_signed_relative_error = (Z + B - N) / N
product_signed_relative_error = (A + B - N) / N
absolute_relative_error = abs(product_signed_relative_error)
```

所以 residual 为正表示模型低估，signed relative error 为正表示模型高估；两类相对误差都使用非零 kernel
总 activity `N` 作分母，使它们可直接对应产品的总 kernel latency 误差预算。`N <= 0` 的观测直接拒绝。

验收必须同时满足：

1. 204 个 pair 全部 comparable，且没有跨 payload/GPU/run 配对；
2. admission 只来自已经通过的 v2 surface，非零数据不参与任何拟合；
3. body 只来自正式 Work calibration 与 TileSight `model_native`；
4. 204 个 `predicted_cupti_activity_s` 逐点绝对相对误差均不超过 25%；同时报告
   `cupti_zero_s + tilesight_scheduled_body_s` 相对 `cupti_nonzero_s` 的 paired additivity 误差；
5. 每个物理分域、每个 payload 的最大误差均不超过 25%，不能只用全体分位数掩盖失败域；
6. 预先冻结 practical-equivalence margin `Δ=12.5%`，即产品逐点误差预算的一半。全部 204 点以及
   2/16/64 KiB 各自的 product signed-relative-error median bootstrap 95% CI，都必须**完整落入**
   `[-Δ,+Δ]`；paired additivity signed error 使用同样 Gate。这检验整体系统偏差是否足够小，而不是要求
   数学上的逐点无偏；
7. 每点两类 residual interval 都完整保存，但不要求每点都包含 0。paired residual 隔离 body 与实际
   zero-work admission 的可加性；product residual 同时包含 P1 surface 的预测误差。两者都不替代
   ±25% 精度 Gate；
8. cost-owner matrix 证明 phase body、admission、small-tile、kernel launch、host dispatch 互斥；
9. 关闭候选 admission owner 时，结果精确恢复原 TileSight body；
10. 任何未知物理分域、digest 漂移、SASS 失配或不完整证据都 fail closed。

bootstrap 合同也在 manifest 中冻结：10,000 个重复；随机 seed 取 manifest inventory digest 的前 64 bit；
204 个设计配置保持固定权重，不把它们假设成 IID 样本，也不重采样或删除配置。paired residual 每次在
各 pair 内对 20 个原始 tuple `(z_i, n_i)` **联合有放回重采样**，保持同 repetition 的配对关系；product
residual 只对 20 个 `n_i` 有放回重采样，`A` 和 `B` 始终视为固定模型值，不能把 admission surface 的
训练误差混入 measurement uncertainty。每次重复重新计算全部点以及每个 payload 的 fixed-configuration
signed-error median，不能跨 pair 拼接实例。

所有 median 对偶数样本取中间两个排序值的算术平均。95% percentile interval 取 10,000 个 bootstrap
statistics 的 2.5% 与 97.5% 分位；分位数使用冻结的 type-7/linear interpolation：对升序数组
`x[0..n-1]`，令 `h=(n-1)*p`、`j=floor(h)`、`g=h-j`，结果为
`x[j] + g*(x[min(j+1,n-1)]-x[j])`。报告不得因结果不利而切换 BCa、normal approximation 或其他算法。

只有上述 Gate 通过，才能在 **2–64 KiB/CTA、全线程合并 fragment-to-global transfer 已验证域** 内冻结
adapter-owned `DeviceExecutionResidualBinding`：

```text
predicted CUPTI activity
  = TileSight scheduled body
  + DeviceExecutionResidualBinding.admission(grid, threads, residency)
```

该结论本身不能外推到小于 2 KiB、部分 lane、非合并或地址冲突的 transfer；这些 Work 必须由单独的
completion calibration/验证覆盖，或明确保持 unsupported。后续若要把 owner 用于不含 transfer 的普通
kernel，还必须增加至少一种非访存且 duration 可调的独立 body；本轮通过只证明 admission 与上述 transfer
域可加，不声称证明所有 kernel body。

## 6. 失败后的唯一合法分流

P3 v2 不做现场 hotfix。扫描完成后按 residual 与自变量的关系归类：

- 随每 CTA bytes 变化：回到 transfer service calibration；
- 小 grid 基本恒定、随依赖链变化：回到 transfer completion calibration；
- 随 full/tail wave 变化但与 bytes 无关：复查 admission/additivity 的 owner；
- 只随 residency 或 active-SM context 变化：复查 context binding；
- 只在 SASS/地址证明不完整时出现：修 extractor 或 benchmark，不改 cost；
- 无稳定关系：扩大冻结实验，不新增无因果常数。

## 7. 实施顺序

1. 独立审阅本文；
2. 生成、验证并提交 P3 v2 manifest/digest，其中冻结三个 payload、四个 grid 位置、地址不重叠合同、
   cost profile 身份、`Δ=12.5%`、10,000 bootstrap 次数和 seed derivation；
3. 扩展 CUDA control driver、SASS gate 和 runner；
4. 本地编译 smoke 与定向测试；
5. 在锁频 H200 上按 pair 分区采集；
6. 用正式 TileSight/adapter Work 路径生成 body；
7. 运行逐点、逐域和系统偏差 Gate；
8. 通过后再设计产品 owner 接入；失败则保留完整报告并按第 6 节返回相应层。

## 8. 独立审阅问题

1. 用语义匹配的 2/16/64 KiB coalesced store 替换单-lane 4-byte store，是否覆盖了 completion 到
   service 主导区，而不是只靠大 kernel 规避问题？
2. 新清单是否同时覆盖 partial/full/multi-wave/tail 与所有正式物理分域？
3. “逐点/逐域/逐 payload ±25% + median signed error CI 完全落入 ±12.5%”及固定配置、pair 内实例
   bootstrap
   是否与产品精度合同一致，又足以暴露系统偏差？
4. P3 v1 失败数据是否被正确保留为反例，而没有参与新模型参数？
5. TileSight body 与 admission owner 的边界是否仍然唯一、没有重复计费？
