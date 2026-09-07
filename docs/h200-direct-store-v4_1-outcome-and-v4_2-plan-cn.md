# H200 普通全局写 v4.1 结果与 v4.2 修改计划

> 日期：2026-09-07
>
> Adapter 提交：`ba31f7848f621ce0b405d0be14b146d7cdbc04e4`
>
> TileSight 提交：`c8be8db3e0230cb739effeae01fc65a5fd981561`
>
> 正式结果：[h200-direct-store-v4_1-confirmation-20260907.json](validation/h200-direct-store-v4_1-confirmation-20260907.json)

## 1. 结论

v4.1 候选没有通过，不能扩大正式支持范围。

- 60 个新测例中，51 个总 kernel 时间误差不超过 25%，9 个超过；
- 全部失败都来自每 CTA 写入 4 KiB 的测例；
- 每 CTA 写入 32 KiB 和 96 KiB 的 40 个测例全部通过；
- 全部 60 个测例的中位绝对误差为 4.69%，最大误差为 53.30%；
- 双 GPU 环境检查、数据完整性、成本来源和 TileSight 调用链全部通过；
- 按预先约定的规则，不能在看到结果后删除 9 个失败点，再发布剩余范围。因此 v4.1 候选整体退役。

现有证据可以排除 device admission 是主要误差来源，并把问题缩小到 workload body。普通全局写的
L2 驻留、脏数据淘汰和 DDR 完成关系，是与 4 KiB 误差形态最一致的首要假设；但 v4.1 没有采集
L2/DRAM 流量，也没有做强制产生淘汰压力的对照实验，因此尚不能排除空间组合方式或其他 body 成本
表达问题，更不能把该假设写成已经证明的根因。

## 2. 实验条件

| 项目 | 值 |
|---|---|
| GPU | 两张 NVIDIA H200 |
| `gpu_a` | GPU 2，`GPU-777ba55d-d138-d53a-4036-ffeba650c10f` |
| `gpu_b` | GPU 1，`GPU-3a3112ff-837c-3b87-38d1-cb203d656589` |
| SM 频率 | 1500 MHz，锁频 |
| 显存频率 | 3201 MHz |
| SM 数 | 132 |
| 计时 | Nsight Systems 2025.6.3 的 CUPTI kernel activity 时间戳 |
| CUDA | 13.2，nvcc 13.2.78 |
| 每个测例 | 5 次 warmup，20 组成对的 zero/store 观测 |
| 正式数据量 | 60 个测例，1200 组观测 |
| 拟合 | 禁止；v4.1 新数据没有参与任何参数拟合 |

原 GPU 0 在采集期间两次被外部 Python 作业占用。隔离检查拒绝了相应测例，失败目录被保留在服务器
`rejected-isolation/` 和 `rejected-gpu0-attempt/` 中，但没有进入正式 results index。正式报告只消费上表
两张 GPU 的数据，并验证一个逻辑 GPU 标签始终对应同一个物理 UUID。

## 3. Gate 结果

| Gate | 结果 | 说明 |
|---|---:|---|
| 两张 GPU 的 sentinel 差异不超过 10% | 通过 | store 最大 0.953%，zero 最大 0.273% |
| 60 个测例、1200 组观测完整 | 通过 | 无重复、无缺失 |
| 实际导入的 adapter 与冻结源码一致 | 通过 | 路径与规范化 SHA-256 均匹配 |
| 官方 TileSight 版本一致 | 通过 | `c8be8db…`，clean checkout |
| 成本来源唯一且能够重组 | 通过 | CUDA 操作、direct-store、phase composition 各有唯一来源 |
| 每个总 kernel 时间误差不超过 25% | **失败** | 9/60 超过 25% |
| 各 payload 的有符号误差区间在 ±12.5% 内 | **失败** | 4 KiB 的区间约为 +21.2% 至 +24.8% |
| 整体候选可发布 | **失败** | v4.1 整体退役 |

## 4. 九个失败测例

误差定义为 `(模型时间 - CUPTI 时间) / CUPTI 时间`，所以下表全部是高估。

| residency | threads | grid CTA | 每 CTA 写入 | 模型时间/µs | CUPTI/µs | 误差 |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 32 | 9857 | 4 KiB | 16.312 | 10.640 | +53.30% |
| 16 | 128 | 4929 | 4 KiB | 8.473 | 5.840 | +45.09% |
| 12 | 128 | 3697 | 4 KiB | 6.513 | 4.528 | +43.85% |
| 10 | 128 | 3081 | 4 KiB | 5.540 | 3.904 | +41.91% |
| 16 | 128 | 2112 | 4 KiB | 4.000 | 2.976 | +34.41% |
| 16 | 128 | 2129 | 4 KiB | 4.036 | 3.008 | +34.18% |
| 12 | 128 | 1601 | 4 KiB | 3.191 | 2.464 | +29.51% |
| 12 | 128 | 1584 | 4 KiB | 3.160 | 2.448 | +29.08% |
| 32 | 32 | 4241 | 4 KiB | 7.411 | 5.920 | +25.19% |

## 5. 已有证据与待验证假设

### 5.1 admission 不是主要问题

zero-work CUPTI 时间可以独立检验 admission：

| 每 CTA 写入 | admission 中位误差 | admission 最大误差 | body 中位误差 | body 最大误差 |
|---:|---:|---:|---:|---:|
| 4 KiB | 0.74% | 6.01% | 61.64% | 142.49% |
| 32 KiB | 0.84% | 9.79% | 2.43% | 6.86% |
| 96 KiB | 0.87% | 6.01% | 7.68% | 12.69% |

因此不能通过修改 admission 掩盖 body 的问题。

### 5.2 当前产品实现与 v4.1 实验路径并不相同

当前 cache projection 对普通全局 store 固定生成：

```python
WritePolicy(propagation="write_through")
```

该策略会把每个 store byte 同时投影为 L2 请求和 DDR 写流量，并可能把 DDR service 当作阻塞 kernel
完成的资源成本。

但是，v4.1 confirmation 为隔离 direct-store 候选，使用了实验用 provider 直接构造
`DirectAccessPhaseBinding`，没有真正经过 `cache_projection.py`。因此 v4.1 只能证明当前候选的 body
成本表达失准，不能仅凭产品代码中的 `write_through` 常量断言它就是本次误差的唯一原因。v4.2 的正式
验收不得继续使用这条手工 provider 路径。

### 5.3 4 KiB 组支持、但没有证明 L2 完成边界假设

4 KiB 组的整个 grid 只写 0.2–38.5 MiB，均小于当前 H200 模型中的 50 MiB L2。数据没有地址复用，
所以这不是“读命中率逐渐变高”；更合理的解释是：kernel 的普通写可以先在 L2 层完成，脏数据不必在
kernel 返回前全部写到 DDR。

这是由本次数据支持的首要假设，不是已经证明的硬件定律。证据同时表明：

- 1 CTA/SM 时，本地 store 指令链较长，现有 body 与实测相差约 3%；
- residency 为 10、12、16、32 时，模型中的 DDR service 开始控制 body，误差随 grid 增长；
- 32 KiB 和 96 KiB 组由较长本地工作或持续内存服务控制，现有估计保持在 25% 内。

### 5.4 当前仍然存在的竞争解释

至少要区分以下解释，才能冻结 v4.2 的完成策略：

1. 默认普通写可以在 L2 接受请求后完成，只有被淘汰或显式 drain 的脏数据形成阻塞 DDR service；
2. 当前 direct-store 的 CTA/SM 空间组合或并发容量表达有误；
3. 本地 store issue 与内存层级 service 的组合关系不是当前候选采用的关系；
4. 以上因素共同作用。

因此下一步先做只用于判别机制、禁止拟合参数的区分实验，再决定是否实施 write-back 语义。

### 5.5 不能简单切成 write-back 后结束

TileSight 的 cache API 已支持 `write_back`、`allocate_on_miss` 和 `flush_at_end`。但当前实现明确没有计算
脏数据被 L2 淘汰后写回 DDR 的流量。若把所有普通写直接改为 `write_back, flush_at_end=False`，小工作集
可能变好，大于 L2 的持续写却会漏掉 DDR 压力。

因此即使区分实验支持该假设，需要的也是 L2 驻留、淘汰、显式 drain 和持续 backpressure 之间的完整
完成关系，而不是一个布尔开关。

## 6. v4.2 设计

### Stage 0：冻结 v4.1 失败结果

- 保存本报告引用的完整 JSON；
- 明确 v4.1 候选为 `retired_after_failed_confirmation`；
- 后续可以把 v4.1 当作已揭盲回归集，但不能再把它当作发布验收集；
- 不修改 v4 数值表来追这 9 个点。

Gate：正式 JSON 的 report digest、60 个 case、1200 个 observation 和失败结论可重复读取。

### Stage 1：预注册并执行根因区分实验

该实验只回答“普通写在何处完成、何时形成 DDR 压力”，不拟合 v4.2 数值。实验清单、程序摘要、
计数器集合、设备身份、重复次数和判定规则必须在读取任何新 duration 或 traffic counter 前冻结。

#### 1.1 基础工作集

在 `(residency=16, threads=128, 每 CTA 4 KiB)` 的同一 store body 上，使用精确 grid：

| grid CTA | 总逻辑写入量 | 与 50 MiB L2 的关系 |
|---:|---:|---|
| 4096 | 16 MiB | 明显小于 |
| 12288 | 48 MiB | 接近 |
| 20480 | 80 MiB | 超过 |
| 40960 | 160 MiB | 远大于 |

每个 stimulus 在两张锁频 H200 上各做 20 次 CUPTI activity 观测。设备预检、外部进程隔离、源码与
二进制绑定沿用 v4.1；stimulus digest 必须与历史 calibration、holdout、P3、v4.1 confirmation 和
sentinel 全部不相交。

每次 observation 前都运行同一个大于 L2 的只读 precondition。其输入先经过 host round-trip，随后只读
填充 L2，前一 observation 的 dirty lines 会在 precondition 中被排出；precondition 有独立 kernel symbol，
不计入目标 duration 或 traffic。每次 precondition 后必须执行 `cudaDeviceSynchronize`，再由主机静置
冻结的 100 ms，避免把 precondition 驱逐出的待完成写回带入下一次 observation。duration 与 counter
均禁止 target-specific warmup，并使用完全相同的 precondition、同步与静置条件。这样 20 次 duration
observation 与单次 counter run 的初态一致。

#### 1.2 对照组

- `default-store`：只执行待研究的普通 store kernel；
- `zero-store`：执行与 store 完全相同的 grid、block 和占用条件，但没有数据访问；
- `drain-only`：先执行 `zero-store`，再执行与下一组完全相同的、大于 L2 的不相交 eviction stream；
- `terminal-drain-proxy`：由后续 consumer 校验前序写入，并通过大于 L2 的不相交流迫使缓存容量周转。

`terminal-drain-proxy - drain-only` 的增量流量用于区分“前序 dirty bytes 被后续容量压力写回”和
“drain stream 自身产生的流量”，不得把两者混为一个 counter。延迟则使用 matched 双重差分：

```text
(store→drain elapsed - zero→drain elapsed)
- (store elapsed - zero elapsed)
```

这样 store、zero 和两 kernel 间的普通调度间隙都有对应基线。

这里的 `terminal-drain-proxy` 是可审计的淘汰压力对照，不宣称 CUDA 存在一个能够直接 flush L2 的
kernel 指令。若在冻结前确认目标工具链支持且能保留所需 PTX cache operator，可额外加入显式
write-through 对照；否则它不进入本轮正式判定。

#### 1.3 观测与判定

- CUPTI activity 时间仍是 kernel 与 kernel-sequence 总时间的唯一真值；
- 对 `terminal-drain-proxy`，sequence 时间定义为 store activity 开始到 drain activity 结束，包含两者之间
  的 device gap；同时保留两段 kernel activity 之和，二者不得混用；
- NCU 或 CUPTI/PerfWorks counter 在独立的同输入观测中只记录 L2 write/request bytes、DRAM write bytes
  等流量；counter run 的时间不与 CUPTI duration 混用，也不提供“实测 phase 时间”；
- NCU 固定使用 application replay、`cache-control=none`，每次 replay 都由程序重新建立上述只读初态；
  profiler 不得在 store 与 drain 之间清 cache；metric 单位必须是 `sector`，再按冻结的 32 bytes/sector
  换算；
- 若工作集跨过 L2、或加入 eviction pressure 后，DRAM 写流量与延迟出现一致的容量拐点，才允许把
  L2 resident/dirty eviction 假设升级为 v4.2 设计事实；
- 若 counter、延迟和守恒关系无法区分竞争解释，则结论保持 `unresolved`，不进入 v4.2 confirmation。

延迟容量 gate 对两张 GPU 每档共 40 个同序号 observation 做上述双重差分，再取中位数和 MAD。
每档中位数必须大于 `max(100 ns, 3 × MAD)`；16→48 MiB 至少增长 1.5 倍；80 MiB 和 160 MiB
必须分别位于 48 MiB 的 0.5–1.5 倍，而不是只检查两者的最大值。该 gate 刻意只接受“信号高于噪声、
L2 容量前增长、容量后分别近似饱和且没有坍塌”的结果；不满足时保持 `unresolved`。

Gate：预注册工件先于结果；两张 GPU 的 observation identity 完整；流量 counter 与 CUPTI duration
分别保存；analyzer 必须从原始 CUPTI trace、NCU CSV、metadata 和 monitor 重新推导全部派生值，不能只
信任 `result.json`；结果足以接受或拒绝完成策略，而不是通过改阈值解释。

### Stage 2：冻结 cost owner 与完成关系

仅在 Stage 1 支持 L2 完成假设后，在 cache bridge 中显式表达以下关系，而不是根据 kernel family 判断。
这张表是供人阅读的视图；唯一事实源应实现为 catalog 中的冻结 typed entry，并可无损序列化为 JSON
snapshot。每个 entry 至少包含 `policy_id`、`event_kind`、`owner_id`、`resource_kind`、
`completion_kind`、`capacity_role`、`accounting_rule`、`evidence_refs`、`fallback_policy` 和
`schema_version`。实现、审计和报告只能消费该 entry，不得各自复制判断：

| 事件 | 唯一 cost owner | TileSight resource | 完成/组合语义 |
|---|---|---|---|
| scalar store instruction issue | `pointwise.cuda.operation-mix.v1` | CUDA | 阻塞本地完成；继续使用现有 operation-mix calibration |
| CTA-local store completion | `h200.direct-store.local-completion.v4_2` | local store completion | 与 scalar issue 取 `max`，不作为 L2/DDR owner |
| L2 request service | `cache.hierarchy` | `memory.l2` | 阻塞容量约束 |
| dirty resident | `cache.state` | 无 | 只记录状态，不产生 service time |
| dirty eviction | `cache.hierarchy` | `memory.ddr` | finite-buffer backpressure；L2 容量是 credit，只有已淘汰 bytes 进入稳态 DDR capacity，不自动成为 post-loop drain |
| explicit terminal drain | `cache.hierarchy` | `memory.ddr` | 阻塞 post-loop completion |
| device admission | `device.admission` | 外部加性项 | 与 workload body 分开，保持 additive |

逐项迁移关系冻结如下，不能通过“名称相近”推断：

| v4 owner | v4.2 处理 |
|---|---|
| `pointwise.cuda.operation-mix.v1` | 保留，且只拥有 scalar store instruction issue |
| `h200.direct-store.local-completion.v4` | 退役；由 `h200.direct-store.local-completion.v4_2` 接替 CTA-local completion |
| `h200.direct-store.resource-service.v4` | 退役；不再拥有 DDR service，L2/DDR 只由 `cache.hierarchy` 持有 |

组合合同同时冻结为：

```text
phase_local_completion
  = max(scalar_store_instruction_issue, cta_local_store_completion)

phase_body_completion
  = max(phase_local_completion,
        blocking_l2_service,
        proven_dirty_eviction_backpressure,
        explicit_terminal_drain)
```

其中不存在的或明确 deferred 的项不进入 `max`，`dirty resident` 不得伪装成 service；证据不足时，
eviction、flush 或完成关系必须返回 `unresolved`。任何标记为 `retired` 的 owner
（`h200.direct-store.local-completion.v4`、`h200.direct-store.resource-service.v4`）出现在 v4.2 候选
结果中均为 gate failure，而不是兼容 fallback；检查由 typed entry 的 lifecycle 和精确 ID 集合驱动。

若 TIR 或显式 cache operator 指定了不同策略，以显式事实为准；普通未修饰 store 使用版本化的 H200
默认策略，并在报告中列为架构假设。无法确定时返回 `unresolved`，不静默猜测。

Gate：typed contract 能够序列化并通过 schema/round-trip 检查；每个 store phase 都能审计其写策略
来源；同一 byte 不得同时被 legacy direct stream 与 cache hierarchy 重复计费；retired owner 不得
出现在候选结果中。

### Stage 3：在正式产品路径补齐 cache 写回流量

优先沿用 TileSight 的 `WritePolicy`、L2 容量、访问顺序和流量守恒字段。对一次性、连续、互不重叠的
write-only stream，先实现可证明的最小规则：

```text
dirty_created
  = dirty_resident_in_l2
  + dirty_eviction_writeback
  + explicit_terminal_flush
```

- L2 service 是当前 kernel 的阻塞资源；
- 未被淘汰的 dirty resident 不产生当前 kernel 的 DDR service；
- 超出可用 L2 容量并被淘汰的部分产生 DDR service；
- 大工作集继续保留持续 DDR backpressure；
- phase 的 CUDA、本地 store、L2、DDR 成本仍由现有 TileSight 资源组合决定。

一般读写混合、跨 phase 重用和复杂淘汰顺序留给 TileSight cache graph；本阶段不按 GEMM、attention、
elementwise 等 kernel 名称添加分支。实现先以冻结候选配置存在，但必须从正式链路执行：

```text
cache projection
→ hierarchy evidence
→ workload cost oracle
→ TileSight model_native
```

不得用 v4.1 的手工 `DirectAccessPhaseBinding` provider、伪造 hierarchy digest 或实验旁路代替任何一段。
代表性 kernel 还必须用公开的 file/function 入口做结果等价检查。

Gate：流量守恒恒成立；每个 resource 的 cost owner 唯一；小于 L2、跨过 L2、远大于 L2 三类合成测例
分别覆盖 resident、部分淘汰和持续写回；公开入口与内部正式链路结果结构等价。

### Stage 4：只用 v4.1 做诊断重放

修改完成后重放 v4.1 JSON，确认：

- admission 结果不变；
- 32 KiB、96 KiB 的既有正确结果不被破坏；
- 若 Stage 1 接受 L2 完成假设，4 KiB 的预测应按预注册方向改善，且不得破坏其他 payload；
- owner audit 显示 L2/DDR 各有唯一来源。

这一阶段只能证明修改解释了旧问题，不能用于发布 v4.2。

### Stage 5：冻结全新的 v4.2 验收集

在看新 duration 前生成新清单。继续覆盖五个物理域：

```text
(r1,t8), (r10,t128), (r12,t128), (r16,t128), (r32,t32)
```

建议使用与 P3、v4.1 完全不同的三档 payload：6 KiB、24 KiB、80 KiB；每个域使用四个新 grid：

```text
44r + 3
132r
132r + 19
3*132r + 44r + 7
```

共 60 个 case。正式冻结时必须再次做集合不相交检查，不能只相信公式目测。

完整 stimulus identity 至少包含 `(residency, threads, payload, grid, program_digest, compilation_digest,
device_contract)`；即使 grid 曾出现过，只要完整 identity 唯一，case 才算新。Gate：清单、程序摘要、
成本来源表和结果 analyzer 在 duration 采集前提交；用完整 stimulus digest 机器检查新 case 与所有
calibration、holdout、P3、v4.1 confirmation 和 sentinel 均不相交。

### Stage 6：H200 fresh confirmation

仍按以下顺序：

1. 两张锁频 H200 先跑以下共同 sentinel；`gpu_a` 冻结为
   `GPU-777ba55d-d138-d53a-4036-ffeba650c10f`，`gpu_b` 冻结为
   `GPU-3a3112ff-837c-3b87-38d1-cb203d656589`，设备序号只作记录、不作身份依据；任一 UUID 不可用即
   拒绝本轮。每项在两张 GPU 上各采集 20 组成对观测：

   | residency | threads | payload/CTA | grid CTA |
   |---:|---:|---:|---:|
   | 1 | 8 | 12 KiB | 295 |
   | 10 | 128 | 40 KiB | 2671 |
   | 12 | 128 | 72 KiB | 3199 |
   | 16 | 128 | 12 KiB | 4255 |
   | 32 | 32 | 40 KiB | 8479 |

   差异公式固定为 `abs(median_a - median_b) / mean(median_a, median_b)`，每项 store 与 zero 均不得
   超过 10%；
2. sentinel 通过后各跑 30 个 accuracy case；
3. sentinel 自身也必须通过完整 stimulus digest 的历史不相交检查；
4. 正式模型结果只能来自 Stage 3 的产品路径，且通过 dirty-byte 守恒与 cost-owner 唯一性 gate；
5. CUPTI 总 kernel 时间逐 case误差不超过 25%；
6. 整体及各 payload 的中位有符号误差 95% 区间位于 ±12.5%；
7. 任一 gate 失败，v4.2 候选整体退役，不在揭盲后缩小范围。

### Stage 7：启用候选并做全仓回归

Stage 3 已经完成正式产品链路接入；本阶段只允许在 v4.2 通过后启用默认候选，并重新运行 TileOps 全仓
报告，不得在揭盲后再“接回”或改写成本逻辑。观察普通 global store phase 的完整率、L2/DDR 流量、
kernel latency 是否同时改善。

Gate：既有 GEMM、attention、reduction 等端到端路径不回退；报告能分别展示 L2 request、dirty
resident、DDR writeback 和它们对 phase 时间的影响。

## 7. 本轮不做的事情

- 不根据 9 个失败点重新拟合 v4 系数；
- 不删除失败点后发布 51 个通过点；
- 不把 admission 与 body 改成未经证明的 `max()`；
- 不把“总写入小于 50 MiB”硬编码成 kernel family 特例；
- 不在区分实验完成前把首要假设升级成完成策略；
- 不用 v4.1 手工 provider 通过 v4.2 产品验收；
- 不用 NCU phase 时间替代 TileSight phase；CUPTI 仍只提供总 kernel 时间验证。
