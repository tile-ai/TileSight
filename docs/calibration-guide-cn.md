# Calibration 与 Microbenchmark 指南

本文说明 adapter 为什么需要 calibration、测量什么粒度、如何匹配 workload，以及怎样增加一个可维护
的 calibration pack。系统架构见[架构与扩展指南](architecture-workflow-cn.md)。

## 1. Calibration 的角色

TileSight DAG 需要每个 phase 的 completion latency 和各硬件资源 service time。graph 可以从 TileLang
静态提取，但这些时间不能只由 op 名称决定：instruction shape、operand mode、dependency chain、warpgroup
数量、pipeline stage、residency 和 wave context 都可能改变 cost。

calibration 解决的是：

```text
可迁移的 workload execution key
  -> 在明确 GPU/clock/context 下测得的局部 timing evidence
```

它不解决：

- 目标完整 kernel 的实测 latency；
- 为了命中一个 case 而加入的 efficiency patch；
- NCU 报出的目标 kernel effective utilization；
- TileSight 应该搜索什么 dependency/order。

## 2. 测量粒度

本项目采用 workload-level primitive calibration，而不是“每条汇编指令一张表”，也不是 whole-kernel
拟合。

合适的 subject 示例：

- accumulator-carried WGMMA dependency chain；
- 一轮软件流水中的 TMA request bundle；
- 具有真实 accumulator layout 的 online-softmax dependency chain；
- 明确 dtype/scope 的 tensor capacity。

一个 calibration entry 可以覆盖多个 phase，前提是 benchmark 本身测量了 aggregate workload，并且
projection 规则是 schema 的一部分。不能先看到目标 graph，再临时把若干 phase 拼成一个 subject。

## 3. Latency 与 service 必须分开

同一 phase 可以同时提供：

```text
completion_latency
resource_service(tensor)
resource_service(tma)
resource_service(cuda)
resource_offset(...)
```

completion latency 决定 dependency 何时解除；resource service 决定不同 phase 如何争用或 overlap。两者
不能互相替代。只测到 latency 时不能假设整个 latency 都占用 tensor pipe；只测到吞吐时也不能推断
dependent first-result latency。

## 4. Benchmark 设计

### 4.1 用 sweep 分离 steady work 和 boundary

对 iteration count `x` 测量：

```text
kernel_time(x) = intercept + x * steady_service
```

slope 才进入 periodic phase calibration。intercept 可以包含 clear、pipeline establishment、drain、store
和 benchmark harness boundary，除非另有匹配实验把它们逐项隔离，否则只作为 diagnostic 保存。

### 4.2 Dependency latency

构造显式 loop-carried dependency，使下一次迭代必须等待前一次结果。例如 WGMMA accumulator carried 或
online-softmax state carried。使用多个 iteration 点拟合 slope，不用单次短 kernel 的 event timing。

### 4.3 Resource service

构造足够并行、稳定且能隔离目标资源的 workload。benchmark 必须记录其他并发工作，例如 TMA producer
旁边的 consumer shared-memory traffic；否则测量不能迁移到实际 pipeline context。

### 4.4 Memory 与地址策略

必须明确：

- launch/CTA/iteration 是否复用地址；
- 是否使用 disjoint slab；
- 是否主动 flush cache；
- 测量目标是 L1/SMEM、L2 还是 device memory service。

不能用“cold”一个词同时表示无地址复用、L2 miss 和首次 pipeline establishment。

### 4.5 Timing 与 GPU 状态

正式 calibration：

- 使用 CUPTI CUDA kernel activity timestamp；
- 固定并记录 SM clock；
- 尽可能记录 memory clock、power limit 和 clock lock state；
- 多次 repetition，并保存 statistic、stddev/R²；
- audit generated CUDA，确认实际 instruction/warp specialization 与 key 一致；
- 不使用 CUDA event 作为短 kernel 的权威 ground truth。

## 5. Workload execution key

key 分为 workload 和 implementation：

```json
{
  "schema_version": "1",
  "subject_kind": "wgmma_dependency_chain",
  "workload": {
    "instruction_shape": [64, 128, 16],
    "instructions_per_iteration": 4,
    "input_dtype": "float16",
    "accumulator_dtype": "float32",
    "dependency_pattern": "accumulator_carried",
    "wait_group": 0
  },
  "implementation": {
    "operand_mode": "shared_shared",
    "execution_scope": "warpgroup",
    "consumer_warpgroups_per_cta": 1
  }
}
```

key 必须由 `AnalysisFactView` 中真实存在的事实生成。不能包含目标 kernel latency、NCU utilization 或无法
从输入/编译产物获得的标签。

SS 和 RS WGMMA 必须使用不同 implementation key；同是“矩阵乘”不构成可合并依据。

## 6. Applicability

workload key 相同仍不代表 measurement 可用。entry 还声明：

```text
target kind / arch
SM and memory clock
clock lock state
resident CTAs per SM
full/tail wave kind
active CTAs
adapter/TileLang/CUDA/component compatibility
extensions
```

当前 H200 v3 pack 的 component-bound exact entries 绑定 `sm_90a`、1500 MHz locked SM clock、
TileLang `0.1.12`、component version 和 full-wave context。tail 或其他 residency 不会偷偷复用为
exact。QK-SS/PV-RS 复用 WGMMA component；softmax measurement 也保存在同一 pack 中，但在通用
softmax component 实现前明确标记为未绑定。

## 7. Pack 结构

```text
calibration_packs/
  PACK_ID/
    manifest.json
    payloads/
      measurement-summary.json
```

manifest 保存 identity、compatibility、entries 和 digest；payload 保存测量点、拟合、provenance 和实际
timing。entry 通过 `source + json_pointer + payload_digest` 绑定 payload 中的 observation。

核心字段：

```text
pack_id
gpu_profile / target_arch
replaces
component_schema
calibration_schema
workload_key
applicability
projection (optional)
validity
payload_digest
manifest_digest
```

pack 是不可变、版本化输入。修改 measurement、key、applicability 或 projection 都创建新 pack/entry，
不能原地改旧 digest。

## 8. 匹配和 fallback

运行时顺序：

```text
component.find_candidates(facts)
  -> component.build_key(candidate)
  -> registry.match_workload(key, applicability)
  -> component.decode_calibration(entry)
  -> component.resolve(..., wave_context)
  -> CostEvidence
  -> CostComposer
```

结果 fidelity：

- exact workload：key 与 applicability 精确匹配的 measured/projected evidence；
- mixed：同一 phase 组合不同 source，或跨 wave context fidelity 不同；
- capacity：只有资源容量 bound；
- unresolved：没有合法 evidence 或发生冲突。

strict 不允许 missing cost 被通用 capacity 补齐；capacity policy 则显式调用 fallback component。两种模式
共享相同 graph 和 facts。

## 9. 新增 calibration 的标准流程

1. 定义/选择 `WorkloadModelComponent` schema；
2. 写 candidate extraction，列出 consumed fact refs；
3. 冻结 workload execution key；
4. 设计 CUPTI benchmark，明确 latency/service 和地址策略；
5. 在目标 GPU/clock/context 做 sweep；
6. 保存 raw data 到外部实验存储，提交最小 measurement summary；
7. 生成 versioned pack entry 和 digest；
8. 增加 exact match、applicability reject、strict miss、capacity fallback 测试；
9. 用不同 shape/context 验证迁移，不使用目标 whole-kernel latency回填；
10. 记录 producer、consumer 和替换关系。

## 10. 验收清单

- [ ] benchmark 测量的是 schema 声明的 workload；
- [ ] generated CUDA/instruction layout 已审计；
- [ ] timing 来自 CUPTI activity；
- [ ] GPU、clock、residency、wave 和地址策略已记录；
- [ ] latency 与 resource service 没有混用；
- [ ] affine intercept 未被静默应用到 periodic slope；
- [ ] key 所有字段可由统一 facts 提取；
- [ ] payload/manifest digest 可复算；
- [ ] strict miss 和 capacity fallback 都如实报告；
- [ ] 没有使用目标完整 kernel latency 或 NCU utilization 拟合。

## 11. 当前 H200 pack 的闭环范围

`h200-sm90a-1500mhz-work-v1` 当前在锁频 H200 上以 CUPTI activity 完成以下 workload 级标定：

- tensor contraction：generic、attention QK/PV，以及 TileOps 实际出现的 operand orientation；
- pointwise：arithmetic、assignment、compare/select、conversion、exp/exp2、log/log2、sqrt/rsqrt、
  sin/cos 与 tanh；
- reduction：当前 concrete census 出现的 sum/max `(semantic_threads, axis_extent)` 组合；
- transfer：global/shared/fragment 间当前 Work graph 需要的路径，其中 shared→fragment 使用四 tile ring
  防止编译器把不变 shared load 提出循环。

这些 entry 只填充已在当前 concrete TileOps census 中出现、且能够由统一 Work facts 精确选择的组合；没有
为 kernel class 注册特例。四层 H200 capture 合并后，172 个进入 adapter 的 kernel 中 137 个完整返回
TileSight latency，其余 35 个停在 calibration 之前的 readiness 边界；`DAG_COST_CALIBRATION_MISSING=0`。
详细数值和 provenance 见[闭环报告](internal/h200-work-calibration-closure-cn.md)。
