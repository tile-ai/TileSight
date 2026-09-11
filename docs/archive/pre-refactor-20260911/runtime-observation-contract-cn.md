# Runtime 实测数据交换契约

> 状态：v0.5，实施计划改为 Phase 0–8，独立审阅通过（DESIGN PASS）
> 日期：2026-09-03
> 范围：NVIDIA H200、单个 TileLang kernel、完整 kernel 实测与模型对照
> 依据：技术开发协议中的性能分析工具要求，以及当前
> `tilesight-for-tilelang-profile/1.4` 模型报告

## 1. 结论

Runtime 侧应向本项目提供一份经过校验的 JSON 观测文件，以及 JSON 引用的原始 CUPTI、NCU 和日志文件。
双方不直接交换 `.ncu-rep` 内部字段，也不靠日志文字判断成功或失败。

交换分成两个方向：

```text
发起方生成 measurement-request.json
  → runtime 按指定 kernel、输入、设备和实验条件采集
  → runtime 返回 runtime-observation.json + 原始文件
  → 本项目校验身份并生成 Runtime 报告
  → cross_calibration 额外生成 comparison
  → JSON / CSV / HTML 展示实测，或展示模型、实测与差异
```

这里有三条必须长期保持的边界：

1. CUPTI 直接测量的是完整 GPU kernel 时间；NCU 提供完整 kernel 的硬件计数器。
2. Runtime 不负责识别本项目的 phase，也不把 NCU 聚合指标写成“实测 phase 指标”。
3. 报告中的“折算 phase 时间”由本项目用模型时间和完整 kernel 实测时间计算，并明确标为折算值。

## 2. 与技术开发协议的对应关系

技术开发协议要求性能分析工具支持仅建模、仅运行期采集和交叉校准，并覆盖以下内容。

| 协议要求 | 模型侧已有内容 | Runtime 需要补充 | 合并后的报告 |
|---|---|---|---|
| 编译期 tile 元数据与 pipeline | TIR 程序树、phase、依赖、循环区域、TileSight 调度 | 不重复解析 | 模型 phase 与依赖图 |
| Tile 性能建模 | phase 延迟、资源服务时间、II、完整 kernel 模型时间 | 完整 kernel 实测时间 | 模型值、实测值、误差与折算时间线 |
| 缓存行为预测 | L1.5、L2、显存命中率和流量预测 | NCU 的完整 kernel 缓存与流量计数 | 同口径的模型/实测对照 |
| 运行期 tile-aware trace | phase 图作为统一索引 | CUPTI 时间、NCU 计数器、launch 身份 | 以模型 phase 为索引的折算结果；不冒充硬件直接分段 |
| 离线分析与报告 | JSON、CSV、HTML 模型报告 | 规范化 JSON 和原始证据 | 完整 kernel、phase、硬件层级和问题诊断 |

当前简化方案只能直接实测完整 kernel；phase 展示值以模型 phase 为索引、按完整 kernel 时间统一缩放得到。
它属于 `kernel-calibrated modeled timeline`，不是协议原文所说的硬件事件按 tile pipeline 直接归集。该验收口径
需要需求方书面接受；自动把 NCU/SASS 对应到 phase 不属于本轮。

## 3. 本契约覆盖什么

### 3.1 支持范围

- 支持 `runtime_only` 和 `cross_calibration` 两种采集请求；仅建模模式不产生 measurement request；
- 一份 observation 对应一个编译后的 GPU kernel；
- 同一实验条件下的重复 launch 作为该 observation 的样本；
- 设备只要求 NVIDIA H200；
- 时间由 CUPTI Activity 记录提供；
- 缓存、流量、利用率、occupancy 和 stall 数据由 NCU 提供；
- 模型侧只读取规范化 JSON，不要求安装 NCU；
- 原始文件只用于审计和重新生成 JSON。

### 3.2 暂不覆盖

- 一个算子启动多个 kernel 后的总时间；
- 一个 PrimFunc 中多个独立 GPU 执行入口；
- 自动把 source、PTX、SASS、PC 或 NCU 指标对应到 phase；
- 用目标 kernel 实测值反向修改 H200 microbenchmark 定标；
- H200 以外的设备；
- 调试工具中的 NaN、Inf、数值误差和越界访问数据。

## 4. 为什么先发 measurement request

仅返回 kernel 名称和一个时间不够。相同名称可能对应不同输入、调度参数或二进制；一次 `forward()` 还可能
运行数据准备 kernel。发起方必须先生成测量请求：`runtime_only` 请求由 Runtime 测试系统生成，
`cross_calibration` 请求由模型侧生成。两者都冻结下面这些内容：

- 可独立取得的测试包、测试案例、typed 参数、specialization 和输入生成方法；
- `cross_calibration` 模式下要比较的模型报告与 `native.full_kernel` request；
- Python 入口、PrimFunc、factory 参数和 specialization 的规范化内容与摘要；
- 已编译 device source 和 binary 的摘要（如果可得）；
- 期望的 grid、block、cluster 和 dynamic shared memory；
- H200 设备要求；
- 预热、重复次数、频率和缓存策略；
- 本次要求采集的规范化指标。

Runtime 只测明确指定的 GPU kernel launch，并在返回文件中引用整个 request 的摘要。这样可以区分“请求中
写了什么”和“运行时实际观察到什么”，不能把简单回显 request 当作实际身份检查。

## 5. `measurement-request.json`

建议冻结为：

```json
{
  "schema_version": "tilesight-for-tilelang-measurement-request/1",
  "request_id": "measurement.gemm_1024_fp16.0001",
  "mode": "cross_calibration",
  "created_at_utc": "2026-09-03T08:00:00Z",
  "collection_subject": {
    "subject_kind": "single_gpu_kernel",
    "case_id": "gemm_1024_fp16",
    "reproducer_bundle": {
      "provider_id": "tileops-official-tests",
      "version": "<git revision or release>",
      "sha256": "<64 lowercase hex>"
    },
    "entry": {
      "module": "tests.test_gemm",
      "qualname": "build_kernel",
      "factory_args": {"m": 1024, "n": 1024, "k": 1024},
      "specialization": {"block_M": 128, "block_N": 128},
      "factory_args_sha256": "<JCS digest>",
      "specialization_sha256": "<JCS digest>"
    },
    "input_manifest": {
      "identity_projection_id": "runtime-input-identity/jcs-v1",
      "generator_id": "deterministic-random-tensors/v1",
      "generator_version": "1",
      "seed": 0,
      "parameters": {},
      "data_artifacts": [],
      "input_descriptors": [
        {
          "name": "A",
          "shape": [1024, 1024],
          "dtype": "float16",
          "strides": [1024, 1],
          "layout": "row_major",
          "alignment_bytes": 16
        }
      ],
      "input_identity_sha256": "<JCS digest>"
    }
  },
  "model_binding": {
    "profile_schema_version": "tilesight-for-tilelang-profile/1.4",
    "model_report_digest": "<64 lowercase hex>",
    "model_evidence_digest": "<64 lowercase hex>",
    "semantic_facts_digest": "<64 lowercase hex>",
    "model_request_id": "native.full_kernel",
    "prim_func_name": "main",
    "prim_func_structural_hash": "<adapter structural hash>",
    "source_file_sha256": "<64 lowercase hex>",
    "factory_args_sha256": "<64 lowercase hex>",
    "specialization_sha256": "<64 lowercase hex>",
    "device_source_sha256": "<64 lowercase hex or null>",
    "binary_sha256": "<64 lowercase hex or null>",
    "compilation_identity": {
      "tilelang_version": "0.1.12",
      "tilelang_commit": "<git revision>",
      "tvm_version": "<version>",
      "cuda_toolkit_version": "<version>",
      "target_arch": "sm_90a",
      "compile_options_sha256": "<64 lowercase hex>"
    }
  },
  "execution_binding": {
    "expected_launch": {
      "compiled_kernel_name": "main_kernel",
      "grid": [64, 1, 1],
      "block": [256, 1, 1],
      "cluster": null,
      "dynamic_smem_bytes": 0
    },
    "target_occurrence_within_iteration": 0
  },
  "device_requirement": {
    "name": "NVIDIA H200",
    "compute_capability": [9, 0],
    "device_uuid": null
  },
  "measurement_plan": {
    "required_capabilities": [
      "kernel_timing",
      "memory_counters",
      "resource_counters"
    ],
    "clock_policy": "externally_locked",
    "cache_preparation": {
      "policy": "same_address_warmup",
      "warmup_launches": 20,
      "l2_flush_between_launches": false,
      "rotate_buffer_bytes": 0
    },
    "timing_plan": {
      "repeat_count": 2,
      "statistic": "median",
      "dispersion": "median_absolute_deviation",
      "concurrency_policy": "isolated_single_stream"
    },
    "counter_plan": {
      "replay_mode": "application",
      "ncu_cache_control": "none",
      "ncu_clock_control": "none",
      "profiled_launch_count": 1,
      "target_occurrence_within_iteration": 0,
      "concurrency_policy": "ncu_serialized_target_kernel",
      "deterministic_reproducer_required": true
    },
    "metric_registry_requirement": {
      "registry_id": "h200-ncu-stable-metrics",
      "version": "1",
      "digest": "<64 lowercase hex>"
    },
    "metric_requirements": [
      {
        "name": "dram_read_bytes",
        "semantic_definition_id": "h200.dram.data_bytes.read.v1",
        "capability": "memory_counters",
        "requirement": "required"
      },
      {
        "name": "dram_write_bytes",
        "semantic_definition_id": "h200.dram.data_bytes.write.v1",
        "capability": "memory_counters",
        "requirement": "required"
      },
      {
        "name": "l2_data_request_bytes",
        "semantic_definition_id": "h200.l2.data_request_bytes.v1",
        "capability": "memory_counters",
        "requirement": "required"
      },
      {
        "name": "l2_data_hit_rate_of_l1tex_data_misses",
        "semantic_definition_id": "h200.l2.data_hit_rate_of_l1tex_data_misses.v1",
        "capability": "memory_counters",
        "requirement": "required"
      },
      {
        "name": "tensor_pipe_active_ratio",
        "semantic_definition_id": "h200.sm.tensor_pipe_active_per_active_cycle.v1",
        "capability": "resource_counters",
        "requirement": "required"
      },
      {
        "name": "barrier_stall_ratio_per_warp_stall_sample",
        "semantic_definition_id": "h200.smsp.barrier_stall_per_warp_stall_sample.v1",
        "capability": "resource_counters",
        "requirement": "optional"
      }
    ],
    "target_sm_clock_mhz": 1500,
    "target_memory_clock_mhz": 3201,
    "clock_tolerance_mhz": 15
  },
  "request_digest": "<由除本字段外的规范化 JSON 计算>"
}
```

规则：

- `mode` 只能是 `runtime_only` 或 `cross_calibration`；
- `runtime_only` 的 `model_binding` 必须是 `null`，仍可生成完整 Runtime 报告；
- `cross_calibration` 的 `model_binding` 必须存在，且 `model_request_id` 必须指向带
  `WholeKernelModelReport` 的 request；当前通常是 `native.full_kernel`；
- `semantic_facts_digest` 必须等于模型报告中的同名字段，用于证明运行时观测绑定的是产生该报告的同一份
  Tile 操作和程序事实；
- `collection_subject`、`execution_binding` 和 `measurement_plan` 在两种模式下都必须存在；
- `timing_plan.repeat_count` 只约束 CUPTI timing acquisition；NCU 的目标 launch 数由
  `counter_plan.profiled_launch_count` 单独约束。`counter_plan` 冻结 replay mode、NCU cache/clock control、
  目标在每轮中的 occurrence 和并发策略；实际 `pass_count` 由 Runtime 观测后返回；
- cross-calibration 中 `collection_subject.entry` 的 factory/specialization digest 必须与 `model_binding` 相同；
- typed payload 和 digest 使用 RFC 8785 JSON Canonicalization Scheme（JCS）后计算 SHA-256；摘要输入为除相应
  digest 字段外的完整对象。Unicode、数字和 object key 的表示均以 JCS 为准，不能只约定“键排序”；
- 不允许在 request 中放密码、SSH key、绝对用户目录或任意待执行 shell 字符串；
- 可执行测试由摘要固定的 `reproducer_bundle` 提供，采集程序按已安装 provider 和 `case_id` 调用，不能盲目
  import 任意 module 或执行 JSON 中的命令；
- `reproducer_bundle.sha256` 是实际 wheel/archive 文件的字节 SHA-256；`provider_id` 和 version 必须出现在
  Runtime collector 的版本化 allowlist，不能由 request 临时注册；
- 不能取得 binary 摘要时填 `null`，并在 observation 中说明原因；
- `input_identity_sha256` 由 generator、版本、seed、输入形状、dtype、strides、layout、标量参数和数据文件摘要等
  稳定内容计算，不包含指针地址。输入内容会影响控制流或稀疏结构时，必须保存数据文件摘要或可完全重放的生成器参数。
- `input_identity_sha256` 的输入对象就是 `input_manifest` 中除该摘要字段外的完整内容；输入描述不能放在该对象之外，
  `identity_projection_id` 冻结这一投影算法；
- `target_launch_identity_sha256` 使用实际 compiled name、binary/device source 摘要、input identity、device UUID、
  grid、block、cluster 和 dynamic shared memory 等跨进程稳定字段按 JCS 计算；每个 acquisition 必须独立计算，
  不能从 expected launch 直接回显。grid ID、correlation ID、context ID 和 stream ID 只作为单次 sample 身份，
  不进入跨进程 launch digest。
- request 要求 counters capability 时，至少要有一个 metric requirement；每个 required counter capability 必须
  至少由一项 `required` metric 覆盖，不能只列 optional metric。
- 每项 metric requirement 的 `capability` 必须等于 `kernel_timing` 之外的一项 requested capability，并与
  metric registry 中该 semantic definition 的唯一 capability 相同。这样 validator 可以机械验证示例中
  DRAM/L2 覆盖 `memory_counters`、tensor pipe 覆盖 `resource_counters`；
- `metric_registry_requirement` 固定 registry 的 ID、版本和摘要；Runtime 返回的每项 metric 必须同时匹配 request
  中的稳定名称和 `semantic_definition_id`。名称相同但语义定义不同等同于 unavailable，不能参与 complete 判定。

## 6. `runtime-observation.json`

Runtime 返回的主文件建议冻结为：

```json
{
  "schema_version": "tilesight-for-tilelang-runtime-observation/1",
  "observation_id": "runtime.gemm_1024_fp16.h200.0001",
  "session_id": "session.h200.0001",
  "status": "complete",
  "measurement_request_digest": "<request_digest>",
  "executed_subject": {
    "provider_id": "tileops-official-tests",
    "provider_version": "<实际加载的 git revision or release>",
    "reproducer_bundle_sha256": "<实际加载的 wheel/archive 字节摘要>",
    "case_id": "gemm_1024_fp16",
    "factory_args_sha256": "<从实际 typed 参数重算的 JCS 摘要>",
    "specialization_sha256": "<从实际 specialization 重算的 JCS 摘要>",
    "input_identity_sha256": "<从实际 input manifest 重算的 JCS 摘要>"
  },
  "kernel": {
    "compiled_kernel_name": "main_kernel",
    "binary_sha256": "<运行文件实际摘要或 null>",
    "device_source_sha256": "<实际摘要或 null>",
    "input_identity_sha256": "<实际输入清单摘要>",
    "compilation_identity": {
      "tilelang_version": "0.1.12",
      "tilelang_commit": "<实际 git revision>",
      "tvm_version": "<实际 version>",
      "cuda_toolkit_version": "<实际 version>",
      "target_arch": "sm_90a",
      "compile_options_sha256": "<实际摘要>"
    },
    "launch": {
      "grid": [64, 1, 1],
      "block": [256, 1, 1],
      "cluster": null,
      "dynamic_smem_bytes": 0,
      "stream_count": 1
    }
  },
  "device": {
    "name": "NVIDIA H200",
    "uuid": "GPU-...",
    "compute_capability": [9, 0],
    "sm_count": 132,
    "driver_version": "...",
    "cuda_runtime_version": "...",
    "cuda_toolkit_version": "..."
  },
  "acquisitions": [
    {
      "acquisition_id": "timing.cupti.0001",
      "kind": "timing_run",
      "status": "complete",
      "tool": {"name": "cupti", "version": "..."},
      "target_launch_identity_sha256": "<actual launch identity digest>",
      "conditions": {
        "clock_control": "external",
        "observed_sm_clock_mhz": {"minimum": 1500, "median": 1500, "maximum": 1500},
        "observed_memory_clock_mhz": {"minimum": 3201, "median": 3201, "maximum": 3201},
        "cache_preparation": {
          "policy": "same_address_warmup",
          "warmup_launches": 20,
          "l2_flush_between_launches": false,
          "rotate_buffer_bytes": 0
        },
        "concurrency_policy": "isolated_single_stream",
        "process_isolation": true,
        "device_exclusive": true
      },
      "artifact_refs": ["artifact.cupti_activity"]
    },
    {
      "acquisition_id": "counter.ncu.0001",
      "kind": "counter_session",
      "status": "complete",
      "tool": {"name": "ncu", "version": "..."},
      "target_launch_identity_sha256": "<actual launch identity digest>",
      "conditions": {
        "clock_control": "none_external_lock_retained",
        "observed_sm_clock_mhz": {"minimum": 1500, "median": 1500, "maximum": 1500},
        "observed_memory_clock_mhz": {"minimum": 3201, "median": 3201, "maximum": 3201},
        "cache_preparation": {
          "policy": "same_address_warmup",
          "warmup_launches": 20,
          "l2_flush_between_launches": false,
          "rotate_buffer_bytes": 0
        },
        "concurrency_policy": "ncu_serialized_target_kernel"
      },
      "tool_controls": {
        "ncu_clock_control": "none",
        "ncu_cache_control": "none",
        "l2_flush_between_application_replays": false
      },
      "replay": {
        "mode": "application",
        "pass_count": 3,
        "profiled_launch_count": 1,
        "target_occurrence_within_iteration": 0,
        "deterministic_reproducer_required": true
      },
      "pass_groups": [
        {
          "pass_group_id": "counter.ncu.0001.pass.0",
          "metric_names": ["dram_read_bytes", "dram_write_bytes"]
        },
        {
          "pass_group_id": "counter.ncu.0001.pass.1",
          "metric_names": [
            "l2_data_request_bytes",
            "l2_data_hit_rate_of_l1tex_data_misses"
          ]
        },
        {
          "pass_group_id": "counter.ncu.0001.pass.2",
          "metric_names": ["tensor_pipe_active_ratio"]
        }
      ],
      "artifact_refs": ["artifact.ncu_report", "artifact.ncu_csv"]
    }
  ],
  "timing": {
    "status": "complete",
    "canonical_metric": "device_kernel_duration_s",
    "canonical_source": "cupti_activity",
    "acquisition_id": "timing.cupti.0001",
    "samples": [
      {
        "iteration": 0,
        "capture_id": "capture.0001",
        "occurrence_within_iteration": 0,
        "global_launch_ordinal": 0,
        "device_id": 0,
        "context_id": 1,
        "stream_id": 7,
        "grid_id": 42,
        "driver_correlation_id": 1234,
        "runtime_correlation_id": 1233,
        "start_ns": 100000,
        "end_ns": 112300,
        "duration_s": 0.0000123,
        "included": true,
        "exclusion_reason": null
      },
      {
        "iteration": 1,
        "capture_id": "capture.0001",
        "occurrence_within_iteration": 0,
        "global_launch_ordinal": 1,
        "device_id": 0,
        "context_id": 1,
        "stream_id": 7,
        "grid_id": 43,
        "driver_correlation_id": 1236,
        "runtime_correlation_id": 1235,
        "start_ns": 200000,
        "end_ns": 212500,
        "duration_s": 0.0000125,
        "included": true,
        "exclusion_reason": null
      }
    ],
    "statistic": "median",
    "value_s": 0.0000124,
    "dispersion": {
      "kind": "median_absolute_deviation",
      "value_s": 0.0000001
    },
    "warmup_launches": 20,
    "repeat_count": 2,
    "alternate_measurements": [
      {
        "source": "ncu",
        "metric_name": "gpu__time_duration.sum",
        "acquisition_id": "counter.ncu.0001",
        "pass_group_id": "counter.ncu.0001.pass.0",
        "provenance": "ncu_workload_duration",
        "value_s": 0.0000125
      }
    ]
  },
  "counters": {
    "status": "complete",
    "registry_id": "h200-ncu-stable-metrics",
    "registry_version": "1",
    "registry_digest": "<64 lowercase hex>",
    "acquisition_ids": ["counter.ncu.0001"],
    "metrics": [
      {
        "name": "dram_read_bytes",
        "semantic_definition_id": "h200.dram.data_bytes.read.v1",
        "acquisition_id": "counter.ncu.0001",
        "pass_group_id": "counter.ncu.0001.pass.0",
        "mapping_rule_id": "ncu.h200.dram_read_bytes.v1",
        "mapping_registry_digest": "<与 registry_digest 相同>",
        "availability": "measured",
        "value": 4194304,
        "unit": "bytes",
        "scope": "kernel",
        "aggregation": "sum_over_target_launch",
        "statistic": "single_profiled_launch",
        "samples": [4194304],
        "raw_metric_names": ["<actual NCU metric>"],
        "unavailable_reason": null
      },
      {
        "name": "dram_write_bytes",
        "semantic_definition_id": "h200.dram.data_bytes.write.v1",
        "acquisition_id": "counter.ncu.0001",
        "pass_group_id": "counter.ncu.0001.pass.0",
        "mapping_rule_id": "ncu.h200.dram_write_bytes.v1",
        "mapping_registry_digest": "<与 registry_digest 相同>",
        "availability": "measured",
        "value": 2097152,
        "unit": "bytes",
        "scope": "kernel",
        "aggregation": "sum_over_target_launch",
        "statistic": "single_profiled_launch",
        "samples": [2097152],
        "raw_metric_names": ["<actual NCU metric>"],
        "unavailable_reason": null
      },
      {
        "name": "l2_data_request_bytes",
        "semantic_definition_id": "h200.l2.data_request_bytes.v1",
        "acquisition_id": "counter.ncu.0001",
        "pass_group_id": "counter.ncu.0001.pass.1",
        "mapping_rule_id": "ncu.h200.l2_data_request_bytes.v1",
        "mapping_registry_digest": "<与 registry_digest 相同>",
        "availability": "measured",
        "value": 6291456,
        "unit": "bytes",
        "scope": "kernel",
        "aggregation": "sum_over_target_launch",
        "statistic": "single_profiled_launch",
        "samples": [6291456],
        "raw_metric_names": ["<actual NCU metric>"],
        "unavailable_reason": null
      },
      {
        "name": "l2_data_hit_rate_of_l1tex_data_misses",
        "semantic_definition_id": "h200.l2.data_hit_rate_of_l1tex_data_misses.v1",
        "acquisition_id": "counter.ncu.0001",
        "pass_group_id": "counter.ncu.0001.pass.1",
        "mapping_rule_id": "ncu.h200.l2_data_hit_rate.v1",
        "mapping_registry_digest": "<与 registry_digest 相同>",
        "availability": "measured",
        "value": 0.75,
        "unit": "ratio",
        "scope": "kernel",
        "aggregation": "ratio_over_target_launch",
        "statistic": "single_profiled_launch",
        "samples": [0.75],
        "raw_metric_names": ["<actual NCU numerator>", "<actual NCU denominator>"],
        "unavailable_reason": null
      },
      {
        "name": "tensor_pipe_active_ratio",
        "semantic_definition_id": "h200.sm.tensor_pipe_active_per_active_cycle.v1",
        "acquisition_id": "counter.ncu.0001",
        "pass_group_id": "counter.ncu.0001.pass.2",
        "mapping_rule_id": "ncu.h200.tensor_pipe_active.v1",
        "mapping_registry_digest": "<与 registry_digest 相同>",
        "availability": "measured",
        "value": 0.82,
        "unit": "ratio",
        "scope": "kernel",
        "aggregation": "ratio_over_target_launch",
        "statistic": "single_profiled_launch",
        "samples": [0.82],
        "raw_metric_names": ["<actual NCU metric>"],
        "unavailable_reason": null
      },
      {
        "name": "barrier_stall_ratio_per_warp_stall_sample",
        "semantic_definition_id": "h200.smsp.barrier_stall_per_warp_stall_sample.v1",
        "acquisition_id": "counter.ncu.0001",
        "pass_group_id": null,
        "mapping_rule_id": "ncu.h200.barrier_stall.v1",
        "mapping_registry_digest": "<与 registry_digest 相同>",
        "availability": "unavailable",
        "value": null,
        "unit": "ratio",
        "scope": "kernel",
        "aggregation": "ratio_over_target_launch",
        "statistic": "single_profiled_launch",
        "samples": [],
        "raw_metric_names": [],
        "unavailable_reason": "not exposed by the approved H200 mapping"
      }
    ]
  },
  "artifacts": [
    {
      "artifact_id": "artifact.cupti_activity",
      "kind": "cupti_activity",
      "relative_path": "raw/cupti-activity.json",
      "media_type": "application/json",
      "sha256": "<64 lowercase hex>"
    },
    {
      "artifact_id": "artifact.ncu_report",
      "kind": "ncu_report",
      "relative_path": "raw/profile.ncu-rep",
      "media_type": "application/octet-stream",
      "sha256": "<64 lowercase hex>"
    },
    {
      "artifact_id": "artifact.ncu_csv",
      "kind": "ncu_csv",
      "relative_path": "raw/ncu.csv",
      "media_type": "text/csv",
      "sha256": "<64 lowercase hex>"
    }
  ],
  "artifact_index": {
    "relative_path": "metadata/artifact-index.json",
    "sha256": "<64 lowercase hex>"
  },
  "diagnostics": [],
  "observation_digest": "<由除本字段外的规范化 JSON 计算>"
}
```

### 6.1 状态

顶层 `status` 只能是：

- `complete`：request 要求的能力全部完成；
- `partial`：至少得到身份和一部分有效数据，但某些要求的指标没有取得；
- `failed`：未能可靠测量目标 kernel。

`timing.status` 和 `counters.status` 分别使用 `complete`、`partial`、`failed`、`not_requested`。后置条件如下：

| 对象 | `complete` | `partial` | `failed` | `not_requested` |
|---|---|---|---|---|
| timing | 所有要求的样本存在，统计量可重算 | 有有效样本，但数量或辅助要求未满足 | 没有可用 CUPTI 样本 | request 未要求 timing |
| counters | 所有 `required` metric 为 measured；optional 可 unavailable | 至少一个 required metric unavailable，但已有有效指标 | NCU session 没有产生任何可信指标 | request 未要求 counters |

顶层 `complete` 要求 request 中所有 required capability 的子对象都是 `complete`；只要至少一个有效子对象且存在
required 缺口就是 `partial`；身份无法建立或所有 required capability 都失败时是 `failed`。计数器失败不能抹掉
已经有效的 CUPTI 时间；时间失败也不能用 NCU replay 时间静默冒充 CUPTI 时间。

`unmatched`、`matched` 和 `rejected` 是后续 comparison 的状态，不是 observation 的采集状态。

`executed_subject` 不是 request 的回显。Runtime 必须从实际加载的 provider/bundle、实际传给 factory 的 typed
参数、实际 specialization 和实际输入清单重新计算其中各字段。collector 不能用 request 中的值填充该对象；
matcher 必须把它逐项与 `collection_subject` 比较。即使是 `runtime_only`，也必须借此证明采集的是请求的案例。

### 6.2 时间口径

`device_kernel_duration_s` 是从 GPU 上 kernel activity 开始到结束的时间：

- 不含 Python 数据准备；
- 不含 CPU dispatch；
- 不含其他 kernel；
- 不含模型中的 `launch_s` 和 `host_dispatch_s`；
- 单位固定为秒；
- 完整保留所有原始样本以及样本是否参与统计。

每个样本还必须保存 capture、device、context、stream、grid、driver/runtime correlation、start/end timestamp。
`duration_s` 必须等于 `(end_ns - start_ns) / 1e9`。排除样本时 `included=false` 且必须给
`exclusion_reason`；不允许先删除异常样本再生成 JSON。
`occurrence_within_iteration` 表示目标 launch 在一次 workload iteration 内第几次出现，从零开始；本轮只接受
request 指定的单一值。`global_launch_ordinal` 只是采集文件内的审计序号，不能用于跨进程身份匹配。
这些字段来自 CUPTI kernel activity record；start/end 和 driver/runtime correlation 的定义见 NVIDIA
[CUPTI ActivityKernel 文档](https://docs.nvidia.com/cupti/api/structCUpti__ActivityKernel.html)。

CUPTI Activity 是本项目完整 kernel 时间的正式来源。NCU 中的 GPU duration 可以作为交叉检查，但 NCU replay
和采集开销不能改变正式时间字段。若以后允许其他正式来源，必须升级契约或在版本化 registry 中增加来源。

CUPTI timing 和 NCU counters 必须属于不同的 `acquisition`。每个 acquisition 独立保存 launch 身份、频率、
cache preparation、并发条件和 artifact。NCU 可能需要多个 replay pass，而且默认 cache control、clock control
和 launch serialization 会改变实验条件；因此不能把一套全局 `conditions` 同时套在两种采集上。锁频 H200
的 NCU 采集使用外部锁频，并显式记录 `--clock-control none`。需要保留应用预热 cache 时，优先采用可重放的
application replay 并显式记录 `--cache-control none`。背景依据见 NVIDIA
[Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)。

### 6.3 原始文件

- `relative_path` 必须位于 observation 目录内，不能使用绝对路径或 `..`；
- 每个文件必须有 SHA-256；
- 原始文件生成后只读保存，整理程序不能回写；
- stdout/stderr 可以保存，但不能作为结构化状态或 error code 的唯一来源；
- `.ncu-rep` 用于人工审计和重新生成规范化指标，本项目不直接解析它。

导入器必须拒绝 symlink、junction 和其他 reparse point；路径 resolve 后仍须位于 observation 根目录。解析前先
检查允许的文件数量、单文件大小、总大小、声明大小和 SHA-256，再按媒体类型调用受限解析器。导入器永不执行、
动态加载或自动打开 artifact。`artifact-index.json` 枚举除自身以外的所有文件；它自己的摘要由
`runtime-observation.json` 引用，从而避免自包含摘要循环。
文件数、单文件和总大小上限由版本化 `RuntimeArtifactImportPolicy` 定义并随导入报告保存，不能散落成不同入口
各自的常量。

## 7. 规范化硬件指标

NCU 的原始 metric 名称可能随版本变化。Runtime 需要维护一张版本化的映射表，把原始名称、单位和公式转换成
下面的稳定名称。每项指标都必须带：

```json
{
  "name": "dram_read_bytes",
  "semantic_definition_id": "h200.dram.data_bytes.read.v1",
  "acquisition_id": "counter.ncu.0001",
  "pass_group_id": "counter.ncu.0001.pass.0",
  "mapping_rule_id": "ncu.h200.dram_read_bytes.v1",
  "mapping_registry_digest": "<64 lowercase hex>",
  "availability": "measured",
  "value": 123456,
  "unit": "bytes",
  "scope": "kernel",
  "aggregation": "sum_over_target_launch",
  "statistic": "single_profiled_launch",
  "samples": [123456],
  "raw_metric_names": ["<actual NCU metric>"],
  "unavailable_reason": null
}
```

`ratio` 一律使用 `[0, 1]`，不能混用百分数。字节数必须说明由 byte counter 直接取得，还是由 sector 数乘 sector
大小得到。公式不放在自由文本里，而放在 `mapping_rule_id` 指向的版本化规则中。semantic definition 冻结
client、address space、read/write/atomic 范围、聚合方法和 ratio 分母。

`availability=measured` 时 value 必须有限、samples 非空、acquisition/pass/mapping 引用都存在；
`availability=unavailable` 时 value 为 `null`、samples 为空、`unavailable_reason` 非空，不能填零。
metric 的 acquisition、pass group、mapping rule、registry digest 和 semantic definition 必须形成闭合引用；任何一项
不匹配 request 或 registry 时，该 metric 必须降为 unavailable。可选指标 unavailable 不影响 counters complete，
required 指标 unavailable 则 counters 只能是 partial 或 failed。

### 7.1 候选稳定指标

| 稳定名称 | 单位 | 用途 |
|---|---|---|
| `dram_read_bytes` | bytes | 与模型显存读取量比较 |
| `dram_write_bytes` | bytes | 与模型显存写入量比较 |
| `l2_data_request_bytes` | bytes | 与模型 L2 请求量比较 |
| `l2_data_hit_rate_of_l1tex_data_misses` | ratio | 在 client 与读写范围匹配时，与模型 L2 命中率比较 |
| `l1tex_data_hit_rate` | ratio | 单独报告 NVIDIA L1/TEX；不直接等同模型 L1.5 |
| `tensor_pipe_active_ratio` | ratio | 判断 tensor compute 活跃程度 |
| `cuda_pipe_active_ratio` | ratio | 判断普通 CUDA core 活跃程度 |
| `dram_bandwidth_utilization_ratio` | ratio | 判断显存带宽是否接近上限 |
| `l2_bandwidth_utilization_ratio` | ratio | 判断 L2 服务是否接近上限 |
| `sm_active_ratio` | ratio | 判断 kernel 期间 SM 是否活跃 |
| `achieved_occupancy_ratio` | ratio | 与模型 CTA residency 和资源闲置对照 |
| `active_warps_per_sm` | count | 辅助解释 occupancy |
| `warp_execution_efficiency_ratio` | ratio | 辅助判断 CTA 内线程负载不均 |
| `branch_efficiency_ratio` | ratio | 辅助判断数据相关分支发散 |
| `barrier_stall_ratio_per_warp_stall_sample` | ratio | 在冻结分母后辅助解释同步限制 |
| `memory_dependency_stall_ratio_per_warp_stall_sample` | ratio | 在冻结分母后辅助解释访存依赖限制 |

这张表是 H200 registry 的候选清单，不表示这些名称已经由当前 NCU 版本证明可构造。Stage 1 先在实际 H200 上
运行 `ncu --query-metrics` 和最小 profile，为每项冻结 semantic definition、mapping rule 和可用性。request 再将
具体指标标成 `required` 或 `optional`；是否 complete 完全由该 request 决定，不能由表格标题暗示。

### 7.2 口径限制

- Runtime 指标当前都是完整 kernel 聚合值；
- NCU 的 L2 指标必须由 semantic definition 明确 client、data/instruction、read/write/atomic 和分母；
- 模型的逐访问命中率不能直接与完整 kernel 的 NCU 命中率逐项比较；比较层先按请求字节生成模型聚合值；
- 模型 L1.5 是 TileSight 的逻辑层，NVIDIA L1/TEX 是实际硬件层；两者只能并列展示，除非未来有单独证明；
- 一个 NCU 指标若同时包含模型未覆盖的流量，只能展示，不能进入数值差异；
- 多个 replay pass 取得的指标必须记录 replay 模式和 pass 数量。

### 7.3 Cache 与流量比较资格

每一项 cache/traffic comparison 必须单独通过以下检查：

1. 模型值已经按 region multiplicity、grid、wave 和循环次数汇总为 `full_grid`，不能拿单 CTA/单轮值比较；
2. 模型 cache initial state 与对应 NCU acquisition 的结构化 cache preparation 相容；
3. model/runtime 的 client set、address space、read/write/atomic 范围和 sector/byte 口径相容；
4. ratio 的 numerator/denominator 必须来自同一 pass group；只有 registry 中预先登记并证明 deterministic replay
   可复现的 cross-pass derivation 才能例外，且 observation 必须引用该 mapping rule；
5. observation 的输入、launch 和 binary 已匹配。

比较结果保存 `eligibility=eligible|ineligible` 和逐条 reason。`ineligible` 时仍可并列展示两个值，但不得计算
误差、放大率差或“模型命中率偏差”。Cache policy 使用结构化枚举：

- `same_address_warmup`：同一地址、同一 workload 预热；
- `rotate_buffer_streaming`：每轮换到不复用的地址，并记录 buffer 总量；
- `explicit_l2_flush`：每轮前执行已记录的 L2 flush 方法；
- `application_state`：保留应用前序 kernel 形成的 cache 状态；
- `uncontrolled`：状态未知，只允许展示，不允许 cache 数值比较。

当前 `RequestMemoryAnalysis` 已保存请求级 cache/traffic 结果，但还没有冻结一份可证明包含所有 region
multiplicity、循环次数、grid 和 wave 的 `full_grid` 聚合对象。因此 comparison 实施前必须新增这一纯聚合投影及
其证据。该投影还必须保存 `initial_state_policy`、对应模型证据引用和 aggregation context digest；在此之前，NCU
和模型 cache 数值只能并列展示，不能计算偏差。

## 8. 身份匹配与拒绝规则

本项目导入 observation 后按以下顺序检查：

1. JSON schema、字段类型、单位、数值范围和摘要；
2. `measurement_request_digest`，以及 `executed_subject` 中实际 reproducer bundle、provider、case、typed 参数、
   specialization 和输入清单摘要；
3. `cross_calibration` 模式下再检查 `model_report_digest`、`model_evidence_digest`、`semantic_facts_digest`、`model_request_id`、
   PrimFunc、source、factory 参数和 specialization；
4. 实际 device UUID、H200 型号和 compute capability；
5. binary 摘要；没有 binary 时检查 device source 以及完整 compilation identity，并明确降低身份强度；
6. compiled kernel name 与实际 grid、block、cluster、dynamic shared memory；
7. 每个 acquisition 及 CUPTI 每个样本是否只命中目标 launch；
8. 每个 acquisition 的频率、cache、replay 和并发条件是否分别满足 request。

以下情况不得生成模型误差或折算 phase 时间：

- binary/device source 与模型不一致；
- 输入、shape 或 specialization 不一致；
- 目标 launch 不唯一；
- grid/block/cluster 不一致且没有经过批准的动态原因；
- device UUID 或架构不满足 request；
- CUPTI 样本混入其他 kernel；
- observation 引用的模型报告不存在或摘要不同。

拒绝不会删除 observation。Runtime-only 报告仍可消费已验证观测；cross-calibration 报告把它保留为
`unmatched` 或 `rejected` 证据，并给出稳定 diagnostic code。

`comparison.match_strength` 只能是：

- `exact_binary`：实际 binary 摘要与模型绑定完全相等；允许数值比较；
- `qualified_device_source`：binary 至少一侧不可得，但 device source、TileLang/TVM/CUDA toolkit 版本、目标架构、
  编译选项摘要、输入和 launch 都完全相等；允许数值比较，但报告必须显著标注身份强度降低；
- `unmatched`：以上条件均不成立；只保留双方事实，不计算误差、phase 折算或 cache 差异。

只有 source 文件摘要相同不足以达到 `qualified_device_source`。任何编译身份字段缺失或不一致都必须是
`unmatched`；不能用 kernel 名称或形状近似匹配。

建议的错误码至少包括：

- `RUNTIME_SCHEMA_INVALID`
- `RUNTIME_REQUEST_MISMATCH`
- `RUNTIME_KERNEL_NOT_FOUND`
- `RUNTIME_KERNEL_AMBIGUOUS`
- `RUNTIME_KERNEL_IDENTITY_MISMATCH`
- `RUNTIME_LAUNCH_MISMATCH`
- `RUNTIME_DEVICE_MISMATCH`
- `RUNTIME_TIMING_UNAVAILABLE`
- `RUNTIME_COUNTER_UNAVAILABLE`
- `RUNTIME_TOOL_FAILED`
- `RUNTIME_TIMEOUT`
- `RUNTIME_RESOURCE_EXHAUSTED`
- `RUNTIME_ARTIFACT_INVALID`

错误码由交换契约拥有，不直接暴露 NCU/CUPTI 的易变错误字符串。每条 diagnostic 使用：

```json
{
  "code": "RUNTIME_COUNTER_UNAVAILABLE",
  "boundary": "runtime.counter.collect",
  "severity": "warning",
  "message": "stable metric is unavailable",
  "details": {"metric_name": "...", "reason": "..."},
  "artifact_refs": ["artifact.ncu_report"]
}
```

`boundary` 是开放且带命名层级的字符串，不是封闭 enum；`code` 属于本契约的版本化集合；`details` 只允许
JSON 标量、数组和对象，并受深度、键数和字符串长度限制。原始工具错误保存在 bounded details 和日志。

## 9. 模型与实测怎样组合

### 9.1 数据结构边界

Runtime 数据不写进 `ModelPerformanceReport`，也不修改已经生成的模型结论。未来顶层报告包含三个并列对象：

```text
AdapterProfileReport
├─ model_performance
├─ runtime_observations
└─ comparison
```

- `model_performance`：模型事实、TileSight 结果和模型诊断；
- `runtime_observations`：经过校验的 Runtime 直接观测；
- `comparison`：身份匹配、误差、折算 phase 数值和交叉诊断。

`runtime_only` 只生成 `runtime_observations`，不生成 `model_performance` 或 `comparison`；`cross_calibration` 读取
一份已经存在且摘要匹配的 `model_performance`，再生成 `runtime_observations` 和 `comparison`。这样可以单独使用
模型报告，也可以在没有 TileLang/TIR 的机器上只检查 Runtime JSON。

### 9.2 完整 kernel 时间误差

CUPTI 时间对应模型的 `WholeKernelModelReport.kernel_body_s`，不是 `total_s`：

```text
measured_kernel_s = runtime timing.value_s
modeled_kernel_s  = whole_kernel.kernel_body_s

signed_error_ratio = (modeled_kernel_s - measured_kernel_s) / measured_kernel_s
absolute_error_ratio = abs(signed_error_ratio)
speed_ratio = measured_kernel_s / modeled_kernel_s
```

`launch_s` 和 `host_dispatch_s` 没有 Runtime 对应值时继续单独显示，不混进 CUPTI 误差。

### 9.3 折算 phase 时间

当且仅当身份匹配、存在完整 kernel 模型时间且 `modeled_kernel_s > 0` 时：

```text
scale = measured_kernel_s / modeled_kernel_s

allocated phase latency = modeled phase latency × scale
allocated resource service time = modeled resource service time × scale
allocated periodic II = modeled periodic II × scale
allocated timeline offset = modeled timeline offset × scale
```

折算结果只放在 comparison 的 `AllocatedPhaseView` 中，不写入当前只允许 modeled metric 的
`PerformanceDiagnosis.observed_values`：

```json
{
  "observation_id": "runtime.gemm_1024_fp16.h200.0001",
  "match_strength": "exact_binary",
  "basis": {
    "full_native_request_id": "native.full_kernel",
    "modeled_kernel_body_s": 0.0000100,
    "measured_kernel_s": 0.0000124,
    "scale": 1.24
  },
  "target": {
    "request_id": "periodic.primary",
    "phase_id": "phase.operation.0001",
    "context_digest": "<exact phase timing context>",
    "periodic_region_id": "schedule.loop.loop.0005",
    "selected_schedule_evidence_digest": "<TileSight witness digest>"
  },
  "modeled_latency_s": 0.0000010,
  "allocated_latency_s": 0.00000124,
  "source": "allocated_from_kernel_measurement"
}
```

每条结果必须明确：用哪个 full-native request 作为缩放依据，缩放哪个 request/phase/context，以及采用哪个
selected schedule witness。不能把 full-wave、tail-wave、steady-state 等不同 context 的时间混在一起。只有带
selected schedule witness 的 offset 才能缩放。

这些字段的 source 必须是 `allocated_from_kernel_measurement`。它们保留模型图中的相对次序与重叠，只把时间轴
整体伸缩。由于 phase 可能重叠，各 phase latency 相加不要求等于完整 kernel 时间。折算后的 periodic II 字段名
必须是 `allocated_periodic_ii_s`，只能称为“按完整 kernel 时间同比缩放的展示值”，不能称为 measured II。
报告必须写明：

> 该 phase 数值由完整 kernel 的 CUPTI 时间按模型比例换算，不是 CUPTI 或 NCU 直接测得的 phase 时间。

如果只有 periodic II、没有 `WholeKernelModelReport`，observation 仍可保存，但不能计算模型误差和比例换算。

### 9.4 硬件计数器比较

计数器只在相同 scope 下比较：

- 模型完整 kernel 显存字节数 ↔ NCU 完整 kernel DRAM 字节数；
- 模型完整 kernel L2 请求字节数 ↔ NCU 完整 kernel L2 data request 字节数；
- 模型按字节加权的缓存命中率 ↔ NCU 完整 kernel data hit rate；
- 模型完整网格/尾波与 residency ↔ 实际 launch、occupancy 和 SM active；
- 模型周期资源限制 ↔ NCU 完整 kernel 的资源活跃度和 stall，作为支持或反证，不伪装成 phase 指标。

## 10. 六类性能问题需要哪些 Runtime 数据

| 性能问题 | 模型报告提供 | Runtime 最少提供 | 合并方法 | 本轮覆盖等级 | 无法直接声称的内容 |
|---|---|---|---|---|---|
| Tile pipeline 瓶颈 | phase cost、依赖、resource/recurrence/credit bound、selected II | CUPTI kernel 时间；tensor/CUDA/带宽利用率和 barrier/memory stall | 展示模型关键限制、折算 phase 时间，并用 kernel 聚合计数器支持或质疑 | 间接 | NCU 直接测得某个 phase 的时间 |
| 跨层级搬运异常 | payload、L1.5/L2/DDR 预测字节数和放大率 | DRAM read/write、L2 data request bytes | 仅在 full-grid 和口径相容时比较完整 kernel 字节数 | kernel 聚合直接对照；phase 间接 | 某个 phase 的 NCU 字节数 |
| 缓存利用异常 | 逐访问预测与按字节聚合的 L2/DDR 结果 | L1/TEX、L2 data hit rate 与 DRAM 流量 | 仅在 cache state 和分母相容时比较完整 kernel 聚合值 | kernel 聚合直接对照；逐访问未覆盖 | 把完整 kernel hit rate 分摊成逐访问 hit rate |
| 计算-IO 重叠失败 | selected schedule、phase/resource 时间区间、模型 overlap ratio | tensor/CUDA、DRAM/L2 活跃度和 memory-dependency stall | 报告模型 overlap；Runtime 指标只作 kernel 级支持证据 | 间接 | NCU 已直接还原 phase 重叠时间线或“实际重叠程度” |
| 负载不均 | grid、CTA residency、wave、tail、模型 SM 利用 | 实际 grid/block/cluster、SM active、occupancy、active warps、warp/branch efficiency | 校验 launch；报告 SM 尾波和 CTA 发散迹象 | 间接；per-SM 未覆盖 | 没有 per-SM 数据时声称具体哪个 SM 更慢 |
| 模型预测偏差 | `kernel_body_s`、模型证据摘要 | CUPTI `device_kernel_duration_s`、样本离散度 | 计算有符号和绝对误差；关联模型和 Runtime 版本 | 直接 | 用该差异自动改写定标表 |

本轮是可交付的简化路线，但不能由技术文档自行把它等同于协议表 4 所写的硬件计数器/事件按 tile pipeline
直接归集，也不能把模型 overlap 称为协议表 5 的“实际重叠程度”。正式验收前，需求方需要书面接受上表的
直接、间接和未覆盖口径；若要求 phase 级直接硬件 trace，应另立插桩或时间采样项目，不能偷换当前字段含义。

## 11. Runtime 交付目录

每个 observation 建议使用以下可移动目录：

```text
runtime.gemm_1024_fp16.h200.0001/
├─ measurement-request.json
├─ runtime-observation.json
├─ session-manifest.json
├─ raw/
│  ├─ cupti-activity.json
│  ├─ profile.ncu-rep
│  ├─ ncu.csv
│  ├─ collector.stdout.log
│  └─ collector.stderr.log
├─ metadata/
│  ├─ environment.json
│  ├─ input-manifest.json
│  ├─ ncu-metric-mapping.json
│  └─ artifact-index.json
└─ README.md
```

`artifact-index.json` 只列出 `raw/` 和 `metadata/` 中除自身以外的 sidecar 文件，不纳入 request、observation
和 session 三个 envelope；`runtime-observation.json` 再引用 index 的摘要。这样不存在互相包含摘要的循环。
目录复制到另一台机器后，所有相对引用仍应有效。

`session-manifest.json` 用来满足 session 级元数据和多次采集归组，至少保存：`session_id`、开始/结束 UTC、
host 与容器身份、device UUID、collector 版本、measurement request digest、`(observation_id,
observation_digest)`、acquisition IDs、
采集顺序和 session digest。同一 observation 中 CUPTI 与 NCU 来自不同进程或不同时间时，session manifest
必须保留各 acquisition 的独立时间范围，不能伪装成一次同时采集。
observation 只引用 `session_id`，不引用 session digest；session manifest 单向引用 observation ID 和 digest，
从而既能验证归组关系，也不会形成摘要循环。

## 12. 谁负责哪些字段

| 内容 | 模型侧 | Runtime 侧 | 比较/报告层 |
|---|---|---|---|
| model report/request/evidence 摘要 | 产生 | 引用 | 校验 |
| PrimFunc、factory 参数、specialization 摘要 | 产生 | 引用 request | 校验 |
| 实际 binary/device source 摘要 | 给出期望值 | 从实际运行对象计算 | 比较 |
| 输入清单和 `input_identity_sha256` | 定义稳定算法与期望 | 从实际输入清单计算 | 比较 |
| 实际 launch 与设备 | 给出期望值 | 采集 | 比较 |
| CUPTI 原始样本与统计 | 不产生 | 产生 | 重新计算并校验 |
| NCU 原始指标与稳定名称映射 | 定义需要的稳定名称 | 维护原始名称映射并产生数值 | 校验单位、范围和公式版本 |
| phase、依赖、II、模型 cache | 产生 | 不修改 | 读取 |
| phase 折算、误差和交叉诊断 | 不预先写入模型 | 不产生 | 产生 |
| HTML/CSV | 产生模型视图 | 可选生成采集摘要 | 生成合并视图 |

## 13. 验证关卡

### Gate 1：无 GPU 的合同检查

- `runtime_only` 的 null model binding 与 `cross_calibration` 的完整 binding 都有正例；
- JCS/UTF-8/SHA-256 在 Python 和至少一个独立实现中产生相同摘要；
- JSON Schema 能接受正例并拒绝缺字段、错误单位、错误摘要和路径越界；
- `value_s`、median 和 MAD 能从原始样本重新计算；
- ratio 超出 `[0, 1]`、负时间和非有限数值必须拒绝；
- observation 和 artifact 摘要计算确定；
- identity mismatch 正例和反例齐全；
- top/timing/counters/metric 状态真值表逐项测试；
- symlink/reparse point、越根路径、摘要错误、文件数和大小超限均被拒绝；
- diagnostic code、boundary、details 限额和 artifact reference 均被校验。

### Gate 2：H200 kernel 时间

- 用一个足够长的 GEMM，CUPTI 只记录目标 kernel；
- 预热、重复、频率和缓存策略与 request 一致；
- 原始 CUPTI 样本可以重新生成 observation；
- 每个样本的 context/stream/grid/correlation/start/end 能回到唯一目标 launch；
- NCU duration 只作交叉检查；差异阈值写在 measurement plan 或验收配置中，不埋在采集代码里。

### Gate 3：H200 计数器

- 先在实际 H200 上通过 `ncu --query-metrics` 和最小 profile 证明每个 stable metric 可构造；
- H200/NCU 版本的 raw metric → stable metric 映射有单独版本、摘要和测试；
- DRAM、L2、cache、compute、occupancy 和 stall 指标逐项说明单位与公式；
- 每个 metric 能回到 acquisition、pass group、semantic definition 和 mapping rule；
- CUPTI timing 与每个 NCU counter session 的 clock/cache/replay 条件分别完整；
- 不可用指标返回 `unavailable`，已取得指标仍然可消费；
- `.ncu-rep`、导出 CSV 和规范化 JSON 摘要互相可追溯。

### Gate 4：模型匹配与拒绝

- 完全匹配的 GEMM observation 能绑定 `native.full_kernel`；
- 修改 binary、specialization、输入摘要、grid 或 device 后必须拒绝 comparison；
- 被拒绝的 observation 仍能在报告中查看原因和原始证据；
- 没有 full-native 结果时不产生伪造的模型误差或 phase 折算。
- phase 折算逐条绑定 basis request、target request/phase/context 和 selected witness；
- full-wave、tail-wave、steady context 的错误混用必须被拒绝。

### Gate 5：合并报告

- JSON、CSV 和 HTML 显示相同的模型值、实测值、误差和 source；
- HTML 明确区分“直接实测”“模型计算”“按完整 kernel 实测折算”；
- 六类问题各自列出模型证据、Runtime 证据、范围和限制；
- 报告明确展示六类问题的 direct、indirect 或 not-covered 等级；
- 缺少某类 counter 时只让对应结论变为证据不足，不破坏其他结论。

### Gate 6：代表性 kernel

至少保存 GEMM、逐元素、归约和 persistent Attention 四类 observation。每类都必须能从原始文件重新生成
JSON；只有同时存在完整 kernel 模型结果的案例才要求误差和 phase 折算。

## 14. 代码目录与产品边界

### 14.1 目标结构

模型分析工具和运行时分析工具是两个可以独立安装、独立执行的产品入口。它们在同一个 Python package 中并列，
共享稳定数据合同，但不能互相调用内部实现。目标结构如下：

```text
src/tilesight_for_tilelang/
├─ contracts/                    # 双方共享且不依赖重型工具的数据合同
│  ├─ measurement_request.py
│  ├─ runtime_observation.py
│  ├─ model_report.py
│  ├─ diagnostics.py
│  └─ identity.py
│
├─ model/                        # 模型分析工具
│  ├─ api.py
│  ├─ tilelang/                  # TIR 获取、语义事实和版本适配
│  ├─ graph/                     # phase、依赖、region 和 periodic 结构
│  ├─ costing/                   # workload、定标和 TileSight 调用
│  ├─ memory/                    # cache 与 traffic 模型
│  ├─ diagnosis/
│  └─ reporting/
│
├─ runtime/                      # 运行时分析工具
│  ├─ api.py
│  ├─ preflight/                 # 运行条件检查，不定义或复制合同 validator
│  ├─ execution/                 # allowlist provider、case 和输入重放
│  ├─ cupti/                     # 正式 kernel 时间采集
│  ├─ ncu/                       # counter 采集与 stable metric 映射
│  ├─ observation/
│  └─ reporting/
│
├─ comparison/                   # 两种结果的唯一汇合位置
│  ├─ api.py
│  ├─ identity_matcher.py
│  ├─ kernel_error.py
│  ├─ phase_allocation.py
│  ├─ counter_comparison.py
│  └─ combined_report.py
│
├─ commands/                     # CLI 子命令，只调用三个公开 API
│  ├─ model.py
│  ├─ runtime.py
│  └─ compare.py
└─ cli.py                        # 保留现有 console script 的薄分发入口
```

这里的“并列”指 `model/` 与 `runtime/` 处于同一层级、互不包含。`contracts/` 是两边共享的交换语言，
`comparison/` 是唯一读取双方结果的模块，不属于任何一侧。

测试、文档和样例采用同样的分组：

```text
tests/
├─ contracts/
├─ model/
├─ runtime/
└─ comparison/

docs/
├─ model/
├─ runtime/
└─ integration/

examples/
├─ model/
├─ runtime/
└─ comparison/
```

生成物默认放在 `artifacts/model/`、`artifacts/runtime/` 和 `artifacts/comparison/`。每个 Runtime observation
内部仍使用第 11 节规定的可移动目录；顶层分组不进入 observation digest。已有 evidence/artifact 不做批量移动，
避免破坏 manifest 和文档引用；只有新生成物采用该结构，旧生成物在对应 manifest 正式迁移时归档。

### 14.2 强制依赖方向

```text
model ───────────┐
runtime ─────────┼──→ contracts
comparison ──────┘

commands ──→ model/api | runtime/api | comparison public API
```

依赖规则为：

1. `contracts/` 不能导入 TileLang、TVM、TileSight、NCU、CUPTI 或三个产品目录；
2. 在本仓库内部，`model/` 只能依赖 `contracts/`，不能导入 `runtime/` 或 `comparison/`；模型所需第三方依赖
   由 `model` extra 声明；
3. 在本仓库内部，`runtime/` 只能依赖 `contracts/`，不能导入 `model/` 或 `comparison/`，也不能导入
   TileLang、TVM、TileSight；Runtime 所需第三方依赖由 `runtime` extra 声明；
4. 在本仓库内部，`comparison/` 只消费 contracts 定义的 model report、measurement request 和 runtime observation，不能导入
   `model/`、`runtime/` 的内部模块；
5. `commands/` 和顶层 `cli.py` 只负责参数解析与公开 API 分发，不拥有采集、建模、匹配或报告逻辑；
6. Runtime 不通过 import 模型代码来读取 phase；模型也不通过 import Runtime 代码来运行 CUPTI/NCU。

合同检查只允许一个所有者：`contracts/` 唯一拥有纯数据类型、JCS/digest、JSON Schema、字段范围、状态真值和
后置条件 validator。`runtime/preflight/` 必须先调用该 validator，然后只检查 provider allowlist、实际 bundle
身份、设备与工具是否可用以及采集计划能否执行；它不能复制 schema 或重新解释 complete/partial/failed。
`comparison/` 同样先复用 contracts validator，再执行模型与 observation 的跨对象身份匹配。

因此两条独立路径为：

```text
TileLang kernel → model/api.py → ModelPerformanceReport + measurement request

measurement request → runtime/api.py → RuntimeObservation

ModelPerformanceReport + RuntimeObservation → comparison → combined report
```

### 14.3 安装边界

项目继续发布一个 distribution，但依赖拆成三个 extra：

```bash
pip install "tilesight-for-tilelang[model]"
pip install "tilesight-for-tilelang[runtime]"
pip install "tilesight-for-tilelang[all]"
```

- `model` 安装 TileLang/TVM/TileSight 需要的依赖，不安装 NCU/CUPTI collector；
- `runtime` 安装采集适配器和 schema validator，不要求 TileLang/TVM/TileSight；NCU、CUDA driver/toolkit 和
  CUPTI 等系统组件作为外部前提检查，不声称能由 pip extra 安装；
- `all` 用于同机端到端开发；
- 基础安装至少能够读取 contracts 和检查 JSON；
- `tilesight-tilelang model`、`tilesight-tilelang runtime` 和 `tilesight-tilelang compare` 使用同一个 console
  script，CLI 必须延迟导入相应产品，不能让未安装的另一组依赖破坏当前命令。

Python 加载子模块前会先执行 package 的顶层 `__init__.py`，所以只让 CLI 延迟导入还不够。顶层
`tilesight_for_tilelang/__init__.py` 必须保持基础依赖安全：不能 eager import `model`、TileLang、TVM 或 TileSight。
旧的 `from tilesight_for_tilelang import profile` 等公开符号只能通过延迟 `__getattr__` 或无状态薄调用代理兼容；
导入 `tilesight_for_tilelang`、`tilesight_for_tilelang.contracts` 或 `tilesight_for_tilelang.runtime` 时，不得在
`sys.modules` 中出现模型重型依赖。

`runtime` extra 只保证合同检查和采集器可以运行。实际 workload 的 Python/CUDA 依赖归 request 指定且 allowlist
批准的 reproducer bundle 所有；Runtime-only 采集环境需要另外安装该 bundle 及其声明的依赖，但这不能让 runtime
core 直接依赖 TileLang 或模型工具。

若 CUPTI 采集需要 C/C++ helper，其源码和构建文件放在 `runtime/cupti/native/`，生成的二进制不提交到源码目录，
也不能被模型 wheel 意外加载。

### 14.4 代码所有权

| 工作 | 所属目录 | 不应出现的位置 |
|---|---|---|
| TIR、semantic tree、phase、DAG | `model/` | `runtime/` |
| TileSight 调用、定标、cache 预测 | `model/` | `runtime/`、`comparison/` |
| request/observation 数据类型、摘要、schema 和后置条件校验 | `contracts/` | 两侧各复制一份 |
| measurement request 内容生成 | `model/` 或 Runtime-only 发起器 | `comparison/` |
| allowlist、bundle/device/tool preflight、测试重放、CUPTI、NCU | `runtime/` | `model/`、`contracts/` |
| observation 结构与状态规则 | `contracts/` | NCU adapter 私有类型 |
| actual observation 构造 | `runtime/` | `model/` |
| 身份匹配、误差和 phase 折算 | `comparison/` | `model/`、`runtime/` |
| 模型、Runtime、合并 HTML | `model/reporting/`、`runtime/reporting/`、`comparison/` | 一个包含大量模式分支的 renderer |

### 14.5 从当前平铺结构迁移

当前模型实现大部分仍位于 `src/tilesight_for_tilelang/*.py`。不能为了目录整齐一次性移动全部文件，也不能在
新旧位置长期维护两份实现。迁移按以下顺序进行：

1. 先建立 `contracts/`，把新 request/observation schema、摘要和 validator 放入其中；
2. 新增 Runtime 功能从第一行代码起只进入 `runtime/`，不进入现有平铺模块；
3. 建立 `model/api.py`，再按 TIR → graph → costing → diagnosis/reporting 的完整调用链逐组迁移现有模型模块；
4. 建立 `comparison/`，只接收已经冻结的 contracts 对象；
5. 现有公开 import 和 `tilesight-tilelang` console script 在迁移期间使用单向转发；转发层不得包含业务逻辑；
6. 某组旧模块只有在仓库内调用者归零、wheel 测试通过且无缓存 import 后才能删除；每个转发层必须登记删除条件，
   不能成为永久 legacy 路径。

`tests/`、`docs/` 和 `examples/` 也按相同调用链渐进迁移；文件移动不得与行为修改放在同一提交中。

目录迁移不得改变 model report、phase 数量、TileSight 请求和诊断结果。功能改动与文件移动分开提交，便于定位回归。

每组待迁移 symbol 必须登记在版本化 `migration-manifest` 中，并且只能处于以下一个状态：

- `legacy-owned`：唯一实现仍在旧模块；新 facade 只允许单向调用旧实现；
- `new-owned`：唯一实现已经迁入目标目录；旧模块只允许 re-export 新 symbol；
- `removed`：旧模块和转发均已删除，仓库调用者只使用新路径。

同一组禁止同时存在 old → new 和 new → old，禁止复制函数、dataclass 或 validator 实现。manifest 至少记录
`symbol_id`、当前 owner、state、允许的 forwarder、目标模块和 delete gate。例如把现有 `public_contracts.py` 中的
model report 类型迁入 `contracts/model_report.py` 后，后者成为唯一 dataclass/validator owner；
`public_contracts.py` 只能 re-export，不能保留第二份定义。

### 14.6 结构验证关卡

- 静态 import gate 证明第 14.2 节的禁止依赖不存在；
- 基础环境导入顶层 package、`contracts` 或 `runtime` 时，`sys.modules` 中不得出现 TileLang、TVM、TileSight 或
  `model`；顶层公开兼容符号只有在实际调用时才延迟加载模型；
- fresh venv 只安装 `[model]` 时，模型代表性 GEMM/Attention 路径可运行，且不导入 Runtime collector；
- fresh venv 只安装 `[runtime]` 时，request validator 和保存好的 observation 样例可运行，且不导入
  TileLang/TVM/TileSight；
- 基础安装能解析 contracts 正反例；
- `comparison/` 使用保存好的模型报告和 observation，在无 GPU、无 TileLang、无 NCU 的环境生成合并 JSON/CSV/HTML；
- `[all]` 在 H200 上完成 request → CUPTI/NCU → observation → comparison 的端到端 gate；
- `[runtime]` 加一个自包含或明确声明自身依赖的 approved reproducer bundle，必须能在 H200 上完成
  `runtime_only` capture；该环境不得安装 `[model]`，防止 `[all]` 掩盖非法依赖；
- wheel 内容检查确认没有 `.ncu-rep`、本地生成的 native binary、临时目录、缓存或原始采集文件；
- 迁移前后模型侧冻结样例的规范化 JSON 完全相同；允许变化的时间戳等 envelope 字段必须先从比较投影中排除。
- migration manifest 中每个 symbol 恰有一个实现 owner；forwarder 不含业务函数体；静态 import graph 不存在
  包含多个模块的 strongly connected component，也不存在 old/new reciprocal import。

## 15. 实施顺序

实施共分九个阶段，即 Phase 0–8。第 13 节定义最终能力关卡，本节把这些能力分配到具体开发阶段；某一阶段
只有在自己的 gate 全部通过后才能宣告完成。

### Phase 0：建立目录和依赖边界

交付：

- 建立 `contracts/`、`model/`、`runtime/`、`comparison/` 和 `commands/` package 骨架；
- 建立初始 migration manifest，登记当前公开 symbol 和第一批待迁移模块的 owner/state/forwarder/delete gate；
- 让顶层 `__init__.py` 和 CLI 使用基础依赖安全的延迟入口；
- 建立静态 import、循环依赖和 wheel 内容检查。

Gate 0：

- 基础环境可以 import 顶层 package 和空的产品入口，不加载 TileLang、TVM、TileSight、NCU 或 CUPTI；
- 第 14.2 节禁止的依赖边不存在，import graph 没有多模块循环；
- migration manifest 中每个已登记 symbol 恰有一个 owner，不存在 old/new 双向转发；
- wheel 内容检查通过，不包含原始 profile、本地 native binary、缓存、临时目录或未声明文件；
- 当前模型测试结果不变；每批目录迁移前后的冻结模型报告规范化 JSON 完全一致，只排除预先登记的 envelope
  时间戳等非决定性字段，目录骨架本身不改变 report 或公开 API 行为。

### Phase 1：冻结交换合同

交付：

- `MeasurementRequest`、`RuntimeObservation`、acquisition、metric、artifact 和 session 的数据类型；
- 将比较层需要的 `ModelPerformanceReport` 纯数据类型和 validator 迁入 `contracts/model_report.py`，使其成为
  唯一 owner；原 `public_contracts.py` 只做单向 re-export；
- `runtime_only`/`cross_calibration` 规则、JCS/SHA-256 投影、状态真值表和 diagnostic code；
- JSON Schema、结构/后置条件 validator、artifact 导入安全策略及正反例夹具。

Gate 1：

- 第 13 节 Gate 1 的全部无 GPU 合同检查通过；
- JCS 摘要至少与一个独立实现一致；
- `contracts/` 在基础安装中独立运行，不导入模型或 Runtime 实现；
- migration manifest 将迁移后的 model report symbols 标为 `new-owned`，旧模块没有重复 dataclass、validator 或
  反向 import，迁移前后规范化序列化结果完全相同；
- request、observation、session 和 artifact 摘要不存在引用循环。

### Phase 2：建立 H200 stable metric registry

交付：

- 在锁频 H200 上查询 NCU 实际可用指标，并为每个稳定指标冻结 semantic definition；
- 建立 raw metric → stable metric 的版本化 mapping rule、单位、公式、capability 和 registry digest；
- 保存最小 NCU profile、原始输出及 available/unavailable 证据。

Gate 2：

- 第 13 节 Gate 3 中关于 registry、mapping、单位、pass provenance 和 unavailable 的检查通过；
- 使用 Phase 1 合同夹具生成的 registry requirement 中，每项 required capability 至少有一项 H200 上可构造的
  required metric；
- ratio、byte/sector 换算和分母定义可由保存的原始指标重新计算；
- registry 变化会改变 digest，旧 observation 不会静默套用新语义。

### Phase 3：模型侧导出 measurement request

交付：

- 从已有 `ModelPerformanceReport`、kernel 身份、输入和 launch 事实生成 `cross_calibration` request；
- 绑定 `native.full_kernel`、model report/evidence digest、编译身份，并接受显式注入的 metric registry
  descriptor；导出器不读取 Runtime 内部 registry；
- 提供使用 Phase 1 registry fixture 的 GEMM 和 persistent Attention request 示例；Phase 2 完成后再用真实 H200
  registry descriptor 重生正式实验 request。

Gate 3：

- 同一模型输入重复导出得到相同的规范化 request digest；
- 改变 specialization、输入、binary/device source、grid 或 cache policy 会改变对应身份或 request digest；
- request 能通过 Phase 1 validator，且不能引用缺失的 full-kernel model result 或未显式提供的 registry descriptor；
- 原有模型-only 入口仍能独立运行，不要求安装 Runtime extra。

### Phase 4：实现 Runtime 采集

交付：

- request preflight、approved provider bundle 加载、输入重放和目标 launch 选择；
- CUPTI Activity 正式计时；
- NCU counter acquisition、replay/pass 记录、cache/clock control 和原始 artifact 保存；
- `runtime_only` request 发起入口。

Gate 4：

- 只安装 `[runtime]` 和 approved reproducer bundle 的 H200 环境可以完成 runtime-only capture；
- CUPTI 只捕获 request 指定的目标 occurrence，原始 timestamp 可重算每个 duration；
- NCU acquisition 满足 request 的 replay/cache/clock/target-count 条件，且与 CUPTI acquisition 分开记录；
- collector 失败、超时或指标不可用时保留已取得的数据和原始证据，不靠日志文字生成状态；
- `runtime/` core、collector 及其仓库内部依赖图不直接导入 `model/`、TileLang、TVM 或 TileSight；基础导入环境的
  `sys.modules` 仍必须没有这些组件。approved provider 在隔离子进程中可以加载 bundle 明确声明的第三方依赖，
  该行为归 provider 所有，不能反向形成 runtime core 依赖。

### Phase 5：生成并校验 Runtime observation

交付：

- 从实际执行对象和 Phase 4 原始文件生成 `executed_subject`、kernel/device、timing、counters 和 session；
- raw metric → stable metric 归一化、完整性状态计算、artifact index 与 digest；
- observation importer 和确定性重建入口。

Gate 5：

- 同一批不可变原始文件重复生成完全相同的规范化 observation digest；
- `complete`、`partial`、`failed` 和 `not_requested` 正反例符合 Phase 1 真值表；
- 每个 timing sample 和 metric 能回到 acquisition、pass group、mapping rule 与原始 artifact；
- request 内容被篡改、actual subject 不匹配、artifact 越界或摘要错误时 fail closed；
- observation 在无 GPU、无 NCU 的机器上仍可由 contracts validator 校验和查看。

### Phase 6：实现模型与实测比较

交付：

- `exact_binary`、`qualified_device_source` 和 `unmatched` 身份 matcher；
- 完整 kernel 时间误差、cache/traffic eligibility、counter 对照和拒绝报告；
- `AllocatedPhaseView` 及其 basis、target、context 和 selected witness 绑定。

Gate 6：

- 第 13 节 Gate 4 的匹配与拒绝案例全部通过；
- CUPTI 时间只与 `WholeKernelModelReport.kernel_body_s` 比较，不混入 host/launch 时间；
- 不同 binary、输入、specialization、launch、设备或编译身份不能生成数值误差；
- phase 折算严格使用第 9.3 节公式并标为 `allocated_from_kernel_measurement`；
- cache/traffic 不满足 full-grid、initial-state 或 semantic-scope 条件时只并列展示，不计算偏差。

### Phase 7：实现 Runtime 与合并报告

交付：

- Runtime-only JSON/CSV/HTML 报告；
- cross-calibration 的 model/runtime/comparison 合并 JSON/CSV/HTML；
- 六类性能问题的直接、间接和未覆盖结论，以及可展开的 evidence/assumption/metric 信息。

Gate 7：

- 第 13 节 Gate 5 全部通过，三种格式的数值、状态、来源和诊断一致；
- Runtime-only 报告不伪造 `model_performance` 或 `comparison`；
- phase 折算、模型值和直接实测在页面与机器可读字段中有不同、稳定的 source；
- 某类 counter 缺失只使相关结论变为证据不足，不影响其他报告内容；
- `comparison/` 可在无 GPU、无 TileLang、无 NCU 的基础环境消费保存的两份报告。

### Phase 8：H200 代表性验证与交付冻结

交付：

- GEMM、逐元素、归约和 persistent Attention 四类可移动 observation bundle；
- 每类的 request、原始 CUPTI/NCU 文件、observation、model report、comparison 和 HTML；
- 安装包、环境身份、registry、摘要、验收结果和已知限制。

Gate 8：

- 第 13 节 Gate 2、Gate 6 和第 14.6 节 `[all]` H200 端到端检查全部通过；
- 四类案例都能从冻结原始文件重建 observation，并能从两个独立安装环境消费；
- 有 full-kernel 模型结果的案例都生成合法误差和 phase 折算；没有的案例明确标为不具备比较条件；
- wheel 不包含原始 profile、本地 native binary、缓存、临时目录或未声明依赖；
- 所有验收阈值、缓存策略、锁频条件和不可用指标写入版本化配置，不埋在采集或报告分支中。

### 15.1 阶段依赖

```text
Phase 0 → Phase 1 ─┬→ Phase 2 → Phase 4 → Phase 5 ─┐
                   └→ Phase 3 ─────────────────────┼→ Phase 6 → Phase 7 → Phase 8
```

Phase 2 与 Phase 3 可以并行。Phase 4 的 CUPTI 部分可以提前试验，但整个 Phase 4 只有在 stable metric registry
可用后才能通过；Phase 6 必须同时等待模型 request 和 Runtime observation。模型目录的渐进迁移可与 Phase 2–5
并行，但每一批迁移都必须单独通过 Gate 0 的 owner、依赖和行为不变检查。

## 16. 实施前需要双方确认的四个参数

这些参数不影响数据结构，但必须在 H200 实验前写入 request 或验收配置：

1. GEMM 等代表性案例的 warmup 和 repeat 默认值；
2. CUPTI 与 NCU duration 的允许差异；
3. `warm_steady_state` 和需要 L2 flush 的 cold-cache 案例分别有哪些；
4. NCU H200 metric mapping 的版本号及确实不可用的 stable metric。

不能把这些值写死在 HTML、诊断文字或采集程序的分支中。
