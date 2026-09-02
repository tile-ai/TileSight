# 工作任务书：H200 NCU 与 CUPTI 运行时间测量

本文供负责运行时测量的同事使用。历史设计背景见
[H200 性能分析工具交付计划](../archive/design-history/performance-analysis-delivery-plan-cn.md)。

## 1. 任务目标

在 NVIDIA H200 上只测目标 GPU kernel 的实际执行时间，不混入 Python 数据准备、CPU 调用和其他 kernel。
测量方把结果整理成一份固定格式的 JSON，本项目只读取这份 JSON，不直接依赖 NCU 私有文件格式。

```text
可执行测试
  → 预热并重复运行
  → NCU 测量目标 kernel
  → CUPTI 可选交叉检查
  → 保存原始文件和实验条件
  → 生成 KernelLatencyObservation JSON
```

完整 kernel 的实测时间用于验证模型。若项目报告需要展示“实测阶段时间”，当前约定按模型阶段占比缩放：

```text
缩放系数 = 实测完整 kernel 时间 / 模型完整 kernel 时间
展示用阶段时间 = 模型阶段时间 × 缩放系数
```

这种结果必须标明“按完整 kernel 时间比例换算”，不能称为 NCU 直接测得的阶段时间。

## 2. 必须交付

- 可重复执行的 H200 NCU 采集命令；
- 只选择目标 kernel 和目标 launch 的规则；
- 预热次数、重复次数、超时和失败保留方式；
- GPU 频率、缓存处理和 NCU replay 方式；
- `.ncu-rep`、标准输出、错误输出和文件摘要；
- 每次运行的原始时间、采用的统计量和离散程度；
- `KernelLatencyObservation 0.1` 的写入、读取和检查程序；
- 至少一个 CUPTI kernel activity 时间对照；
- GEMM、逐元素、归约和 persistent Attention 四类样例；
- 安装、使用、数值含义和排错文档。

运行时团队还可以提供 occupancy、stall、L1/L2/DRAM 流量和命中率等 NCU 数据，但这些不是本项目读取
完整 kernel 时间的必要字段。不得要求本项目理解 `.ncu-rep` 才能读取测量结果。

## 3. 双方交换的 JSON

建议格式如下。字段名如需修改，应由两边共同更新版本号。

```json
{
  "schema_version": "kernel-latency-observation/0.1",
  "observation_id": "...",
  "status": "complete",
  "kernel": {
    "compiled_kernel_name": "main_kernel",
    "binary_hash": "sha256:...",
    "source_hash": "sha256:...",
    "workload_identity": "sha256:...",
    "shape_and_specialization": {},
    "grid": [1, 1, 1],
    "block": [256, 1, 1],
    "cluster": null,
    "dynamic_smem_bytes": 0
  },
  "device": {
    "name": "NVIDIA H200",
    "uuid": "...",
    "compute_capability": [9, 0],
    "driver_version": "...",
    "cuda_version": "..."
  },
  "measurement": {
    "canonical_metric": "device_kernel_duration_s",
    "tool": "ncu",
    "tool_version": "...",
    "raw_metric_name": "...",
    "samples_s": [],
    "statistic": "median",
    "value_s": 0.0,
    "dispersion_s": 0.0,
    "warmup_launches": 0,
    "repeat_count": 0
  },
  "conditions": {
    "clock_policy": "externally_locked",
    "observed_sm_clock_mhz": 0.0,
    "cache_policy": "recorded-policy",
    "replay_mode": "kernel"
  },
  "artifacts": {
    "ncu_report": {"path": "profile.ncu-rep", "digest": "sha256:..."},
    "manifest": {"path": "collection-manifest.json", "digest": "sha256:..."},
    "stdout_log": {"path": "ncu.stdout.log", "digest": "sha256:..."},
    "stderr_log": {"path": "ncu.stderr.log", "digest": "sha256:..."}
  },
  "diagnostics": []
}
```

规则：

- `value_s` 必须能从 `samples_s` 和 `statistic` 重新计算；
- 本项目只使用统一字段 `device_kernel_duration_s`，原始 NCU 指标名留作查证；
- 必须尽量保存 binary hash；无法取得时要说明原因；
- 原始 NCU/CUPTI 文件不能被整理程序修改；
- 即使测量失败，也要保存已有信息和错误原因；
- kernel、输入、设备或二进制不一致时，不能把两次结果当作同一个案例。

## 4. 建议拆成五个任务

### 任务一：冻结 JSON 和测试 kernel

交付 JSON Schema、一个足够长的 H200 GEMM、正确样例和身份不匹配样例。

完成标准：没有 GPU 的机器也能检查 JSON；双方明确每个字段由谁产生。

### 任务二：编写 NCU 采集程序

交付目标 kernel 选择、预热、重复、超时、频率和缓存设置、原始报告、日志、文件摘要及统计。

完成标准：在 183 锁频 H200 上只命中目标 kernel；重复运行得到相同文件结构；时间范围明确为 GPU kernel。

### 任务三：生成 JSON 并用 CUPTI 对照

交付从 NCU 文件和实验记录生成 JSON 的确定性程序、严格检查程序和 CUPTI 对照入口。

完成标准：同一批原始文件每次生成完全相同的 JSON 摘要；足够长的 kernel 上 NCU 与 CUPTI 差异低于双方
预先商定的阈值，超过时保留原始样本并报告原因。

### 任务四：生成运行时性能报告

可在完整 kernel 层面报告：

| 问题 | 可使用的 NCU 数据 |
|---|---|
| 计算或访存成为主要限制 | 计算吞吐、显存吞吐、scheduler 和 stall |
| 搬运次数或事务异常 | DRAM/L2/L1 请求、sector、字节数和吞吐 |
| 缓存利用差 | L1/L2 命中率、未命中流量和缓存吞吐 |
| 计算与访存没有充分重叠 | 资源活动和 memory-dependency stall |
| GPU 利用不足或长尾 | grid/block、active warps、occupancy、分支和 barrier |
| 模型与实际有偏差 | GPU kernel 时间与本项目模型时间 |

这些结论只针对完整 kernel 或一次 NCU session。没有可靠对应关系时，不能声称某条 NCU 指标属于本项目的
某个阶段。

### 任务五：整理样例和发布文档

为 GEMM、逐元素、归约和 persistent Attention 各保存请求、实验条件、原始报告、JSON、日志和摘要。

完成标准：四类 JSON 都能从保存的原始文件重新生成；本项目只安装 JSON Schema/读取包，不需要安装或调用
NCU。

## 5. 不作为本轮交付的研究

自动把 source、PTX、SASS 或 PC 指标对应到本项目的阶段非常困难，可以另做实验，但不能阻塞上述五项：

- 插入 device-side 标记或时间戳，并测量插桩本身的性能影响；
- 用 NCU source/PC 指标给出“唯一对应”“多个候选”或“只能归到整个 kernel”；
- 比较插桩、受控代码差分、小工作负载测量和 sampling；
- 研究怎样从运行时证据提出新的定标候选。

没有直接证据时，不得把推算值命名为“NCU 实测阶段耗时”。

## 6. 派工时同时提供

- 183 锁频 H200 的登录方式和设备选择规则；
- 四类可执行测试及其参数；
- 本文和 JSON 正反例；
- 统一的 kernel 身份、频率、缓存和统计口径；
- 原始文件保存位置与隐私要求。
