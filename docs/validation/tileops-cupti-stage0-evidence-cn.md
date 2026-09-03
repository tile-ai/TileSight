# TileOps — CUPTI 正式验证 Stage 0 证据

> 状态：Stage 0 代码和代表性 H200 试跑已完成；全仓正式重测尚未开始。  
> 日期：2026-09-04  
> 目的：先证明“比较的确实是指定 TileLang kernel 的模型时间和 CUPTI 时间”，再修改性能模型。

## 1. Stage 0 解决的问题

探索性基线能暴露误差形态，但还不能作为验收证据，因为它存在三个漏洞：

1. 只有当 CUPTI 窗口里恰好只出现一种 kernel 时才能比较，没有与本次编译产物绑定；
2. 采集期间没有持续监控外部 GPU 进程和锁频状态；
3. 断点续跑和重试合并没有完整的身份、配置和产物哈希校验。

Stage 0 把正式比较单位定义为：

```text
case identity
= kernel class
+ official pytest test ID
+ specialization digest
+ model request digest

compiled kernel identity
= PrimFunc symbol and digest
+ exact lowered CUDA symbol
+ generated device/host source digests
+ backend, target and compiled-artifact digest

observed launch identity
= exact CUDA symbol
+ grid/block shape
+ registers/thread
+ static/dynamic shared memory
```

只有三层身份都完整，并且指定 CUDA symbol 的所有 CUPTI activity 使用同一个
launch 签名，才会生成 `comparable` 结果。PyTorch 数据准备产生的其他 kernel 可以与它共存，
但不会被计入 TileLang kernel 时间。

## 2. 证据完整性

每个 case 保存：

- 模型记录、编译 kernel 身份和调用参数；
- Nsight Systems 原始报告、CUPTI kernel summary 和逐 launch trace；
- 采集期 GPU 状态样本，包括 compute PID、SM/显存时钟；
- case 产物清单和每个文件的 SHA-256；
- 密封后的 result digest。

`environment.json` 保存不可变的 run identity，其中包含：

- adapter、TileOps、TileSight 源码修订或内容哈希；
- runner、pytest capture plugin、分析器和汇总器哈希；
- GPU UUID、目标 SM/显存时钟；
- warmup/capture 次数、输入地址策略、时间统计口径；
- calibration manifest 哈希；
- 按顺序冻结的全部 case identity。

`--resume` 不覆盖首次环境文件和已完成结果，只追加 resume event。复用前重新计算
run identity、result digest 和所有产物哈希。重试结果只能在 GPU、时钟、源码、模型请求、
calibration 和测量合同完全一致时，按完整 case identity 替换原结果。

## 3. H200 试跑条件

| 项目 | 值 |
|---|---|
| 服务器 | 183 锁频 H200 |
| 物理 GPU | index 2 |
| GPU UUID | `GPU-777ba55d-d138-d53a-4036-ffeba650c10f` |
| SM 时钟 | 1500 MHz |
| 显存时钟 | 3201 MHz |
| 计时来源 | CUPTI Activity via Nsight Systems 2025.6.3 |
| warmup | 5 launches |
| 采集 | 20 launches，取中位数 |
| 输入地址 | 每个采集 launch 使用不重合 clone |
| CUDA event | 不使用 |
| run identity digest | `eab29819aa337a18fb9ef0637bc0aebd828965db24464e222dc817da5b2fd8a2` |

代表性试跑不是误差验收，只验证证据链。结果如下：

| kernel | exact CUDA symbol | launch | 模型 | CUPTI 中位数 | 有符号误差 |
|---|---|---|---:|---:|---:|
| GQA dense prefill | `_gqa_prefill_dense_fwd_main_kernel` | grid `(16,8,1)`; block `(128,1,1)`; 125 reg/thread; 25 KiB dynamic SMEM | 52.133 us | 18.352 us | +184.1% |
| Conv2d 1x1 | `_conv2d_1x1_main_kernel` | grid `(8,1,1)`; block `(256,1,1)`; 240 reg/thread; 98 KiB dynamic SMEM | 0.936 us | 3.072 us | -69.5% |

两个 case 的采集窗口中都没有外部 compute PID，也没有时钟偏移。汇总器输出
`tileops-model-cupti-validation-summary/v2`，并标记 `formal_acceptance_eligible=true`。该标记只说明
证据可用于正式比较，不表示当前模型误差已达标。

## 4. 负向门槛

已验证的拒绝行为：

| 情形 | 结果 |
|---|---|
| CUPTI 窗口包含 PyTorch 辅助 kernel | 只选取 exact lowered symbol，不误计辅助 kernel |
| 同一 symbol 出现多种 launch 签名 | 拒绝比较 |
| wrong test ID / specialization / model request | 拒绝 resume 或 override |
| wrong GPU UUID / 时钟 / 源码 / calibration | 拒绝 resume 或 override |
| override 不完整或身份重复 | 拒绝合并 |
| result 或原始产物被改写 | 拒绝复用 |
| 采集前 GPU 已有外部 CUDA 进程 | `gpu_environment_invalid_before_run` |
| 采集中外部 CUDA 进程进入 | case 为 `environment_invalid`，保存 PID/时钟样本 |
| 采集后 GPU 合同不再成立 | case/run 均不得成为可比较结果 |

无干扰的原设备 `--resume` 实测中，`environment.json` 和两个 `result.json` 的 SHA-256
在续跑前后完全不变，仅新增一条带相同 run identity digest 的 resume event。

## 5. 测试结果与未完成项

- Stage 0 定向合同测试：`28 passed`；
- 相关 Ruff 检查：通过；
- 本机全套：`759 passed, 78 skipped, 283 subtests passed, 3 failed`。三个失败都是 Windows
  Python 3.14 把中文工作目录解码为 `�`，导致 CLI worker 无法导入包；本轮只改动
  CUPTI `tools/` 和对应测试，没有修改 CLI 路径。完整 gate 需在 183 的正式 Linux
  环境重放，本机结果不冒充全通过。

尚未完成：

1. 用加固后的工具重跑全部正式 case；
2. 根据 grid 利用率与单 work-unit 工作量选出小、中、大代表集；
3. 在修改模型后对全部验收集从空 TileLang 缓存重跑模型与 CUPTI；
4. 按“整个预测范围都位于 CUPTI 中位数 ±25%”执行最终验收。
