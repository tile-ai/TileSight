# Stage 5 TileOps 全仓缓存与 shared memory 分析收口报告

> 状态：实施、全仓复扫与最终独立代码复审已完成（`CODE PASS`）
>
> 扫描日期：2026-09-03
>
> 基线 commit：`252462b147dbcbaf04b16e41fd2724a49dea7a59`

## 1. 结论

Stage 5 的发布检查已经通过。191 个有官方具体参数的 TileOps kernel class 全部得到明确结果，没有重复和缺失：

| 结果 | 问题扫描 | 最终复扫 | 变化 |
| --- | ---: | ---: | ---: |
| 代表 kernel class | 191 | 191 | 0 |
| 进入正式 profiling 入口 | 166 | 172 | +6 |
| 完整输出 latency | 133 | 137 | +4 |
| 返回 partial | 33 | 35 | +2 |
| TileOps 未提供可分析入口 | 19 | 19 | 0 |
| 硬超时 | 6 | 0 | -6 |

`137 + 35 = 172`。两个新增 partial 是原来的超时样本在通用性能问题修复后显示出了真正的分析信息缺口，不是新的功能回归。

历史清单中 137 个能输出 latency 的 kernel class 已经全部保留，没有 request 种类改变。

## 2. 缓存与 shared memory 覆盖

| 统计口径 | 输出 latency | 实际消费分层内存成本 | 比例 |
| --- | ---: | ---: | ---: |
| kernel class | 137 | 136 | 99.27% |
| numeric request | 151 | 146 | 96.69% |

146 个实际消费分层成本的 request 全部是 `cache_approximate`，没有 `cache_complete`。原因是它们全部显式使用了“普通 global load/store 理想合并访存”和“理想 128-byte 对齐”假设。涉及 shared memory 的 44 个 request 还明确使用“无 bank conflict”假设。

- 35 个 kernel class、44 个 request 返回 shared-memory phase evidence，共 121 条 phase 记录；
- 5 个 request 因证据不足保留原 latency 路径并报告 `cache_fallback`；
- 0 个 `cache_failed`；
- 660 条 cache finding 中，596 条为 `predicted_issue`、59 条为 `not_detected`、5 条为 `insufficient_evidence`。

这些数字证明正式 latency 入口能够调用 cache/shared-memory 路径并消费其结果。它们不证明命中率已经与 NCU 实测对齐，也不证明 TileSight 估计 latency 已经与 CUPTI 相同。

## 3. 本轮解决了什么

### 3.1 先定位，再修复

问题扫描中 6 个样本只能定位为“numeric request plan 写出之前超时”。在独立报告审阅通过后，正式入口增加了持久化阶段观察器，只记录下列稳定边界：

```text
entry materialization
→ request validation
→ semantic analysis
→ compilation
→ fact resolution
→ device query
→ calibration
→ readiness
→ model
```

观察器不读取 TileLang、TVM 或 TileSight 内部运行对象，也不另起一条分析路径。父进程只在 worker 被硬截止时读取已完成的 digest-bound 事件；身份、顺序或 digest 不符时拒绝恢复。

### 3.2 消除指数级 CUDA 文本匹配

实际采样定位到 `fact_resolution`：物理信息提取器用一个含嵌套重复的正则表达式判断 CUDA 声明前缀，在长的非声明语句上产生灾难性回溯。

该逻辑已改为有限词法规则的线性扫描。它不尝试解析完整 C++；遇到未知形式仍然保守地判为“不是已知声明”。一个 20,000-token 的失败前缀回归测试用于防止指数级复发。

### 3.3 修正 AllReduce 参与线程证据

`AllReduce<..., offset, participants, ...>` 现在只有在线程范围精确相等时才绑定现有 thread group。不再因为只有一个已知 group，就把整个 CTA 冒充为较小的 reduction 参与范围。证据不足时保留 unresolved，不制造物理事实。

### 3.4 正式数值入口只调用一次

Stage 5 scanner 原来在 numeric 模式先调用一次 `ir_only=True`，再调用数值分析。现在 numeric 模式只调用一次 `profile_tilelang_kernel(..., ir_only=False)`；该公开报告本身已包含 semantic、schedule、readiness 和审计信息。这不改变分析结果，但避免同一 kernel 重复构建事实。

### 3.5 测试和清单同步

- 依赖官方 TileSight 的 13 个测试和 12 个子测试已在 183 环境通过；
- full-native readiness 只检查结构，数值求解只在 model 阶段执行的新合同已替换旧测试断言；
- 删除危险正则后，静态 artifact pattern candidate 从 17 变为 16，版本化 provider 数量没有减少；对应 source-closure manifest 已由官方刷新工具统一重发。

## 4. 六个原超时样本的最终结果

| Kernel | 最终状态 | 隔离 worker 时间 | 数值结果 |
| --- | --- | ---: | --- |
| `SparseMlaKernel` | partial | 24.656 s | 没有 request；显示出符号工作量和依赖缺口 |
| `Conv1dKernel` | partial | 9.904 s | 没有 request；显示出结构证明缺口 |
| `Conv2dKernel` | complete | 8.544 s | native request，`cache_approximate` |
| `Conv3dKernel` | complete | 11.700 s | native + periodic，均为 `cache_approximate` |
| `GemmW4A16Kernel` | complete | 10.854 s | native + periodic，均为 `cache_approximate` |
| `GemmW4A16DecodeKernel` | complete | 7.577 s | native request，`cache_approximate` |

这六个名称只用于报告对比。`src/` 和 `tools/` 没有以它们为条件的修复分支。

## 5. 最终扫描合同

- 服务器：183，GPU0，NVIDIA H200；
- 环境和中途采样：SM 1500 MHz、HBM 3201 MHz、P0；环境文件没有保存锁频命令历史或全程遥测，因此本报告不把“全程锁频”当作已验证事实；
- TileOps revision：`95ba6cae78856ec2f610535fde3d44df198d39e8`；
- TileSight source digest：`229d0ac1b071d8f2e2138033a19aa2ae0bc858d31e531b4f87450733dbd30796`；
- H200 calibration：`h200-sm90a-1500mhz-work-v1`，digest `d5302819e11a7d76919c996fe29c3ab6c58a79f455dc658d614e0a7d5a41bb2f`；
- 每个 kernel class 使用 reconciliation manifest 选定的一个官方 concrete specialization；不代表穷举全部 shape、dtype 和调度参数；
- 每个 worker 的 `TILELANG_CACHE_DIR` 和 `TILELANG_TMP_DIR` 初始为空，只允许 worker 内部正常复用，191/191 清理完成；
- 单个 worker 预算 700 秒，没有为原超时样本提高预算。

## 6. 证据与独立重算

| 文件 | SHA-256 | 用途 |
| --- | --- | --- |
| `artifacts/tileops-cache-stage5/formal-full-scan-v11.tar.gz` | `782dbbc0073771f693abadb8bebd6109e22f020d9fee6794a7588b6cfd021857` | 191 个 raw shard、checkpoint、阶段进度和日志 |
| [`tileops-cache-stage5-final-rescan-environment.json`](manifests/tileops-cache-stage5-final-rescan-environment.json) | `8a164f4f37dc72f9359e545f7f52e531c758b11715d008f718239bd6cf0c3bd5` | 环境、源码、定标和缓存隔离策略 |
| [`tileops-cache-stage5-final-rescan-index.json`](manifests/tileops-cache-stage5-final-rescan-index.json) | `b239c115a5b898bc14ae8ad5ca2564c3ff21ac19358776e359e6db4cdf428e09` | 分片闭包、退出状态和清理证明 |
| [`tileops-cache-stage5-final-rescan-summary.json`](manifests/tileops-cache-stage5-final-rescan-summary.json) | `8917e009369f2d53a6bfb8ee36cf6b3810f70fca25a4a839f68f9496fee5cbbe` | 机器可读最终统计和每个 kernel/request 记录 |

在不调用正式汇总器的情况下，另外直接从 tar archive 中读取 191 个 raw shard 重算，得到：

```text
raw shards                         191
records / unique kernel classes   191 / 191
duplicate kernel classes          0
profiled / builder unavailable    172 / 19
complete / partial / not profiled 137 / 35 / 19
hard timeout / contract error     0 / 0
latency classes / requests        137 / 151
cache-consuming classes/requests  136 / 146
cache approximate / fallback      146 / 5
historical missing or changed     0 / 137
bad return code / cleanup failure 0 / 0
```

独立重算与正式汇总器完全一致。

## 7. 仍然公开保留的边界

### 7.1 35 个 partial kernel

它们已进入 adapter，但缺少完整 latency 所需的工作量、依赖或多 launch 组装。主要 diagnostic 包括：

| 信息缺口 | kernel 出现数 |
| --- | ---: |
| phase 工作量不完整 | 19 |
| 结构证明不完整 | 15 |
| 多 launch domain 未组装 | 10 |
| access order 无法确定 | 10 |
| pointwise 工作量含符号 | 9 |
| access 工作量含符号 | 6 |
| semantic 结构不完整 | 4 |
| 未注册工作组件 | 3 |
| atomic cost 组件不可用 | 2 |
| TileLang 编译失败 | 1 |

同一 kernel 可能同时出现多个 diagnostic，所以数字不能相加。这些是后续 latency 覆盖工作，不是 Stage 5 cache 接入的回归。

### 7.2 19 个 TileOps 入口不可用

11 个 opaque、2 个 multi-separable、6 个 multi-inseparable 入口没有向单 PrimFunc 分析合同提供唯一的 builder/PrimFunc。这是 TileOps entry provider 的责任边界，本轮没有通过修改 cache 模型规避。

### 7.3 5 个 cache fallback request

| Kernel | Request | 原因 |
| --- | --- | --- |
| `GQAPrefillDenseFwdKernel` | `periodic.primary` | 选定 region 集合为空 |
| `GQAFwdWsPersistentCausalKernel` | `periodic.primary` | phase 频率无法确定 |
| `DeltaNetDecodeKernel` | `native.full_kernel` | 选定 region 不能完整投影 |
| `GemmKernel` | `periodic.primary` | 选定 region 集合为空 |
| `GLADecodeKernel` | `native.full_kernel` | 选定 region 不能完整投影 |

它们都保留原有 latency 路径，没有把未知命中率冒充为零或伪造分层成本。这 5 个 request 属于后续通用 region/frequency 投影完善，不阻断 Stage 5 对现有 cache 边界的验收。

## 8. 验证结果

- 本地完整测试：`697 passed, 78 skipped, 273 subtests passed`；
- 本地 source-closure 定向测试：`17 passed, 4 subtests passed`；
- 183 官方 TileSight 条件测试：`13 passed, 12 subtests passed`；
- 相关 Python 文件 Ruff：通过；
- `compileall`：通过；
- `git diff --check`：通过；
- H200 全仓扫描：191/191 闭包，汇总器退出码 0。

最终独立审阅者没有修改工作树，并独立完成了下列复核：

- 再次运行本地完整测试，结果为 `697 passed, 78 skipped, 273 subtests passed`；
- 直接从最终 tar 逐 shard 重算所有数量、digest、checkpoint 和历史 latency 保留结果；
- 核对 adapter/scanner aggregate source digest 与 environment manifest 一致；
- 核对 Stage A/B/F 源码清单中每个文件的 digest 与当前工作树一致；
- 审查正式入口、阶段观察器、timeout 恢复、线性 CUDA 扫描、AllReduce 边界、cache owner/fallback 合同和文档，未发现阻断问题。

## 9. 完成边界

Stage 5 在下列意义上完成：

1. 对 191 个代表 kernel 全部给出可追溯 disposition；
2. 不降低历史 137 个 latency kernel 的覆盖；
3. 缓存模型只从正式 request 的局部访存语义闭包构建；
4. 不完整的 semantic/work/topology 不被冒充为完整 whole-kernel memory 结果；
5. 新问题按共同语义或算法原因处理，没有按 kernel 名增加特例。

Stage 6 仍是独立工作：它需要由 runtime/NCU/CUPTI 路径提供规范化 observation，才能检查 cache 命中率、流量和总 kernel latency 的数值准确度。
