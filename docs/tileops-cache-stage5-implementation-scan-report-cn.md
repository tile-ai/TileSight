# Stage 5 实施后 TileOps 全仓扫描报告

> 状态：等待独立审阅；正式发布 gate 未通过
>
> 扫描日期：2026-09-03
>
> 本报告记录实施后的完整扫描事实和新发现的问题。扫描期间没有按 kernel 名修改 semantic、schedule、cost、cache projection 或 TileSight 调用逻辑。

## 1. 结论

实施后的通用 cache 路径明显扩大了覆盖面，但 Stage 5 还不能结束。

| 项目 | 基线 | 实施后主扫描 | 变化 |
|---|---:|---:|---:|
| 代表 kernel class | 191 | 191 | 0 |
| 能输出 latency 的 class | 132 | 133 | +1 |
| latency 实际使用 cache/shared cost 的 class | 115 | 132 | +17 |
| 能输出 latency 的 request | 136 | 145 | +9 |
| latency 实际使用 cache/shared cost 的 request | 117 | 140 | +23 |
| `cache_approximate` request | 125 | 140 | +15 |
| `cache_fallback` request | 19 | 5 | -14 |
| shared-memory phase evidence | 68 | 100 | +32 |
| `cache_failed` | 0 | 0 | 0 |

主扫描的 cache 使用率为：

- class 口径：132 / 133 = 99.25%；
- request 口径：140 / 145 = 96.55%。

这两个比例只描述本次主扫描中已经得到 latency 的对象。它们不能掩盖下面的阻断问题：4 个历史上能输出 latency 的大 kernel 在新的严格超时合同下没有完成。因此正式 summary 按设计拒绝发布。

## 2. 冻结输入和证据

运行环境：

- 服务器：183，GPU0，NVIDIA H200；
- SM 频率：1500 MHz；HBM 频率：3201 MHz；
- TileOps revision：`95ba6cae78856ec2f610535fde3d44df198d39e8`；
- adapter 基线 commit：`252462b147dbcbaf04b16e41fd2724a49dea7a59`；
- 实施后 adapter source digest：`abbbf078ad334d69a95cf8d4964f004fe6a9e062aeb5bd8436509d440bf6d200`；
- scanner source digest：`091ba778f1e6e00846d3123274cb29cdcacb8dbcbf5fd89dc4c120a4a4f98bda`；
- TileSight source digest：`229d0ac1b071d8f2e2138033a19aa2ae0bc858d31e531b4f87450733dbd30796`；
- calibration pack：`h200-sm90a-1500mhz-work-v1`，digest `d5302819e11a7d76919c996fe29c3ab6c58a79f455dc658d614e0a7d5a41bb2f`。

证据文件：

| 文件 | SHA-256 | 说明 |
|---|---|---|
| `artifacts/tileops-cache-stage5/implementation-scan-shards.tar.gz` | `819eb6a8c18c5e733b6676151e8bbcbdb6dd2e37186c304754b9763531830f7d` | 191 个 JSON、checkpoint、原始日志、index 和环境清单 |
| `docs/manifests/tileops-cache-stage5-implementation-environment.json` | `184f50c8799e5bec3268563e5f67981792023379e7508dcb28ae60e8e3f132fe` | 冻结环境 |
| `docs/manifests/tileops-cache-stage5-implementation-index.json` | `47911ea4639b1c99e328bce8233d1f2a5be43cf10317443f64feab8199d02891` | 191 个分片的闭包索引 |
| `docs/manifests/tileops-cache-stage5-implementation-scan-summary.json` | `3175f822affe43750d0c0c3f895a2ca55763e73c7431d9812d61fe38c779a62b` | 机器可读的问题汇总；明确标为 blocked，不冒充正式 summary |

`index.json` 的结果为：191 行、191 个 class、`complete=true`、没有非零 worker。6 个硬超时由父进程生成闭合的 typed observation，所以也属于完整 census 记录。

## 3. 扫描方法

每个 kernel class 只运行 reconciliation 清单指定的一个官方 concrete specialization：

```text
一个 kernel class
→ 一个独立 Python worker 和进程组
→ TileOps 官方测试运行到第一个真实 kernel 调用边界
→ profile_tilelang_kernel(..., ir_only=False)
→ 公开 NumericRequestResult / memory_analysis
→ JSON + checkpoint + 原始日志
```

主扫描给每个 worker 700 秒分析预算和 60 秒退出宽限。父进程在 760 秒时终止整个进程组，等待回收并冷却 15 秒，再启动下一例。进程内 SIGALRM 在这个模式下禁用，避免两个超时机制给出互相矛盾的结果。

原始日志只用于人工排错，不参与状态分类。状态完全来自 JSON、checkpoint、worker return code 和父进程的 typed timeout。

## 4. 通用修改取得的效果

本轮没有增加 kernel family 判断。覆盖改善来自以下通用事实规则：

1. 普通 BufferLoad/BufferStore 没有独立 LogicalDomainFact 时，用 access 已保留的 enclosing axes 计算每 CTA 访问次数；
2. write-only 程序用最小的精确 store allocation 作为 cache distance 单位；
3. 同一 buffer 的不同形状或 index view 分成不同 logical cache value，不臆测跨 view 复用；
4. cache/shared provider 接管 `memory.smem` 后，移除同一 phase 的旧 `smem_read/smem_write` cost，避免重复计费；
5. 空 modeling region、不能投影的 region 和缺少 phase frequency 都返回结构化 blocker；
6. shared-memory evidence 公开对应的 semantic operation ID；
7. TileSight 没有 Git/package version 时，用 Python source tree digest 标识版本。

这些规则使 fallback request 从 19 降到 5，同时保持 `cache_failed=0`。

## 5. 剩余 5 个 cache fallback

| kernel | request | 原因 |
|---|---|---|
| `GQAPrefillDenseFwdKernel` | `periodic.primary` | 没有选择 cache modeling region |
| `GQAFwdWsPersistentCausalKernel` | `periodic.primary` | persistent phase frequency 未解析；原有 2 个 periodic latency 保留 |
| `DeltaNetDecodeKernel` | `native.full_kernel` | 多 periodic region 的 native root 不能安全合成一个 cache problem |
| `GemmKernel` | `periodic.primary` | 没有选择 cache modeling region；native request 正常使用 cache |
| `GLADecodeKernel` | `native.full_kernel` | 多 periodic region 的 native root 不能安全合成一个 cache problem |

其中只有 persistent attention 的 reason 是 `CACHE_PHASE_FREQUENCY_UNRESOLVED`。另外 4 个都带 region-local blocker，不再只有笼统的 “insufficient evidence”。

## 6. 6 个硬超时

| kernel | 历史上是否有 latency | 主扫描结果 |
|---|---|---|
| `SparseMlaKernel` | 否 | 760 秒硬超时 |
| `Conv1dKernel` | 否 | 760 秒硬超时 |
| `Conv2dKernel` | 是 | 760 秒硬超时 |
| `Conv3dKernel` | 是 | 760 秒硬超时 |
| `GemmW4A16Kernel` | 是 | 760 秒硬超时 |
| `GemmW4A16DecodeKernel` | 是 | 760 秒硬超时 |

正式 summarizer 的结果是：

```text
Stage-5 historical latency preservation failed:
Conv2dKernel
Conv3dKernel
GemmW4A16Kernel
GemmW4A16DecodeKernel
```

另一次 Conv2d 操作尝试请求了 1800 秒 profile 预算，并设置了 1860 秒外部进程期限，但没有保留下闭合日志、shard index 或 typed timeout observation。因此它只能记作未经审计的操作者观察，不属于本报告的正式证据，也不能用于判断根因。主扫描能够证明的事实仅是该样本在 760 秒父进程期限内没有完成。其余三个长例没有盲目重放。

## 7. 扫描基础设施中已解决的问题

实施重扫本身发现并修复了三个问题：

1. 旧远端目录残留 4 个已删除的 Python 文件。最终使用全新目录，并逐项证明本地与远端 source digest 相同；
2. 进程内软 timer 可能在 callback 边界把已经写出的记录变成 pytest exit 3。独立 worker 现在只使用父进程 deadline；
3. 只杀直接子进程可能污染相邻样本。现在每个 worker 使用独立进程组，超时后整体终止、回收、冷却。Conv1d 超时后，Conv1dPointwise 和 Conv2d1x1 均正常 exit 0，证明修复有效。

这些改动只属于扫描工具，不改变用户入口和数值模型。

## 8. 新发现的阻断问题

### P1：历史 latency 与本轮稳定超时结果不一致，根因待验证

历史 manifest 记录 Conv2d、Conv3d、GemmW4A16 和 GemmW4A16Decode 曾输出 latency；本轮使用单一父进程期限后，这 4 个样本在 760 秒内没有完成。这说明旧证据和新执行语义之间存在需要解释的不一致，但现有证据不能证明旧结果一定来自软中断后的部分结果，也不能排除 cache-aware graph 使 TileSight 搜索耗时增加。

因此不能简单宣称“新实现让 latency 回归了”，也不能为了通过 gate 恢复一个会产生 exit 3 的 timer。需要审阅者决定正式语义：

- 若某个 request 的 latency 已经完成，而后续非必要分析超时，入口是否可以返回明确标为 partial 的 latency；
- 哪些 stage 是 latency 成立的必要条件，哪些只是附加审计；
- timeout 必须由哪个边界拥有，怎样保证结果与进程退出状态一致；
- 原 historical manifest 是否需要在新合同下重建，而不是机械保持旧集合。

### P2：TileLang 编译缓存策略没有进入冻结环境

本轮服务器环境中：

```text
TILELANG_DISABLE_CACHE = unset
TILELANG_CACHE_DIR     = unset
TILELANG_TMP_DIR       = unset
```

所以使用 TileLang 默认缓存位置。它不影响本报告的 cache 模型统计含义，但无法证明每个样本都是 fresh compile，也可能导致不同运行之间耗时波动。

下一轮应在扫描合同中二选一并写入 environment manifest：

1. `TILELANG_DISABLE_CACHE=1`，每个 worker fresh compile；或
2. 每个 worker 使用独立、初始为空的 cache/tmp 目录，只允许该 worker 内部复用。

不能继续依赖未记录的用户级默认目录。

### P3：还有 33 个已进入 profiling 的 class 没有 latency

主扫描中 166 个 class 完成 profiling，133 个有 latency，仍有 33 个没有 latency。它们主要是既有的多 launch domain、phase work 不完整、symbolic access/work 和组件缺失问题，不属于本轮 cache projection 修改。

这 33 个必须保留在总表中，但不应为了提高 cache 成功率而在 Stage 5 顺便修补。

### P4：19 个 entry provider 未进入单 PrimFunc profiling

数量与基线相同，包含真正 opaque entry 和已明确的 multi-entry 边界。这是 TileOps 接入范围，不是 cache 或 TileSight 失败。本轮不处理。

## 9. 建议的下一步

先由独立审阅回答：

1. 是否接受 191 条主扫描记录为完整问题 census，但拒绝把它称为发布成功；
2. 是否同意暂停没有闭合证据设计的长时间盲目重放；
3. 如何定义“必要 stage 已完成、附加 stage 超时”的公开 partial latency；
4. historical latency manifest 应保持旧结果，还是按新的稳定超时语义重建；
5. 下一轮正式扫描采用禁用 TileLang cache，还是每-worker 空目录隔离；
6. 在 P1/P2 解决前，是否保持 Stage 5 为 blocked。

审阅通过后再修改超时/阶段完成合同和缓存环境合同，重新运行受影响长例；只有 preservation gate、全量 summary、CPU tests 和 H200 证据全部通过后，才进入最终代码复审。
