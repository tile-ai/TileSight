# 短循环和多时间轴：正式端到端结果

2026-09-22，主会话实施；设计与代码分别已由独立会话审阅通过。

仅将两个明确的周期折叠能力缺口交给既有有限 DAG 分析器。同步、访问版本、
事件覆盖必须完整；不能把不完整证明转换为有限分析成功。有限结果是合法的
源码顺序调度候选，不是最优周期流水，也不填造周期 II。

固定原测例、参数和上游版本，183 CPU-only 正式入口扫描 `s4a-four-r1`：

| 测例 | kernel body（微秒） | II | 进程墙钟（秒） | 状态 |
|---|---:|---|---:|---|
| conv1d_pointwise_kernel-explicit-f16 | 1.658190 | 不适用 | 8.226425 | complete |
| gdn-prefill-dense-group-start-scan-bthd-tl-s8192 | 31.978728 | 不适用 | 12.382226 | complete |
| mamba-chunk-state | 1.187201 | 不适用 | 9.227534 | complete |
| mamba-chunk-scan | 2.519484 | 不适用 | 13.484168 | complete |

证据根目录：`/home/ang.gao/middle-main-20260922-RX6Blh`。同环境合同测试
`s4a-contracts-r1.xml` 为 51/51 通过，用时 2.23 秒。独立代码审阅另跑
40 项通过。没有重新采集 NCU/CUPTI，不代表实测误差验收。

固定 54 项至此累计 19 项 complete，剩余 35 项仍须完成；分母不变。

## 前一批空 commit 的后续缺口

`s3a-six-r1` 的六项都仍未得到 latency，不计入以上新增成功：

- conv2d、conv3d、group_conv2d：推进到相关多维访问集合；group_conv2d 另有读版本问题。
- group_conv3d：仍有同步值未解析。
- gemm-w4a16-decode：稀疏访问集合不能被旧单矩形合同表示。
- gemm-w4a16-dense：相关多维访问集合。

空 commit 不代表发出 copy，也不产生完成/发布证据。该批合同测试最终
`s3a-contracts-r3.xml` 为 74/74 通过，用时 10.48 秒。
