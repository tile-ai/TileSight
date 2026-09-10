# TileOps 扫描中断：目标 GPU 出现其他任务

本记录是运行条件事件，不是模型或 kernel 失败。没有终止、暂停或修改其他用户进程。

## 1. 已核实事实

2026-09-09 21:47（UTC+8），主批在下一次采集前退出：

```text
RuntimeError: GPU 1 is not idle before capture: 913466;
stop without touching other processes
```

之后的只读检查确认：PID 913466 属于 UID 232071，命令是另一项 `python3 -m pytest ...`，
位于本轮目标 H200，查询时使用约 72,544 MiB 显存。
进程启动时间为 21:47:08（只有秒精度），不知道其何时创建 CUDA context。

主批 PID 545962 及三个队列 PID 555946、665823、686506 均已退出；
根据当前用户的进程列表，没有仍在运行的扫描 worker。
这不是 SSH 观察超时，也不是“队列还在等”；需要在设备可用后明确恢复未完成部分。

## 2. 中断时的进度

- 模型主批及其扩展已完成 173 / 217 个测例。
- 主 CUPTI 批次有 156 个可尝试入口，已触达 147 个，保存 399 个 session 记录。
- 最后一项是 Neg `4c4db59853177349` 的 session 1，尚未完成三次。
- 另有 9 个主批 case 尚未启动；27、9、8 个补充 case 的后续批次尚未执行。
- 不重跑已完成且有效的测量，不以“进程结束”标记全仓完成。

## 3. 最后几次测量的资格复核

采集器在 session 之前检查 GPU 是否空闲，期间监控频率；它没有持续证明不存在其他进程。
因此新任务在 session 中途进入时，原始 `comparison_valid=True` 不能成为最终充分证据。

| Case / session | 监控窗口（UTC） | 处置 |
| --- | --- | --- |
| Log `df933771156f2e04` / 1 | 13:46:27.741–13:46:46.637 | 在已知新进程启动前，保留 |
| Log / 2 | 13:46:47.323–13:47:08.010 | 与新进程秒精度启动边界相接，不能证明独占，排除正式误差 |
| Log / 3 | 13:47:08.792–13:47:27.591 | 与新进程生命周期重叠，不能证明独占，排除正式误差 |
| Neg `4c4db59853177349` / 1 | 13:47:28.378–13:47:48.625 | 紧接着检测到目标 GPU 上其他进程，排除正式误差 |

这不是已经证明三次测量必然受到性能干扰：新进程的 CUDA context 起始时间未知。
排除理由是无法证明本轮要求的独占条件。原始数值、日志及 valid 标记全部保留，
额外复核决定记录在[排除清单](../manifests/tileops-large-only-measurement-exclusions-20260909.json)。
最终汇总必须消费这份排除信息，不直接沿用原始 valid 标记；已补充 `--measurement-exclusions` 离线处理，
保留所有原记录，只对明确匹配的 run/case/session 附加排除原因。

恢复后应使用新的 attempt 身份补齐 Log / Neg 及未完成项；
不覆盖原文件、不将同一 session 的新旧样本混在一起，不修改模型或成本参数。
运行时检查持续独占条件的改进作为工具后续事项记录，不在本次中断时悄悄改采集器。

中断主批的完整 nsys/SQLite/监控/日志和 progress 已归档并下载，
本地为 `artifacts/tileops-large-only-20260909/extended-cupti-interrupted.tar.gz`，
SHA-256 `76a60f076794d80fa89df71423a6c7ae5470eac28ba9b754042fcfd0e6f045c6`。
原始服务器目录和归档均保留；没有删除测量或覆盖过去的有效性标记。

## 4. 设备恢复后的最小续跑

后续只读检查确认 PID 913466 已退出，目标 GPU 无计算进程；不切换服务器或修改频率。
本轮只给工具补充显式 session 清单和离线排除记录，不改变采集次数、warmup、输入副本、
数值容差、模型输入或模型实现。工具增量通过 62 项测试，独立审阅通过后再启动续跑。

[续跑清单](../manifests/tileops-large-only-resume-session-plan-20260909.json)
包含 11 个 case、32 次指定 session：Log 只补 2/3，保留原 session 1；
Neg 补 1/2/3；另外 9 个未开始的 case 各 1/2/3。
逐项与原 399 条记录及排除清单核对，没有重放已完成且不受影响的 session。
新目录为 `extended-cupti-resumed`，与原目录并列；只有使用排除清单的汇总才能合并两者。
其后的 27、9、8 个增量批次沿用原清单，尚未启动的测例不需要重建模型入口。

## 5. 续跑再次遇到其他任务

续跑记录保存了 15 个 session，随后在 Sign session 2 的前置检查发现 GPU 上 PID 977400，
脚本及整个后续链退出。shell 960227 和 runner 960228 已通过进程查询确认不存在。
27、9、8 个补充 case 仍未执行，不能把已经准备好的测例计为已测。

跟进查询时 977400 已退出；随后观察到 UID 232071 的 PID 978095 在目标 GPU 上运行另一个 pytest。
后者启动时间 22:04:18（UTC+8）不能用来推断 977400 的起始时间。
Sign session 1 的监控窗口为 14:03:56.862–14:04:13.191 UTC，
由于其后立即检测到其他进程，这条原始有效记录暂不用于正式误差。
独立记录见[续跑排除清单](../manifests/tileops-large-only-resumed-measurement-exclusions-20260909.json)。
没有证据证明数值已经被干扰；排除理由仍是无法确认独占条件。

Log 新 2/3、Neg 1/2/3、Reciprocal 1/2/3、Round 1/2/3、Rsqrt 1/2/3 共 14 条保留。
下一次仅需补 Sign 1/2/3 和五个未开始 case，各三次，共 18 个 session；不再重跑这 14 条。
目前已向用户询问独占窗口或更换设备的安排，没有擅自终止其他任务或切换设备。

原始续跑目录和日志完整归档为 `extended-cupti-resumed-interrupted.tar.gz`，
SHA-256 `62d67dd9538610c3605f95942ecdc1072129800aca8242ca339cdc1111fe92c6`。
两次中断是运行条件限制，不列入模型失败；也不据此改预测或采集口径。

## 6. 9 月 10 日继续执行

用户恢复 goal 后，01:46 UTC 的查询确认同一块 H200 没有计算进程，仍为 1500/3201 MHz。
重新保存[环境记录](../manifests/tileops-large-only-environment-resume2-20260910.json)：
156 个模型源码文件与 9 月 9 日冻结值完全一致，安装包版本无变化，TileOps/TileSight revision 不变。
远端 adapter 是源码部署目录，不能取得 Git revision，因此继续以实际文件 SHA 和源码快照追踪。

第二次续跑已真正启动，shell PID 1856983、CUPTI runner PID 1856984，
新目录 `extended-cupti-resumed2`，使用已核对的 6 case / 18 session 清单。
已观察到新的 Sign session 1，UUID、频率、测试、单 Activity 和进程内稳定性检查通过。
它替代的是上一批被排除的 Sign session 1；不覆盖任何旧文件。

随后顺序执行 `supplement-model/cupti`（27 个新 case）、`leaf-model/cupti`（9 个）、
`final-leaf-model/cupti`（8 个）。模型批次分别用相邻 inventory 的差集，旧 case 不重新预测。
任一采集前发现其他 GPU 进程将退出整个链；等待实际日志才能认定后续批次执行完成。
