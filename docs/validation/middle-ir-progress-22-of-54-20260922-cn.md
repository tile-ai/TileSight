# 固定54项：22项完成后的进度记录

2026-09-22，主会话实施。此为分批检查点，不是最终同版本全量验收。
前19项见 finite-short-pipeline-validation、wait-publication-validation 和 fixed54-s1b-results。

| 新通过原测例 | 正式批次 | kernel body（微秒） | 进程墙钟（秒） |
|---|---|---:|---:|
| deltanet-fwd-state-s8192 | s1c-additional-r1 | 560.185195 | 27.908102 |
| gla-fwd-state-s8192 | s1c-additional-r1 | 618.320244 | 21.556361 |
| attention-nsa-selected-s8192-h16-d128 | s0c-selected-r1 | 54.176943 | 40.319815 |

183证据根目录：`/home/ang.gao/middle-main-20260922-RX6Blh`。
均为正式 prepare/profile 入口，使用冻结测例原参数；无 GPU 执行、无新 NCU/CUPTI。

S0b 对 SBlock 声明区域不再按执行表达式误判，32项真实合同测试通过。
S0c 隔离官方 lowering 的工作对象，保留原始 source 及全部快照检验，34项通过。
两批都有独立 DESIGN/CODE PASS。NSA topk 已越过capture，但在 values_work 超时，仍未完成。

S2a-2 完整矩形平移/逻辑fragment规则经审阅，129项真实测试通过。
DeltaNet backward carry 的访问证明已通过；最终device IR合并shared分配为
uint8[294912]（288 KiB），超过当前H200配置容量，因此拒绝完整launch成本。
这不是解析失败，也不能删容量检查后给出可运行latency。

用户已明确授权另增合法配置作为补充测试，原失败保留，不改原54项结果。
之后须分别列出原配置与补充配置，不将补充成功冒充原配置成功。

其余访问集合、线程组异步发布、不同CTA工作量、循环状态和调用语义问题继续处理。
最后仍需统一版本下54项及所有补充配置验收、公开examples回归和独立最终审计。
