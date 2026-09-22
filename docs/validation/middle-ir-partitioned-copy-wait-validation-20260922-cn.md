# 固定线程组 copy/wait：正式验证

2026-09-22，主会话实施，独立会话复审。S3b CODE PASS，最后的记录校验已通过固定环境复验。

原 `deltanet-decode-native-b64-h16-d128` 与 `gla-decode-native-b64-h16-d128` 未修改参数或
kernel，通过正式中间 IR prepare/profile，到 TileSight native 返回有限正 latency。
183 工作目录 `/home/ang.gao/middle-main-20260922-RX6Blh`，产物 `artifacts/s3b-two-r1`。

| 原测例 | kernel body 微秒 | 分析进程墙钟秒 |
|---|---:|---:|
| deltanet-decode-native-b64-h16-d128 | 63.22199365079356 | 16.448946 |
| gla-decode-native-b64-h16-d128 | 25.55599388749616 | 15.941408 |

两项均采用有限执行图与官方 grid 组合，II 不适用。没有GPU执行或新CUPTI/NCU采集。
本轮解释显式 copy/commit/wait 队列及编译器确定的组内可见性，不增加工作量或改变成本。
跨线程组读仍需要独立同步及版本证据，组内 wait 不能替代。

固定环境 `/tmp/s3b-contracts-r2.xml`：56 passed，8.55秒。
此前 r1 的4项失败来自测试fixture没有跨组共享数据流，没有建立actor分区；修改fixture后
同时保留跨组读不能通过数据证明的反例，未放宽产品actor识别规则。

独立代码审阅 R1 找到：group publication 被改标为 full-CTA 时记录校验漏检。
已对两种 reason 统一校验，并要求 full-CTA 属于 generic actor；增加JSON改标反例。
这不改变新鲜生成的同步关系或 latency。复审限定CODE PASS；扫描结束后 `/tmp/s3c-contracts-r1.xml`
97 passed、12.89秒（包括最后的scope校验、S3c计数测试、真实同步回归）；两个native正式复验值完全相同。

本批后分批累计30/54。最终必须以同版本54项结果为准，不能用分批累计替代最终验收。
用户批准的 `deltanet-bwd-carry-s8192-stages1` 为独立补充，原stages2容量失败仍保留。
