# S3c copy wait 计数：验证及新发现

2026-09-22，独立 DESIGN/CODE PASS，主会话执行。未改kernel/配置或WGMMA协议。
实现只移除两处未经支持的copy wait上界，队列、publication、参与域与成本不变。

183 `/tmp/s3c-contracts-r1.xml`：97/97通过，12.89秒，零skip。
包含N=8/9/16真实TIR、空/非空队列、未commit/pending反例、新旧publication和同步回归。
最后版本本地相关回归331 passed/65 dependency skips（23.24秒），1项pytest未来版本警告。
跳过项来自本地缺少TileLang等依赖，不计为通过；固定环境97项零skip单独列出。

`artifacts/s3c-three-r1` 正式重跑：

| 原case | 结果 | kernel body微秒 | 进程墙钟秒 |
|---|---|---:|---:|
| deltanet-decode-native-b64-h16-d128 | complete，与S3b相同 | 63.22199365079356 | 13.885576 |
| gla-decode-native-b64-h16-d128 | complete，与S3b相同 | 25.55599388749616 | 13.785743 |
| gdn-dh-recurrence-bwd-tl-s8192 | unsupported，最终容量超限 | — | 103.215890 |

GDN DH已不再因wait(8/9)被额外拒绝，后续device执行环境为grid(1,1,16)、block(256,1,1)，
`allocation:0` 为 shared.dyn/uint8[314368]，动态及选定shared均314368bytes（307KiB）。
正式结果为 `source_pipeline_grid_unsupported: source launch exceeds configured H200 capacity`。
这不是新的latency成功，也不应把上次wait限制当作它目前的阻断；保留原case。
用户随后明确批准增加合法补充配置，保留原失败；本次提交前尚未创建该补充，留待下一步。

54项检查点保持31项complete。S3c只是将一个失败的原因准确推进到容量层，未增加通过数。
GPU执行、NCU/CUPTI与硬件汇编均未运行。

最后版本 `artifacts/s3c-public-r1` 四个公开示例均完成（model-only），与S0d检查点保持一致：
GEMM 3302.427094456787、GQA 516.8973663419234、Sum 36.62140952380952、
GELU 71.23139047619047 微秒。GEMM现存高估仍由独立设计任务处理，本次没有合入其未实施方案。
