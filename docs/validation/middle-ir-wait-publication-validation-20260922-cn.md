# S1c 实施与端到端验证

日期2026-09-22，主session实施，独立设计与代码审阅均PASS。
范围是固定编译器、全CTA、原直接wait语句的共享发布，不包含分区copy。

## 正式入口

183同一测试副本 `middle-main-20260922-RX6Blh/s1c-three-r1`，
`tools.scan_middle_ir`，2 workers、360s/项、GPU隐藏，原case配置未变。
中间IR → 同步/访问/Work → 官方有限DAG → kernel/grid组合；没有新GPU实测。

| case | 状态 | kernel body (μs) | II | 总处理时间(s) |
|---|---|---:|---|---:|
| bmm-f16-b2-8192 | complete | 5000.607175 | 不适用：有限调度候选 | 12.936 |
| gdn-dh-segment-boundary-scan-tl-s8192 | complete | 30.902645 | 不适用：有限调度候选 | 10.582 |
| unmapped-gemm-basic-f16-8192 | complete | 3671.145215 | 不适用：有限调度候选 | 11.582 |

这三项只证明正式入口完整输出，不声称有限候选等于最佳周期流水，也没有验证预测误差。
结合上一批固定54项快照，当前完成15/54；未完成项继续保留。

## 合同、编解码与回归

本地新增policy/原对象来源测试14通过、5项依赖跳过。183首轮发现同步payload的中央
codec类型表漏登记 WaitPublicationPolicy，已修复；v1嵌套空字段省略与回读兼容也补齐。
183最终 `s1c-contracts-r2.xml`：95 passed、0 skipped，7.99s。
包括5项真实TIR发布测试以及旧managed-copy、transfer、periodic、finite候选合同。

`examples/run.py all --mode model --output-dir s1c-public-r1` 四例均complete；与
`s2-access-public-r1` 的kernel_body_s逐值精确相等：
GEMM 3302.427094456787μs，GQA 516.8973663419235μs，Sum 36.62140952380952μs，
GELU 71.23139047619047μs。没有改成本、expected或kernel参数。

新结果的transfer v2说明仅列允许的compiler publication条件；实际使用在同步action及
completion edge中记录rule ID、编译身份摘要和原control/迭代坐标。
无policy的旧v1摘要、assumptions和payload保留原格式。
