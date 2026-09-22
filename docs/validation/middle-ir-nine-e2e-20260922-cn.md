# 中间 IR 修复：首批九项端到端验收

日期：2026-09-22。实施：主 session。独立审阅：`identity_test_fixture`。
总目标仍是 `middle-ir-remediation-scope-20260922.json` 的固定 54 项。
**本批九项通过，不代表54项全部通过。**

## 实现和审阅

- generic 前置操作覆盖：此前已完成设计/代码审阅。
- S2a 对齐 div/mod 完整访问像：设计及代码审阅通过。
- S2b-1 单视图矩形部分覆盖与版本：设计及代码审阅通过。
- S1b-1 packed barrier 来源通道；S4a-1 有效有限图的额外时间轴：设计及代码审阅通过。

未改变 kernel、测例配置、官方成本模型、资源吞吐或同步协议的完成含义。
没有删除依赖以消除冲突，没有用整个 buffer 的包围盒代替访问集合。

## 条件与可追溯记录

环境：183 的 `/home/ang.gao/middle-main-20260922-RX6Blh`；Python 为
`/home/ang.gao/tilesight-source-venv-final-gvyoKK/bin/python`。
上游 TileSight：`7dd2179f0e8f89039cd1296b184750cde759fa5d`；TileLang 0.1.12。
`CUDA_VISIBLE_DEVICES=''`、`V2P_NUM_SMS=132`；官方 H200_SXM microbench 成本。
只执行 CPU 建 IR、lowering 和模型分析，不运行 GPU、NCU、CUPTI。

正式工具：`python -m tools.scan_middle_ir --output s1b-nine-r1 --workers 2 --timeout 360`
并逐项传入下表原 case ID。原参数唯一来源仍是 `tools/tileops_cases/cases.yaml`。
输出目录每项保存 case、capture、bundle、profile、native 和中间 IR；根目录保存
manifest、results.json/csv、summary.json。代码基于 e4f6097 的未提交工作树；
远端为代码副本，不能把 e4f6097 单独宣称为这些结果的全部实现身份，须同时核对 manifest 源码摘要。

## 结果

| case ID | 状态 | kernel body（μs） | II（μs） | 子进程总耗时（s） |
|---|---|---:|---:|---:|
| attention-decode-nosplit-f16-k8192 | complete | 189.483979 | 2.948263 | 20.297 |
| attention-mha-paged-decode-nosplit-k8192 | complete | 249.724641 | 1.945905 | 29.761 |
| attention-paged-decode-nosplit-k8192 | complete | 189.550653 | 2.948309 | 21.947 |
| deltanet-decode-fp32-b64-h16-d128 | complete | 147.041016 | — | 14.137 |
| gated_deltanet-decode-fp32-b64-h16-d128 | complete | 147.042133 | — | 14.588 |
| gated_deltanet-decode-native-b64-h16-d128 | complete | 73.521067 | — | 14.786 |
| gla-decode-fp32-b64-h16-d128 | complete | 55.640584 | — | 14.034 |
| unmapped-gqa-wgmma-prefill-8192 | complete | 1356.774267 | 2.602721 | 25.202 |
| unmapped-mha-decode-nosplit-8192 | complete | 249.591477 | 1.945859 | 26.353 |

没有 II 的四项使用官方有限 DAG 调度，再进入 kernel/grid 组合；报告明确是一个合法有限
执行候选，不是周期最佳 II。所有原前置、主体、后置实例及其依赖和 Work 均保留。
这里的时间是模型预测，不是实测，也不声称本轮验证了预测误差。

## 回归

访问证明修改完成后的183合同测试：233 passed、0 skipped，14.79s，
XML 为 `s2-access-contracts.xml`。新增周期修改的本地定向测试：32 passed，1.17s；
独立审阅的官方依赖跳过项须由远端最终回归补齐，不能计作已通过。

访问证明修改后的四个正式 example（`s2-access-public-r1`）均 complete，预测值与
此前 `s1-prelude-public-r2` 完全相等：GEMM 3302.427094456787 μs，GQA
516.8973663419234 μs，Sum 36.62140952380952 μs，GELU 71.23139047619047 μs。
后续周期修改仍需最终完整回归核对，不把较早的运行冒充较新的运行。

## 后续范围

其余45项已在 `s1b-remaining45-r1` 完成：3 complete、37 unsupported、4 failed、1 timeout。
两批manifest中362个源码文件摘要完全一致，去重合并为54项：12 complete，其他42项保留。
逐项快照见 `middle-ir-fixed54-s1b-results-20260922.json`。manifest SHA256分别为
`13c2a033a0eea22264025d032ec705daf3bcacd95feb09a8d53691659cd19f5a`、
`cec77b236964620c81709bbd74b3c2f07f7f5950dda66e6ae17d421f6d033fef`。
该快照是S1b检查点，不将后续S1c实现冒充该版结果。
