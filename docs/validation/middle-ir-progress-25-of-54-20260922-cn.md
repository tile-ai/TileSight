# 固定54项：25项成功的分批检查点

2026-09-22。不是统一版本最终验收；S0c 的 Layout 回归尚需 S0d 修复。
不得将此表当作全仓或 GPU 实测精度结论。

| 新通过原测例 | 正式批次 | kernel body（微秒） | 墙钟秒 |
|---|---|---:|---:|
| gdn-h-recurrence-tl-s8192 | s2a3-gdn-r1 | 542.777208 | 36.316988 |
| conv1d_kernel-explicit-f16 | s4b-five-r1 | 2.876715 | 13.684754 |
| gdn-prefill-grouped-replay-bthd-tl-s8192 | s4b-five-r1 | 85.459045 | 29.758892 |

前22项见前检查点。以上为正式 prepare/profile 和官方有限 DAG/grid，II 不适用。
CPU-only，证据根目录 `/home/ang.gao/middle-main-20260922-RX6Blh`。

## 单列的合法补充配置

用户批准增加 `deltanet-bwd-carry-s8192-stages1`，只改变 num_stages=1，原配置
不变，原54分母不变。最终 device shared 为180224字节；批次
`s2a3-carry-supplement-r1` complete，460.049508微秒，34.713216秒墙钟。
原 stages=2 的294912字节分配超过H200容量，其失败记录保留，不能算通过。

## 尚未闭合

- NSA topk 从360秒 values_work 超时推进至99.259658秒正式unsupported；剩余
  `nonuniform_source_pipeline_quantity:axis:0011.extent`，不计成功。
- general-prefill census 尚未处理已有 synchronization_attribute 参数角色。
- 两个 sliding 在旧 S0c JSON 编译输入下出现 Layout lowering失败，再用中间层
  分配估算时容量拒绝。此处不能认定原kernel真的超容量，须S0d原生输入重验。
- 公开GEMM暴露 S0c JSON clone 破坏Layout身份，旧S0c CODE PASS已撤回。

S4b 独立 CODE PASS；合同测试 `s4b-contracts-r3.xml` 98/98，9.77秒。
r2的4项失败为旧成本负例fixture未带semantic bundle，已补正式空KernelPlan及kwargs，
未绕过device/transfer校验，原有拒绝断言全部保持。

统一版本下54项、补充测例、四examples和最终审阅仍需完成。
