# GQADenseWsKernel：Python → TIR → semantic 首轮核对

## 范围与版本

本轮只取得高层 TIR、调用现有 semantic / source DAG 建图并检查结果。
不修改解析实现，不读取 generated CUDA、PTX、SASS 或二进制，不执行 kernel，不产生 latency / CUPTI 比较。

- TileOps 官方版本：`7435f7411ec797075a9f08c3b6d08f41feb01071`。
- 文件：`src/tileops/kernels/attention/gqa_dense.py`。
- 入口：`_gqa_dense_ws_kernel` 的 JIT 对象调用 `get_tir()`；跳过外层 lru_cache 包装，不调用编译入口。
- B=1、H=16、Hkv=4、D=64、float16、is_causal=False、sm_scale=0.125、softcap=0。
- 预定输入 Sq=Sk=8192；原始 TIR 保留动态序列长度，未在本轮执行后续 workload 值绑定与成本求解。
- 直接捕获 attention builder，不执行包含可选 RoPE 的 forward。
- 183 服务器，`tilesight-tl012` 环境，TileLang 0.1.12；具体加载路径见 capture.json。
- adapter 为当前未提交工作树的 src 快照，不冒充一个已提交版本。传输归档 SHA256：
  `fbaa4105836f460cf3b4f9cbb9dbd7b589c3b9120869ac1480d3fe3d7cba7ece`。

官方源码通过本地 git archive 固定版本后传到服务器；没有在服务器访问外网。

## 结果

| 检查项 | 高层 TIR | 当前 semantic / graph |
|---|---|---|
| 线程分工 | producer 256≤tx<288；consumer 0≤tx<128 和 128≤tx<256；保留 warp_specialize 属性 | 分支条件保留，但 source thread partitions 为空，resolved actor 只有 generic |
| 输入搬运 | 4 处显式 tma_copy 静态调用点 | 4 处识别为 tl.tileop.tma_copy |
| 矩阵乘 | 12 处 wgmma_gemm 静态调用点，包括首轮、正常循环、尾部循环和末轮 | 12 处识别为 tl.tileop.wgmma_gemm |
| 同步调用 | arrive、parity wait、named barrier、storage sync、WGMMA wait 均保留 | 22 个 barrier、28 个 wait、6 个 sync；调用已记录不等于交接约束已验证 |
| K/V 双缓冲 | Ks、Vs 均为 (2,128,64)，保留 k%2、(k−1)%2 和 parity | buffer shape 保留，pipeline buffer capacity 仍为 null |
| 周期循环 | producer / consumer 均为显式 serial 循环，异步操作与等待位于循环内部 | periodic annotation 为 0，readiness 为 not_applicable |

当前返回 semantic/tree `complete`，172 phases、263 dependencies、38 carries、4 pipeline buffers。
这些是尚未按 8192 绑定并消除无效分支的静态结构计数，不是执行次数；
也不能据此宣称整个异步流水解析正确。

同步调用分布：ptx_arrive_barrier 15，mbarrier_wait_parity 16，tvm_storage_sync 6，
named_barrier_arrive 7，wait_wgmma 12。这里 `ptx_arrive_barrier` 是高层 IR 中的 intrinsic 名称，
不是读取 PTX 编译产物。

## 已定位的结构性缺口

### 线程分区规则只处理一组 if/else

`branch_partition.infer_warp_specialized_partitions()` 要求同一个 conditional branch 同时具有
true_region_id 和 false_region_id，再查两个分支之间的 shared-buffer 数据流。

本例 producer 与两个 consumer 是三个独立 if，其中 consumer 来自 `T.ws` 的高层展开。
这些条件没有 else。因此当前规则直接跳过，实际调用结果为空。
这不是 Python / IR 缺少线程信息，而是规则不能覆盖并列线程域的结构。

### 显式异步循环未形成 periodic region

现有默认周期识别主要依赖 pipelined / persistent 循环或显式提示。
本例用 serial 循环、模 2 槽位、ready/free barrier 和异步矩阵乘表达软件流水，
不能将 serial 理解为所有操作完成时间串行相加。

### 双缓冲与同步关系尚未完成核对

Ks/Vs 的双槽形状及索引已在树中，但没有进入 pipeline buffer 的容量字段。
还需要证明两个 consumer 都消费完后槽位才能复用，以及 named barrier 的跨组交接、
wait_wgmma 对结果可用性的约束。不能只按 barrier 调用数量判定同步建模正确。
Qs 第一维也等于 2，但表示两个 consumer 的行切片，不是流水双缓冲；不得仅凭维度值猜容量。

## 下一步顺序

1. 先讨论并验证通用线程域分区：支持并列条件与显式 warp_specialize，不识别 kernel family。
2. 绑定 Sq/Sk=8192，核对每个 consumer 的首轮、63 轮主循环、空尾部循环和末轮 PV。
3. 逐一核对 ready/free、槽位/parity、QK[k] / PV[k−1]、softmax 状态和跨 consumer 交接。
4. 上述事实成立后再交给 TileSight 计算重叠、II 和完整时间；本轮不修改成本表。

## 复现与证据

- 检查脚本：`tools/inspect_gqa_dense_ws_ir.py`，`--analyze` 只增加 semantic 与建图检查。
- 原始首次捕获：`artifacts/gqa-dense-ws-20260910/capture/`。
- 最终核对：`artifacts/gqa-dense-ws-20260910/semantic-final/capture.json`、`kernel.tir.txt`、`bundle.json`。
- 远端隔离目录：`/home/ang.gao/gqa-ws-ir-7435f741-TQPtYO`。
- 中间 semantic 输出不是最终核对：曾因检查脚本直接 JSON 编码内部 frozen metadata 失败；
  已改为输出明确的条件字段并在 semantic-final 成功重跑，未修改 adapter 实现。

旧 95ba6cae / GQAPrefillDenseFwdKernel 的结果不用于本例结论。
