# Sum/ReLU 大档缓存条件对照：执行前记录

只读诊断，不修改模型、定标或利用率；固定 H200 memory/compute=0.9。先 Sum 后 ReLU。

对象：TileOps 原有 ReduceKernel(sum, 16384×8192, FP16, block_m=2, threads=128) 和 ReluFwdKernel(2²⁷, FP16, register_copy, threads=256, num_per_thread=8)。
环境沿用上一轮 183 GPU1，SM1500MHz、显存3201MHz；相同源 PrimFunc 与配置。每种条件三个独立进程，各 warmup5 次、捕获20次。

三个条件：

1. warm：复用同一输入地址，复现上一轮条件。
2. rotate：预先建立20个互不重叠的输入副本，数值完全相同；捕获时每个输入只用一次。未改变输入分布，不把地址变化和数据压缩率混在一起。
3. scrub：复用原输入地址，每次被测 kernel 前在同一 stream 写入512MiB独立缓冲区并完成执行。它是缓存扰动/驱逐对照，不声称CUDA提供了严格flush指令，也不声称已测出零命中率。

正确性、分配、初始化、副本构造都在捕获前；不把它们计入被测 kernel 时间。scrub 的 torch fill kernel 会出现在 CUPTI 中，按明确记录的身份单独列出，不能混入 TileOps 时长或隐去其存在。
仅取该进程中唯一名称 main_kernel 的20条活动；其余活动原样保留并统计。kernel身份由固定入口、PrimFunc hash、配置、block/grid及计数核对，不通过耗时范围筛选。

时长为 CUPTI end-start，不使用 CUDA Event。频率按0.5秒采样并保存前后记录；采用同样5%组内/组间稳定条件，波动则原样披露，不选择对模型最有利的会话。
原始 CUPTI 基线不覆盖；新数据只回答地址复用/缓存扰动的敏感性，不能仅凭总时间证明hit rate或DRAM物理流量。
不采需额外权限的NCU计数器，不修改服务器权限或锁频设置。

## 观察后的追加对照（执行前说明）

首轮 Sum 的 rotate 与 warm 接近，但 scrub 更慢。因为 scrub 在独立缓冲区写入后还有同步，不能把差异只归于缓存。
追加 sync 条件：同一输入地址，每次目标 kernel 前仅 synchronize，不运行512MiB fill。其余参数、三组采样及正确性条件不变。输出到单独目录，不覆盖首轮数据。
此对照用于分离同步/排队间隙与缓冲区扰动的影响，不用于选择更接近模型的测量基线。
