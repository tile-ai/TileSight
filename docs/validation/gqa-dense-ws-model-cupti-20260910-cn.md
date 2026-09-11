# 新 GQA：模型预测与 CUPTI 对比

日期：2026-09-10。实验只新增测量和分析工具，未修改 kernel、解析器、成本模型或正式预测。

## 1. 结论

当前正式预测明显低于本次锁频 H200 的 kernel 时间，三组主要场景均未达到 10% 误差目标。
这轮证明的是新路径能够完成分析，并不证明预测已经准确。

| 场景 | 正式预测 / µs | CUPTI / µs | 有符号误差 |
|---|---:|---:|---:|
| Sq=Skv=8192，softcap=0 | 339.491 | 731.611 | -53.60% |
| Sq=Skv=16384，softcap=0 | 1357.965 | 2868.380 | -52.66% |
| Sq=Skv=8192，softcap=50 | 603.449 | 1031.273 | -41.49% |

CUPTI 列为三次独立进程的中位数再取中位数；每个进程记录 20 次 kernel。
误差定义为 `model / measured - 1`。正式预测来自上一轮冻结 JSON，没有根据本次实测重新选择参数、成本或排程。

加上同地址对照，总计 12 个独立进程、240 次正式 kernel 记录。全部组的时钟、进程间中位数波动及进程内 P90−P10 检查通过。

| 场景 | 第一轮中位数 / µs | 第二轮 / µs | 第三轮 / µs |
|---|---:|---:|---:|
| 8192，轮换地址 | 732.395 | 731.611 | 731.147 |
| 16384，轮换地址 | 2868.380 | 2868.301 | 2868.428 |
| 8192 + softcap，轮换地址 | 1031.273 | 1031.177 | 1031.609 |
| 8192，同地址 | 730.427 | 730.555 | 732.379 |

## 2. 身份和参数

- Adapter 基线：`819369d`，分支 `feature/ir-python-tilesight-h200`。
- TileOps：`7435f7411ec797075a9f08c3b6d08f41feb01071`。
- Kernel：`tileops.kernels.attention.gqa_dense.GQADenseWsKernel`；builder 为 `_gqa_dense_ws_kernel`。
- TileSight：`48e4158459bee5df830ae4ab7dda541edaa3dc4d`，官方 H200 microbench 配置。
- B=1，Hq=16，Hkv=4，D=64，FP16，非 causal，sm_scale=0.125，无 RoPE。
- 默认 block_M=128、block_N=128、nsK=2、nsV=2、threads=384。
- 输入布局：Q/O 为连续 BSHD；K/V 为连续 BSHkvD。GQA 分组比为 4。
- 8192 的 grid 为 `(64,16,1)`；16384 为 `(128,16,1)`；block 均为 `(384,1,1)`。
- kernel 源码 SHA256：`1bba989b38058510e60cb431c89d74281a9ca6763796e6a82a9a90a72c956c54`。

每次测量独立生成 TIR，并与模型 gate 中的源码哈希、TIR 哈希、specialization、输入值逐项对照。
因此不只是类名相同；参与比较的程序及参数也一致。

## 3. 测量条件

- 服务器：183 / `hd03-gpu2-0031`，GPU 1，NVIDIA H200，132 SM。
- GPU UUID：`GPU-3a3112ff-837c-3b87-38d1-cb203d656589`。
- 观测 SM 时钟 1500 MHz、显存时钟 3201 MHz；运行前后及过程中记录设备状态。
- Python 环境：`/home/ang.gao/miniforge3/envs/tilesight-tl012/bin/python`。
- TileLang 0.1.12，PyTorch 2.10.0+cu129，驱动 595.71.05。
- Nsight Systems 2025.6.3，`--trace=cuda --sample=none --cpuctxsw=none`。
- CUPTI Activity 的 `end-start`，不使用 CUDA event，也不使用 Python 调用墙钟时间。
- `cudaProfilerStart/Stop` 包围 20 次调用及末尾同步；编译、输入准备、正确性检查、10 次预热在捕获区间之外。
- `TILELANG_DISABLE_CACHE=1`，每个独立测量进程重新编译。此项是编译缓存，不是硬件 L2 刷新。
- 调用公开 kernel 构造出的同一个 JIT 对象，不经过 Op.forward，也不加入 RoPE 或其他预处理。
- 主实验预先克隆 20 组相同数值、不同地址的 Q/K/V；预热使用另一个地址组。各组输入独立于目标调用创建。
- 不手工刷新 L2；轮换地址用于减少跨次目标调用的地址复用，并不声称每次所有 cache line 都是冷的。
- 输出由原 JIT wrapper 分配，保留到捕获结束；分配的 CPU/API 时间不进入 kernel Activity duration。
- 同地址对照仅测 8192、softcap=0，其他参数不变。
- trace 必须恰好出现 20 次同一个 `main_kernel`，且 launch signature 一致；不能混入其他 CUDA kernel 后取总时间。

固定随机种子 20260910。数值检查使用独立 FP32 attention 计算：抽取 Q 行
`0,1,63,64,127,128,N/2,N-2,N-1`，覆盖全部 heads 和全部 K/V 列；容差 rtol=0.01、atol=0.001。
这是抽样正确性检查，不冒充全输出验证。原始 metadata 保存最大绝对误差。

## 4. 对误差的初步定位

### 已排除或收窄的解释

- 不是测错旧 GQA：源码和 TIR 身份均核对。
- 不是把 Torch 预处理或多个 kernel 的耗时相加：捕获窗口中只计目标 kernel。
- 不是几十微秒测例的计时噪声：目标为约 0.73–2.87 ms，独立重复稳定。
- 不是误差只发生在一个输入规模：N 翻倍后模型时间恰好四倍，实测约 3.92 倍，比例差持续存在。
- softcap 已进入模型：模型增加约 263.96 µs，实测增加约 299.66 µs；不能说模型完全漏掉 softcap。
- 8192 同地址重复调用为 730.555 µs，轮换地址为 731.611 µs，仅相差约 0.14%。本次跨次调用地址复用不是大误差的主要来源；这不等于已经验证 kernel 内部的缓存模型。

### 必须保留的条件差异：频率

官方 `H200_SXM.set_to_microbench()` 的 `base_freq/max_freq` 配置为 1.73 GHz，
本次 GPU 为 1.50 GHz。官方吞吐表是固定实测数值，不能仅改一个 freq 字段就认为所有资源已完成重标定。
本轮不修改该表，也不将完整预测乘频率比例伪装成新的正式预测。

1.73/1.50 约为 1.153，单凭这个比例不能解释 2.1 倍以上的时间差。
因此本表是“当前正式配置 vs 当前指定锁频设备”的结果，不是已消除频率差异的纯算法误差实验。

### 驻留数及 grid 组合的敏感性

正式路径从 threads/shared 声明推得 2 CTA/SM，不包含寄存器约束。
只改变官方 `model_native` 的驻留输入，保留所有 phase cost、有限 CTA 时间和资源服务总量：

| 场景 | 正式 2 CTA/SM / µs | 诊断假设 1 CTA/SM / µs | CUPTI / µs |
|---|---:|---:|---:|
| 8192 | 339.491 | 489.764 | 731.611 |
| 16384 | 1357.965 | 1941.101 | 2868.380 |
| 8192 + softcap | 603.449 | 828.314 | 1031.273 |

这不是修正后的模型，也不是测得的 occupancy，只说明 grid 对该输入敏感，且即使取 1 仍存在余差。
CUPTI trace 同时保留了寄存器和 shared-memory 元数据作为运行事实，未输入模型；本轮没有采集实际驻留 CTA 轨迹。

### 尚不能从总时间确定的部分

剩余差异可能涉及官方单资源吞吐到该 workload 的适用性、源 DAG 的可重叠程度、实际指令发起与同步开销等。
仅凭 kernel 总时间不能区分它们，也不能反推出实测 II 或每个 phase 的实测时间。
不据此修改依赖，不给某个 phase 添加拟合常数，不宣称已经找到唯一根因。

## 5. 文件与复算

- `tools/measure_gqa_dense_ws_cupti.py`：固定测例、抽样正确性和 CUPTI 捕获窗口。
- `tools/run_gqa_dense_ws_cupti.py`：独立进程、设备监控、导出原始 trace、单 kernel 身份检查。
- `tools/summarize_gqa_dense_ws_cupti.py`：从原始 CSV 重算统计量、对照冻结模型身份、独立调用官方 grid 接口做敏感性分析。
- `docs/manifests/gqa-dense-ws-model-cupti-20260910.json`：全部参数、逐次时间、三轮统计、时钟、模型哈希、敏感性结果及原始文件哈希。
- `docs/manifests/gqa-dense-ws-cupti-20260910.tar.gz`：原始 CUPTI 报告、SQLite/CSV、metadata、TIR、运行命令、日志和时钟记录。

原始证据归档 SHA256：`9f59d32de87798ada323891b30256ed817f60d4976eaebee77ef5061cfea55fe`。

原始远端目录：`/home/ang.gao/gqa-dense-cupti-20260910-0r8iao`。

计时解析器已有测试本轮重跑：38 passed。新增工具通过 Python 语法编译检查。
本轮未 commit/push，未进行模型修改或新的定标。
