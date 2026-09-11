# GEMM 与 softcap Attention：同配置 CUPTI 对比

2026-09-11。只补测和记录，不修改 kernel、语义解析、成本或调度模型。

## 测的具体对象

本次测量对应重构分支 fresh-source 验证及 CTA 实验分支的同一组 Python 示例，不是根据名称找另一份实现：

| 项目 | GEMM | Attention |
|---|---|---|
| Python文件 | `examples/kernels/gemm.py` | `examples/kernels/softcap_attention.py` |
| 构造函数 | `build_kernel` | `build_kernel` |
| 形状 | M=N=K=8192 | B=1，H=Hkv=16，S_q=S_kv=8192，D=64 |
| 数据类型 | FP16输入/输出、FP32累加 | FP16输入/输出、FP32累加 |
| tile | 128×128×64 | 64×64 |
| 源码threads / stages | 128 / 3 | 128 / 2 |
| 其他选项 | transpose_B=True，关闭swizzle | softcap=50，无causal mask |

这里的Attention是仓库的softcap示例，**不是FA3，也不是TileOps GQADenseWsKernel**。其公式先对原始QK施加 `50*tanh(QK/50)`，再乘 `1/sqrt(64)` 做softmax；参考计算遵守同一顺序。

测量前核对新生成TIR的SHA256与 `artifacts/cta-residency-20260911/formal.json` 完全一致。汇总时另校验Python文件SHA256、factory参数和specialization与重构版原始结果一致。不将旧的其他GEMM/Attention测例实测值混入本次比较。

## 测量条件

- 服务器183，GPU0 H200，UUID `GPU-a4b256c9-c56a-0ef5-19fa-482196cc3274`，当前SM1500 MHz、显存3201 MHz。
- 测量前GPU0没有其他进程；GPU3上有其他用户进程，本次不使用GPU3。
- Python3.12.13，TileLang0.1.12，PyTorch2.10.0+cu129，Nsight Systems2025.6.3。
- 每种kernel分别测固定输入地址和8组轮换输入地址，各3个独立进程，每进程30次目标kernel。
- 每进程重新编译，不用编译缓存；先进行采样行正确性检查，再预热20次，各输入组也先执行一次。
- `nsys --trace=cuda --capture-range=cudaProfilerApi`，只在预热后开始采集。使用CUPTI Activity的kernel duration，不使用CUDA event或CPU调用耗时。
- 不显式刷L2；轮换策略只说明工作集和地址变化，不宣称每个访问都是冷缓存。GEMM单组输入256 MiB，8组2 GiB；Attention单组48 MiB，8组384 MiB。
- 正常JIT接口负责分配输出；每次输出保留至采集结束，记录所有输出地址。不把主机分配耗时算作kernel duration；CSV严格检查每轮只有一个kernel名称及30个实例。
- 两例都检查9个代表行，覆盖所有输出列/heads；这不是逐元素验证完整输出。记录误差及容差，不用正确性校验耗时作为测量。

## 结果与解释

最终数值见同目录证据中的 `comparison.json`，统计方法为三个独立进程中位数的中位数；误差为 `(模型/CUPTI-1)*100%`。模型时间均为kernel-body，不含host dispatch。

主对照采用轮换地址组；两种策略均保留，不选择更接近模型的一组：

| 测例 | CUPTI µs | 重构版预测 µs | 重构版误差 | 实验分支预测 µs | 实验分支误差 |
|---|---:|---:|---:|---:|---:|
| GEMM，轮换地址 | 2063.352500 | 2615.295347 | +26.75% | 1555.028838 | −24.64% |
| softcap Attention，轮换地址 | 6365.723000 | 1176.696156 | −81.52% | 605.833437 | −90.48% |
| GEMM，固定输入地址 | 2063.464500 | 2615.295347 | +26.74% | 1555.028838 | −24.64% |
| softcap Attention，固定输入地址 | 6365.531000 | 1176.696156 | −81.51% | 605.833437 | −90.48% |

轮换地址的三轮中位数：GEMM为2063.673、2062.793、2063.3525 µs；Attention为6365.723、6365.915、6365.275 µs。轮间相对跨度分别约0.043%、0.010%。因此这里的大差异不是轮间计时不稳定造成的，不能解释为已经对齐实测。

频率质量检查：轮换地址两例、固定地址Attention的所有0.25秒采样均为1500/3201 MHz。固定地址GEMM的全进程监测出现1305/3201 MHz，无法由目前记录确定是否落在目标采集区间；因此该组 `stable=false`，不宣称全程锁频，也不删除该数据。其时间仍与轮换组几乎一致。

所有12轮均通过采样行正确性检查；GEMM最大绝对差约0.12732（FP16输出，atol=0.15/rtol=0.01），Attention约2.774e-5（atol=0.002/rtol=0.02）。每轮确实只含30个目标kernel activity。

CUPTI记录的launch分别为GEMM grid=(64,64,1)、Attention grid=(128,16,1)，二者实际block=(256,1,1)。这些属于实测记录，不作为本轮模型输入，也没有因此引入CUDA/SASS解析。

重构版保留冻结时行为；实验分支含多CTA组合和表达式复用。本次GEMM、Attention两版phase timing相同，完整时间差异来自跨CTA组合。实测与两者的差异不能单凭数值归因到某一个phase，也不能认定驻留数更多就一定更准确。

本记录不把softcap Attention的误差泛化到FA3或GQA，也不把“分析得到complete”表述为“精度验证通过”。本轮未调整系数或利用率。

## 工具、证据与失败记录

- 采集工具：`tools/measure_source_examples_cupti.py`。
- 汇总工具：`tools/summarize_source_examples_cupti.py`。
- 远端独立目录：`/home/ang.gao/gemm-attention-cupti-20260911-gaZICq`。
- 有效GEMM数据位于 `measurements-v2/`；有效Attention数据位于 `measurements-attention-v3/`。
- 本地证据：`artifacts/gemm-attention-cupti-20260911/`，汇总在其 `comparison.json`。原始归档 `gemm-attention-cupti-evidence.tar.gz` SHA256：`3343f1257342b9a6d47e281caf2b38467088ec055fc1c4d40b376160c5eda075`。
- 保留每轮命令、输入/地址、来源摘要、正确性结果、设备监测、完整日志、`.nsys-rep`、SQLite及两个原始CSV。

采集脚本调试时有两次计时前失败，原始记录保留：

1. GEMM的 `T.empty` 已声明输出，不能在compile时再用 `out_idx=[]` 覆盖。改回正常返回约定后运行。
2. Attention的 `out_idx=[3]` 写在 `@tilelang.jit` 上，不在取得的PrimFunc内。测量脚本补充该调用参数后运行。

两项仅是测试工具对既有返回约定的接入，不修改PrimFunc/kernel。失败轮没有产生目标计时数据，不纳入统计；六轮已完成GEMM没有因Attention工具修正而重跑。
