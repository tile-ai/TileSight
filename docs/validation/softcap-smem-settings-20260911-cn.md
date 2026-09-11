# softcap Attention：shared-memory 启动属性对照

2026-09-11。按用户要求检查：不再把每CTA允许的动态shared-memory上限设为required bytes，是否改变CTA驻留和速度。

## 实验边界

没有修改共享的TileLang/TVM安装、正式adapter、kernel Python/TIR或模型结果。在独立进程内使用Cython主机启动封装，附加CUDA属性设置与查询函数；先测同封装的原配置作对照。所有组的纯设备CUDA源码SHA256必须与前次实测来源重新编译的代码完全一致，否则拒绝测量。

Cython封装是为了取得该kernel的函数句柄并在主机端更改属性，不是另写一个计算kernel。它与此前TVM FFI后端不同，因此比较以本实验的Cython control为基准；不宣称二者编译出的二进制逐字节相同。

不改变launch的真实分配：每CTA动态shared始终40960 B（40 KiB）、静态1024 B、256 threads。提高的是**允许上限**，不是让每个CTA实际申请更多空间。

## 四组设置

| 名称 | MaxDynamicSharedMemorySize | PreferredSharedMemoryCarveout |
|---|---|---|
| control | 原required=40960 B | 默认-1 |
| max_dynamic_limit | 设备每block opt-in上限减static=231424 B（226 KiB） | 默认-1 |
| max_carveout | 原required=40960 B | 显式100%，请求最大shared份额 |
| both | 231424 B | 显式100% |

设置后读取CUDA function attributes，记录调用是否成功及实际返回值；使用 `cudaOccupancyMaxActiveBlocksPerMultiprocessor`，传实际256 threads与40960 B，查询理论驻留上限。该查询不需要管理员权限，但**不是NCU实测active CTA/warp轨迹**。读取的preferred carveout也不等于驱动最终采用的SM容量。

## 计时和证据

183 GPU0 H200；每组3个独立进程、每进程30次CUPTI kernel activity，随机种子和测例与前次一致。固定输入地址，输出由正常wrapper分配并保留，20次预热，编译/准备/抽样正确性检查在捕获范围外。不使用CUDA event，不改时钟或清L2。

每轮检查只有一个目标kernel、30个实例，并保存源码/TIR摘要、host wrapper、属性前后值、设备状态、正确性、CUPTI原始CSV/SQLite/nsys-rep。当前记录前后设备状态，不冒充全程时钟监测。

工具：`tools/probe_softcap_smem_settings.py`；复用 `tools/measure_source_examples_cupti.py` 的固定输入和正确性逻辑。远端独立输出：`/home/ang.gao/gemm-attention-cupti-20260911-gaZICq/smem-settings/`。

## 完成结果

测例是 `examples/kernels/softcap_attention.py`：B=1、H=16、Q/KV长度8192、D=64、softcap=50，非因果、FP16；不是 TileOps GQADenseWsKernel 或 FA3。

下表时间为每个进程30次捕获的中位数，再对3个进程取中位数。

| 设置 | CUPTI kernel 时间（µs） | CUDA occupancy API 上限（CTA/SM） |
|---|---:|---:|
| 原 required bytes | 6366.2035 | 1 |
| 允许上限改为226 KiB | 6366.4110 | 1 |
| 仅请求最大 shared-memory 配额 | 6366.3955 | 1 |
| 两者同时修改 | 6366.1390 | 1 |

共12个独立进程、360次目标kernel捕获；所有进程的抽样正确性检查通过。各组差异不到0.004%，没有观察到性能提升。属性查询确认修改成功，但寄存器属性仍为240/thread，CUDA理论驻留上限仍为1。结合此前原配置NCU报告中的寄存器限制1 CTA/SM，不能把原先的驻留限制单独归因于 shared-memory 配额。

这不证明修改后驱动仍选择64 KiB/SM；该实际容量尚需下一节NCU验证。也不将本次CUDA occupancy API查询冒充修改后的NCU实测驻留。

原始结果保存在 `artifacts/gemm-attention-cupti-20260911/smem-settings/results.json`，同目录保留各进程的参数、正确性、属性、CUDA主机封装和CUPTI原始证据。归档 `artifacts/gemm-attention-cupti-20260911/smem-settings-evidence.tar.gz` 的SHA256为 `3a80e17e50d68c8675d7c6a89e0a2feec774423c34d457248d4a8b0f8f13ab56`。

## NCU 后续检查

当前SSH不能免密sudo，没有绕过权限。准备了用户在183终端运行的 `tools/run_softcap_smem_ncu.sh`：先检查GPU0空闲，再独立采集四组LaunchStats/Occupancy，输出新目录，不修改驱动或既有数据。

它用于进一步确认每组**驱动实际选择的SM shared-memory容量**，与本实验CUDA查询的理论CTA上限分开报告。
