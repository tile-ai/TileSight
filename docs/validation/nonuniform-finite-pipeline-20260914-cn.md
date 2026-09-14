# 非均匀 CTA 有限流水：验证记录

状态：实施、隔离安装验证和独立最终审阅 PASS。设计见[有限流水方案](../design/nonuniform-finite-pipeline-20260914-cn.md)。下述 CPU 结构证明、完整模型和旧观测重放分开记录，不冒充新 CUPTI 精度验证。

## 1. 源程序及完整数量

固定 TileOps `7435f7411ec797075a9f08c3b6d08f41feb01071`，从 `_bmm_fp8_persistent_ws_kernel` 的 Python builder 重新取得高层 TIR。参数为 batch=8、M=N=K=8192、FP8 e4m3fn 输入、FP16 输出、tile=128×256×128、3 stages、384 threads、132 CTAs；未运行 NVCC。

TIR SHA256 为 `7495bbfa8dd8688f13be1f6dc1999e2baeaa2332fd7e9ffe30de07be447d8699`，与旧捕获相同。动态 `clear_accum=(kk==0)` 现保留为表达式；新图为 79 phases、65 dependencies、10 carries，旧图 63 dependencies、8 carries 的缺口已解释，未覆盖旧证据。

完整 source semantic digest：`3057216aca1c83953913c0a243120489d2b6277bbd31c38321094b48e70fb34d`。

| 项目 | CTA bx=0 | CTA bx=16 |
|---|---:|---:|
| 等价组成员 | 16 | 116 |
| 源外循环次数 | 126 | 126 |
| 条件成立的主体次数 | 125 | 124 |
| 每 consumer 的 WGMMA 次数 | 8000 | 7936 |
| 同步 action | 181006 | 179561 |
| 完整 phase 实例（含零工作端点） | 238012 | 236111 |
| 实际 workload owner 实例 | 116509 | 115580 |
| 访问实例 | 189128 | 187615 |
| 读取版本 | 122000 | 121024 |
| 有序异步累加关系 | 15998 | 15870 |
| 未解依赖 | 0 | 0 |
| CPU 证明时间 | 168.61 s | 166.86 s |

三个实际源线程域各为 128 线程。没有裁掉源循环、每轮重置状态、复制 producer/consumer 工作，或者将 WGMMA 连续提交改成逐条等待完成。

完整 CTA 分组约 3.4 s，不构建 132 份事件图。跨 CTA 输出地址验证约 52.77 s，33,264 个候选点中有 32,768 个有效输出矩形；按各维区间排序完成检查，没有全对全比较。证明范围为语义 buffer 的存储身份，不能据此声称实测指针一定不别名。

## 2. 已发现并修复的问题

- 嵌套线程条件需要与祖先域求交，才能表达三个实际 warpgroup；公共操作不复制到每组。
- 环形槽和 parity 依赖跨循环本地状态，需要保留实际前态，不按变量名绑定。
- 动态 clear 标志不能对 IR 文本调用 `bool()`。只经 primitive 参数消费的标量也必须纳入状态查询。
- WGMMA 有序累加访问不等于完成到下一次提交的依赖。访问协议需同时用于读版本证明和后端 Tensor 资源顺序校验。
- 有限执行类直接提交官方有限调度，不以周期折叠失败作为入口；不能伪造 II 或最优性。
- 驻留计算所用字节宽度 helper 补齐已支持的四种 FP8 编码。编码后缀不是位宽。

## 3. 集成验证进展

完整原始事实的官方 Work/Timing、两组有限调度及单波组合已通过。125 轮代表的完成时间为 8.124261060 ms，124 轮代表为 8.059359155 ms，单波结果为 8.124261060 ms。结果是有限源顺序候选，II 未提供、search_complete=false；没有比较本例 CUPTI，也没有宣称最优排程。最终隔离安装包从 Python 文件调用 `profile_source_file` 同样得到上述结果，耗时 391.043 s，semantic/native 均 complete，`source_pipeline_error=null`。

首次完整 CPU 成本/调度/组合耗时 942 s，其中后段有明显的证据序列化开销。有限结果的网格摘要现引用已验证投影与成本、候选摘要，不再为计算一个摘要完整展开所有实例；原始完整证据仍可导出。该优化不改变成本或排程。

GQA 使用第 2 步原始 NCU observation 重放，无重新采集。首次重放仍未采用访存：两个 TMA 每 CTA 真实发生 64 次，每次 Work 与 payload 均为 16 KiB，但 cache 的代表切片报告因子为 1。已按独立单次 Work 字节证据核查切片与实例的对应，保留因子作为报告元数据，不再误作实际执行次数。

修正后 GQA 正式联合结果 complete，执行条件及 DDR/L2 的读写四组观测均采用，分配和还原总量守恒。纯模型保持 502.698636550 µs，联合变为 503.912245014 µs。K/V 两访问各有 65536 个全网格发生次数，未再次乘 64。NCU 原观测摘要前后不变。

相同代码快照下，其他三例纯模型/联合重放逐浮点值保持不变：

| 测例 | 纯模型 µs | 联合 µs |
|---|---:|---:|
| GEMM 8192³ | 2671.755831319 | 3121.908706118 |
| Sum 8192² | 36.621409524 | 37.814647619 |
| 旧 v1 GELU | 71.231390476 | 71.246403348 |

这些是旧真实观测重放，不是新一轮 GPU 采集。

183 第一版隔离安装包定向回归 196 passed，加载路径确认来自新 venv 的 site-packages。后续有限摘要优化使用第二版 root wheel，补充的两个摘要合同测试通过，完整正式文件入口通过；没有重复运行整套长验证。正式入口所得全网格 inner owner 次数为 1048576、有效工作 tile 次数为 16384、入口次数为 132；两类有序异步关系分别消费 15998/15870 条。该验证设置 `CUDA_VISIBLE_DEVICES=""`，仅加载 TileLang 构建高层 IR，没有执行 GPU kernel，也没有调用 NVCC。

本阶段的能力边界仍是：非均匀执行类的纯模型时间支持已验证的单波、1 CTA/SM、跨 CTA 数据独立的结构；非均匀执行类的 runtime 访存反馈留作未支持项。GQA 的统一有限执行次数反馈已验证，不能把它扩称为所有动态执行类都能反馈。

独立审阅者复核了最终安装包结果、两类 identity 的确定性重算、candidate/grid 摘要一致性、工作次数和流量守恒，最终结论 PASS。三个 guard 前的算术 phase 每个保留 126×132=16632 次，属于无条件外轮工作，不是重复计数。未以重跑长测试替代证据审阅。

## 4. 原始证据

大文件置于仓库旁 `stage3-finite-pipeline-20260914/`，不加入 Git。

- `fresh-bmm-bundle.json`：完整新事实，SHA256 `73d3379fa658f52cf5356141b47176d626ce7d7339bcb3905ce1bbc2fe42823a`。
- `full-finite-proof-bx0.json`：SHA256 `2f549743f1fa8c9db6d82fa8118ecbf39ba412b35e0d20f1fb796858fd542754`。
- `full-finite-proof-bx16.json`：SHA256 `7a6c54f1cd12413f3542303691705fc3d5fa1740111e648a69e6226349e3d8a9`。
- `full-finite-proof-probe.py`：完整 CPU 结构复现工具；事件上限显式为 1,000,000。
- `cost-preflight.json`：静态成本绑定预检。
- `gqa-replay-GCqcYEF6/result/`：第一次旧观测重放及未采用原因。
- `gqa-fixed-replay-dgO2vD17/`：修正后 GQA 及三例既有观测重放；归档 SHA256 `2e6725bf5d50b6022100f9db0a99062afd25c26c35ee0e8a3c18e13811637c5b`。
- `final-file-gate-result/summary.json`：最终安装包正式文件入口，SHA256 `c11cf12f4016e002574b7afc50c722061c51f5f2c745dec34dbd29f49f865f3f`。
- `wheel-final02/tilesight_for_tilelang-0.3.0-py3-none-any.whl`：最终 root wheel，SHA256 `cb9e3939e60dbf5c50625844bfdc55cca5da9707f31ca847f24f000a00059bbd`。

183 新工作目录为 `/home/ang.gao/nonuniform-pipeline-20260914-SA70UEzN`；旧 stage2 原始采集和安装环境未修改。
