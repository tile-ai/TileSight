# H200 WGMMA 单 CTA 驻留假设与验证

2026-09-11。用户批准先采用简单策略，避免引入编译产物解析或复杂寄存器模型。本轮只改实验分支，不改 refactor 冻结副本，也不修改 TileSight、kernel 或已归档的历史证据。

## 策略与信息来源

H200 后端复用已有 `MmaLoweringPolicyEvidence`。它由高层 TIR 的 tile-op builder、线程域及目标架构，通过 TileLang 的指令选择查询产生，不执行 kernel 编译。只有仍属于当前语义树 contraction 操作、唯一且 exact、目标为 sm_90/sm_90a、指令选择为 cuda.wgmma 的证据才触发策略。不是按 kernel 名称或 GEMM/Attention 类别分类，也不将所有 T.gemm 都当作 WGMMA。

- 有上述证据：采用 `h200.wgmma_single_cta.v1`，向 TileSight 提交 1 CTA/SM。
- 无上述证据：保留原 threads/warps/blocks/shared 声明容量估计；不猜测 WGMMA。
- 缺失、重复冲突、非 Hopper 或非 WGMMA 的选择不触发该策略。
- 即使触发策略，源声明已超出容量仍报错，不用强制 1 掩盖不可容纳的资源需求。

这是用户批准的**建模假设**，不是 WGMMA 的硬件限制，不代表已经静态推导出寄存器分配或实测 occupancy。当前实现仍未加入通用 fragment 寄存器需求估计。其他路径的未知寄存器限制仍按原约定披露。

## 接线与报告

统一入口位于 `source_pipeline_grid.py::source_launch_residency`。普通有限区域、互斥场景、静态周期区域以及有限 CTA 汇总桥复用该入口；不复制一套按算子分类的判断。

报告保留原 `source_capacity_ctas_per_sm`、各项 `capacity_limits`，新增 `source_limiting_resources`。`modeled_ctas_per_sm` 和 `selected_ctas_per_sm` 是采用策略后的值。`residency_policy` 记录策略 ID、是否硬件限制（false）、是否估算寄存器（false）、触发的 operation/evidence ID、指令选择及假设文字。实际官方提交值仍由 `grid_summaries[].provenance` 记录。

策略只改变 grid 驻留环境及相应 full/tail wave 组合，不改变 Phase Timing、workload 数量、依赖、微基准数据或官方成本公式。已有 persistent 工作分派内部的单 work-unit 合同未改。

## 限定回归

在183的独立目录 `/home/ang.gao/wgmma-residency-policy-20260911-90WFaw` 运行。使用既有 TileLang v0.1.12 环境、固定 TileOps checkout、TileSight 48e4158；隐藏 GPU 并用抛错保护禁止 JIT compile。调用正式 `profile_source_primfunc`，从真实 builder 重新获取 TIR，不覆盖模型入口。没有重新采集 CUPTI。

| 案例 | 源容量 → 采用 CTA/SM | 修改前预测 µs | 修改后预测 µs |
|---|---|---:|---:|
| GEMM，8192³，128×128×64，stages=3 | 3 → 1 | 1555.028838 | 2615.295347 |
| softcap Attention，B1/H16/S8192/D64 | 6 → 1 | 605.833437 | 1176.696156 |
| GQA Dense WS，B1/H16/Hkv4/S8192/D64 | 2 → 1 | 339.491146 | 502.698637 |
| GELU，67108864，128 threads × 16 | 16 → 16 | 71.231390 | 71.231390 |
| ReLU，67108864，128 threads × 8 | 16 → 16 | 71.096252 | 71.096252 |
| Sum，8192×8192 | 6 → 6 | 36.621410 | 36.621410 |
| Sum，16384×8192 | 6 → 6 | 72.098400 | 72.098400 |
| elementwise+reduction，128×128 | 16 → 16 | 2.941681 | 2.941681 |

上述八例 complete，TIR SHA 与修改前一致，全部 `phase_timings` 逐项相同，官方 provenance 中的 configured residency 与报告采用值一致。比较对象为 `artifacts/cta-residency-20260911/formal.json`。后处理比较未发现不符。

本地限定测试：50 passed、28 skipped（缺可选依赖）；183相同集合：77 passed、1 skipped。覆盖策略与源容量分离、操作改名不影响选择、非 WGMMA/非 Hopper/缺失/冲突选择保持原行为，以及既有 grid、pipeline、表达式复用与值解析合同。

## 精度边界

此前同配置 rotating-input CUPTI：GEMM 2063.3525 µs、softcap Attention 6365.723 µs。新预测分别偏高约26.75%、偏低约81.52%。这次修正不宣称精度通过：GEMM 的绝对相对误差略变大，Attention 的主要低估仍未解释。不能为了匹配时间再偷偷恢复多 CTA。

原测量及输入身份见 [配对 CUPTI 记录](gemm-attention-cupti-20260911-cn.md)。本轮原始模型结果与源码快照保存在 `artifacts/wgmma-residency-policy-20260911/`。

此前 GQA 同配置 CUPTI 为731.6105 µs，新预测仍低约31.3%；该测量来自上一轮，不是本轮重测。GQA 的剩余误差也不通过修改 Phase cost 或注入实测时间消除。

`source.tar.gz` 保留183运行的实现与测试；`final-source.tar.gz` 保存最终格式化版本及重放工具新增的官方提交值断言。格式化不改变生产行为，新增断言对应上述八例已完成的后处理检查，不额外重跑整个重放集。未 commit/push。

## 补充：此前准确的 TileOps GEMM 同例回归

上述八例中的 GEMM 是仓库 FP16、B转置示例，不是此前报告中准确的 TileOps BF16 无转置实现。用户指出后，补测原 case `89fb6fdbc806d77f`，不能混用二者的 CUPTI 或预测。

- TileOps `GemmKernel`，checkout `95ba6cae78856ec2f610535fde3d44df198d39e8`。
- M=N=K=8192，BF16输入/输出，FP32累加，trans_a=false、trans_b=false；tile128×128×64、stages=3、源码256 threads。
- 直接调用原 `_gemm_kernel(..., traced=False).get_tir(...)`，与原冻结 TIR 逐文本核对，然后走当前正式 `profile_source_primfunc`；禁止 JIT compile，未执行 GPU kernel。
- TIR SHA256：`865a50253fd15a4c9b5b5b50496e52ef7888781e8d42d5e05a15cf11fe673ac0`，与原测例相同。
- 源容量估计2 CTA/SM；WGMMA策略采用1，两个顺序候选的官方 configured residency 均为1。

| 项目 | 结果 |
|---|---:|
| 历史最佳预测 | 2417.244441 µs |
| 当前最佳预测 | 2417.244441 µs |
| 当前另一顺序预测 | 2617.042228 µs |
| 原 CUPTI（三进程中位数汇总） | 2414.782500 µs |
| 当前最佳预测误差 | +0.101953% |

当前 selected latency 和全部 Phase Timing 与原报告逐项相同，本例精度未退化。没有重新测 CUPTI。原数据来源见 [Runtime 对照表](gemm-runtime-model-reference-20260910-cn.md)。原模型来自 `/home/ang.gao/workload-values-0gk7nt/final-v2/89fb6fdbc806d77f`；本轮结果在远端验证目录 `tileops-gemm-recheck/`，本地 `artifacts/wgmma-residency-policy-20260911/tileops-gemm/`。

重放工具 `tools/recheck_tileops_gemm_source.py` 在成功保存 complete 的 `profile.json` 后，附加源码摘要步骤曾因 `inspect.getsourcefile` 不接受 lru_cache wrapper 而报错退出。原日志保留；已修正为先 `inspect.unwrap`，并单独验证该路径可以读取。模型结果不受此后处理异常影响，不重复运行模型来掩盖失败。结果、Phase Timing、官方提交值与误差由独立后处理核对。
