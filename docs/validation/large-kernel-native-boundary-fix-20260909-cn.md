# 完整 Kernel 区域组合修复与 CUPTI 对比

## 本轮完成什么

修复此前阻断完整预测的两处通用组合问题。9 个冻结测例现在均通过正式
`profile_source_primfunc` → `model_native` 返回完整 kernel-body latency。
其中 8 个具备三组稳定 CUPTI 数据；1 个在 10% 内，7 个超过 10%。
“恢复完整分析能力”和“预测精度达标”是两个不同结论。

生产文件仅有 3 个相对上一轮结构验证发生变化：

1. `source_semantics.py`：增加共用的 `SourceSemanticIndex.enabled_phase_ids`。
   只排除所有来源区域均已证明不执行的 phase；未知分支仍保留，原始语义树不删除。
2. `backends/tilesight_h200/periodic.py`：周期 DAG 使用上述共用活动 phase 选择方法。
3. `backends/tilesight_h200/native.py`：完整区域使用相同分支证明；跨线程分区的周期合并
   按每个分区内部的先后关系，放置循环前和循环后操作，不再要求两个分区的周期 phase
   在语法遍历列表中连续出现。

这里没有识别或注册 GEMM/Attention kernel 类别，没有改 TileSight、cache、workload cost、
定标、线程数或驻留数。原来的固定 1 CTA/SM 假设仍保留，统一驻留上界推断不在本轮实施。

## 两个修复的边界

### 跨线程分区的初始化

只有已经证明的 warp-specialized 分区可以使用此规则。每个交错的非周期 phase 必须能
关联到唯一线程分区、该分区内唯一的被合并循环，并由语义区域顺序证明在循环前或循环后。
不能证明的情况继续报告不支持，不猜测 kernel 类型或按 ID 放行。

本次 GEMM 的 consumer 控制节点及累加器清零进入 prologue，周期体保持原 18 个 phase，
输出保留在 epilogue。全部 28 个 phase 恰好出现一次。循环前后操作仍采用现有串行组合，
不声称已经精确建模各线程分区初始化之间的重叠。

### 完整循环与周期 DAG 的活动集合

本次 Attention/GQA 周期 DAG 的 20 个 phase 不变；完整循环不再包含已证明不执行的
6 个边界分支 phase。循环外同样使用相同规则。完整 kernel 共 30 个活动 phase。
官方 `PeriodicAxisIR` 的集合一致性检查没有取消，真正通过了官方完整模型执行。

## 验证

- 本地定向合同：62 passed，另有 2 个 subtest passed。
- 新增回归覆盖：线程分区初始化归位且操作不丢失/不重复；撤销共享交换证据后拒绝跨分区
  放置；活动分支选择保留未知条件和多来源 phase。
- 183 官方 native 模型测试：1 passed、5 subtests passed，覆盖已有大型 GEMM、Attention、
  GQA/softcap 示例；没有修改既有期望。
- 183 正式 Python 入口“不调用编译器、device query 或自建 cost”测试：1 passed。
- 9 个真实 TileOps 输入：全部返回完整且正的有限 kernel latency。
- 与上一轮结构报告逐项比较：全部周期图的 phase 集合、依赖、token、迭代次数、best/worst II
  和搜索完整性均保持不变。修复没有调整周期 DAG 的数值。
- 两个 Add 的完整预测逐值不变。
- 修改文件 Ruff 检查通过。

没有重复执行全仓扫描。新模型输出放在新的实验目录，未覆盖原始失败报告或 CUPTI 数据。

## CUPTI 比较

复用已核实身份的 183 H200 CUPTI Activity：GPU1，SM 1500 MHz、显存 3201 MHz，
每项 3 个独立 session，每组 20 次 launch，取三个中位数的中位数。
8 个稳定测例的每组 PrimFunc SHA256 均与本次模型输入相同；从原始 duration 重算核对中位数。
没有本轮新增 GPU 计时，也没有将实测值回填成本。

表中单位 ms；误差使用已搜索 best-order 的完整预测。搜索未穷举，区间不是全局极值或置信区间。

| 测例 | 模型 best–worst | CUPTI | best 误差 |
| --- | ---: | ---: | ---: |
| GEMM 8192³ | 2.582128–2.582128 | 2.418751 | +6.75% |
| GEMM 16384³ | 30.142951–30.142951 | 计时不稳定 | 不计 |
| GEMM 16384×4096×8192 | 3.837733–3.837733 | 2.414159 | +58.97% |
| MHA，S=8192 | 1.157993–1.338180 | 0.868106 | +33.39% |
| MHA，S=16384 | 4.609253–5.330895 | 3.355848 | +37.35% |
| GQA，S=8192 | 1.157993–1.338180 | 0.874394 | +32.43% |
| GQA，S=16384 | 4.609253–5.330895 | 3.379096 | +36.40% |
| Add，2²⁶ | 0.112971–0.112971 | 0.097855 | +15.45% |
| Add，2²⁷ | 0.225715–0.225715 | 0.193199 | +16.83% |

全部为 FP16。GEMM tile=128×128×64、stages=3；Attention/GQA B=1、Hq=16、D=64、
非 causal，MHA Hkv=16、GQA Hkv=4，tile=64×64、stages=2、threads=128；
Add 使用 register_copy、threads=256、每线程 4 元素。其余参数与原冻结清单一致。

完整参数、模型实际 Phase Timing、首尾波数据、逐组统计和源码摘要见
[结果 JSON](../manifests/large-kernel-native-boundary-fixed-cupti-20260909.json)。

## 后续问题，不在本轮修改

1. 等 FLOP、相同 CTA 数和循环次数的方形/非方形 GEMM，当前 II 分别为 0.620251/0.926795 µs。
   这个差异在本轮修复之前已存在，须继续追溯官方 cost/访存上下文，而不是再从工作量倍数猜原因。
2. Attention/GQA 全部高估 32%–37%；目前既有的 1 CTA/SM 和官方资源服务/组合假设还需要核对。
   单凭总时间不能把误差全部归因于其中一项。
3. Add 高估 15%–17% 不变，沿用上一份报告的访存与并发候选原因。
4. 16384³ GEMM 需要在设备稳定后重新取得三组 CUPTI，不能将原两组探索结果计入精度统计。
5. 更复杂的跨分区初始化依赖、多重嵌套循环和边界重叠作为后续覆盖项，不宣称全仓通用性已验收。

实验目录：183 `/home/ang.gao/tilesight-native-boundary-fix-6swCVp/comparison-fixed/`。
复现使用 `tools/compare_corrected_large_kernel_model.py`；汇总使用
`tools/summarize_corrected_large_kernel_comparison.py --source-reference current`，
校验所选源码状态与各份原始模型报告一致。旧 CUPTI 归档 SHA256 保持
`0f40c699208771f754357018dd86bae570209741ade3ed2bcaf22b574d12c667`。
