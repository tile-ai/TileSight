# 大误差案例重算与问题分析

日期：2026-09-10。状态：重算与第一轮归因完成；**未修改解析、模型、成本参数或 kernel 实现**。

## 1. 范围和结论

这轮重新捕获并计算上一轮没有用新值解析验证的 7 个案例：GroupConv1d、DeltaNet FP16/FP32、Engram、
GEMV、AdaptiveMaxPool2d、MaxPool2d。全部从现有 TileOps 测试桥接进入正式 `profile_source_primfunc()`，
得到 complete，均不需要补充 tensor 内容，预测值与上一轮相同（浮点末位差异除外）。

另复用刚完成值解析验收的同版 TopK、GQA、ReLU、GEMM、Reduce 捕获，不重复跑这些控制。
共 12 例；11 例有冻结 CUPTI，**10 例绝对误差超过 10%**。这是刻意选择的大误差集合，不能据此计算全仓准确率。
Reduce 没有有效冻结 CUPTI，不算通过或失败。全部 12 例 PrimFunc script SHA256 与冻结比较表一致。

关键发现：

1. **确定的数量漏计**：TopK 第一段 histogram atomic 应有 1024 次，实际提交 count=1。
2. **确定的近似边界**：Engram 有 512 轮地址推进，但缓存投影明确没有模拟有限循环的地址变化。
3. **确定的组合边界**：GQA 的完整时间是有限区域逐阶段串行组合，没有周期 II；DeltaNet FP16 虽有两段周期结果，完整时间却因嵌套有限循环改用串行组合。
4. 其余差额尚未证明来自单一因素；不能把小 kernel 的差额全部叫作 launch overhead，也不能直接调整带宽利用率使结果对齐。

## 2. 数值

单位 µs，误差=`(模型/CUPTI−1)×100%`。所有 CUPTI 均沿用冻结测量，**本轮没有重新计时**。
完整参数、配置、输入 recipe、源码身份见 [JSON](../manifests/source-error-followup-20260910.json)
与 [CSV](../manifests/source-error-followup-20260910.csv)。

| 测例 | 主要参数 | 当前模型 | 冻结 CUPTI | 误差 | 本次来源 |
| --- | --- | ---: | ---: | ---: | --- |
| GroupConv1d | 输入 1×64×128，64 组，窗口 31 | 0.572 | 2.720 | −78.97% | 新捕获 |
| DeltaNet FP16 | B8192/H4/D64 | 597.396 | 1297.991 | −53.98% | 新捕获 |
| Engram | B8192，d_mem512/d256，状态长度12 | 416.010 | 1298.791 | −67.97% | 新捕获 |
| MaxPool2d | 输入元素 8,388,608，窗口3×3 | 13.119 | 17.392 | −24.57% | 新捕获 |
| AdaptiveMaxPool2d | C128，55×57→7×7 | 1.725 | 4.896 | −64.77% | 新捕获 |
| GEMV | 8192×8192 | 42.805 | 55.536 | −22.92% | 新捕获 |
| DeltaNet FP32 | B8192/H4/D64 | 1160.736 | 1400.407 | −17.11% | 新捕获 |
| TopK | B4/S8192/KV1024/topk32 | 3246.728 | 4878.124 | −33.44% | 同版验收捕获 |
| GQA prefill | B1/Hq8/Hkv4/S8192/D64，非causal | 563.405 | 407.405 | +38.29% | 同版验收捕获 |
| ReLU | 67,108,864 元素 | 75.164 | 65.440 | +14.86% | 同版验收捕获 |
| GEMM BF16 | 8192³ | 2417.244 | 2414.783 | +0.10% | 同版控制 |
| Reduce amax | 128×8192 | 1.369 | 无有效值 | 不比较 | 同版控制 |

TopK 相对更早的 541.911 µs / −88.89% 已在上一轮改善，本次没有再改它的模型数字。
“8K 以上”沿用已有冻结案例的规模字段，而非要求每一维都≥8192；输入元素多也不保证 kernel 时间长。
GroupConv/AdaptivePool 实测只有数 µs，必须单列，不能用它们代表大型长时 kernel 的准确度。

## 3. 逐项分析

### F01：TopK，线程参与数量没有进入 atomic 工作量【确定的适配缺陷】

捕获 TIR：threadIdx.x 范围 1024；第一轮 `input_idx=s*1024+tx`，s 范围为 1。
固定输入 starts=0、ends=1024、seq_len_kv=1024，因此 tx=0…1023 全部满足该段条件。
每个参与线程执行一次 `atomic_add(s_histogram[bin],1)`；bin 的具体地址不影响这段调用次数。

但 `operation:0007` → `phase:04ae7b5a776a9b671b72` 的实际官方成本输入是：

```text
tl.work.logical_elements = 1
op_class = atomic_add_ideal
count = 1
capacity_source = arch.int32_cuda_core_flops
```

这是 **1024 次调用被记为 1 次**，不是需要知道 histogram 内容才能判断，也不是原子冲突假设的问题。
对应 `_with_execution_count()` 只在表达式引用线程轴或访问 local 存储时补线程次数；
该 atomic 没有普通 value_root，参数和控制链没有形成这里需要的参与证明，最终漏掉线程域。
后续六个 atomic 源操作也显示单次 count=1，但它们还含数据条件，不能断言实际次数都恰为1024。

系统处理方向：统一定义每线程副作用调用的执行域，区分“调用次数”和“唯一访问地址数”；
把 primitive 参数、访问、控制参与关系接入同一查询。不能简单看到 atomic 就固定乘1024，
也不能把地址与线程无关解释成“只执行一次”。

此外，现有成本是普通 int32 吞吐下的 ideal atomic，barrier phase 只有顺序约束、没有非零服务时间。
这是另一个成本表达边界。补齐次数也不能预先承诺消除剩余 1631.396 µs；本轮未更改计数或成本。

### F02：Engram，有限循环的地址推进未进入缓存复用预测【确定边界，差额归因待证】

TIR 中 `i in range(512)` 每轮读 `W_K[i,j]`、`W_V[i,j]` 并更新局部累加器。
这 512 轮已正确进入有限执行区域，不是少乘循环次数。
但两段主要 phase 的缓存结果为 L1.5 hit≈97.297%、DDR miss=0，且模型假设明确写着：
`finite-loop address evolution is not simulated by the block-coordinate cache approximation`。

两个 phase 各为 5.886 ns/轮，乘512后各3.014 µs，占每 work unit 的6.603 µs中的约91.3%。
该 work unit 以63波组合成416.010 µs。
逐阶段 service 是吞吐/带宽需求，不是实际 dependent-load latency；这里既有变化地址的缓存近似，
也有连续累加的依赖延迟表达限制。

优先检查缓存请求是否保留 `(block coordinates, finite iteration, access view)` 的变化关系。
不能直接认定权重“完全不命中”：它们确实存在跨 CTA 复用；也不能把97.297%当实测命中率。
本轮未算出“改完缓存后应为多少”，没有用全 miss 替换正式结果。

### F03：GQA，完整时间没有使用周期重叠【确定边界，高估原因待量化】

本例 TIR 的 k_idx 循环128轮，num_stages=1。公开 periodic 为 not_applicable，loops为空；
native 的 `boundary_policy=source_program_order_serial`，不是自动搜索出的 Attention 最短 II。

模型每 work unit 为70.426 µs，8波组成563.405 µs。其中：

- K、V 两段加载，分别12.054 µs（各128次）。
- 主要 exp2 phase 为18.786 µs（128次）。
- tensor resource service 总需求21.218 µs；它不是可直接与其他资源相加的实测分项。

对完整时间可复核：原生树中各阶段时间×有限次数之和等于70.426 µs。
这证明当前组合在串行收费，但**不证明**所有加载和softmax在真实 kernel中都能被乘法隐藏。
下一步应沿依赖关系检查哪些独立工作允许重叠，是否需要为有限循环提供 DAG，而不是按“Attention类”增加特判。
GQA 的 +38.29% 不能因普通16K MHA对照较准而忽略：两例阶段/流水配置不同。

### F04：DeltaNet FP16，周期结果未被完整时间消费【确定边界，不足以解释低估】

两段周期分析均返回结果，II 分别约82.542–96.921 ns、214.552 ns；第一段 search_complete=false。
但第一段内含16轮有限循环，native明确选择：`official PeriodicAxisIR cannot contain nested finite loops`，
保留完整树并改为串行组合，不消费上述周期优化。

最终每 work unit 2.399 µs、249波，597.396 µs。模型 DDR service 总需求2.307 µs/work unit，接近全部时间。
缓存请求走 fallback_streaming，已经按无复用处理，不应再把低估解释为“L2命中估得太高”。

另一个需核对的边界：qk_dot 标量循环被按128个线程计算，global逻辑读量合计32768B；
这些线程读同一组q/k地址，逻辑读数不能不经事务合并就等同实际DDR字节。
这项可能是高估方向，与总体低估相反，提示可能存在误差抵消，不能仅靠一个吞吐系数修正。

候选原因仍包括串行状态链的完成延迟、普通加载/转换/同步等不能用峰值吞吐完全表达的成本。
“没有使用周期重叠”本身通常增加模型时间，不能拿它单独解释当前低估。

### F05：DeltaNet FP32【工作量已重算，剩余原因未证实】

1160.736 µs 对1400.407 µs，低估17.11%。每 work unit4.662 µs、249波，包含4轮周期区域。
主要 phase之一是2.289 µs的global访问阶段；缓存结果已为全DDR miss。
源码具有64步累加和后续状态写回，普通吞吐服务与依赖链完成时间的差异值得检查。

FP16与FP32并非只换dtype：前者使用shared分块读取，后者先直接读取state；不得按理论字节比直接推导两者耗时比。
当前没有证据支持调整FP32官方吞吐或统一增加239.670 µs。

### F06：GEMV【已走周期分析，剩余带宽/依赖与边界问题待证】

32轮周期，II≈165.085 ns；每work unit5.351 µs、8波，42.805 µs，对55.536 µs低估22.92%。
TIR中B copy显式disable_tma=True；实际成本transport为coalesced_ldst，**不是误当TMA**。
B加载phase为143.035 ns，已按DDR miss=1；A加载为47.088 ns，DDR miss=0。

尾部allreduce phase只有0.735 ns，来自吞吐估算而非一次归约的实测完成延迟。
但仅凭这个数字不能断言它解释整个12.730 µs差额；周期体还有累加依赖和非TMA传输完成假设。
实际native排序范围42.429–42.805 µs，全部低于实测；选择另一个已搜索顺序不能解决误差。

### F07：MaxPool2d【非理想访存/串行完成待核对】

窗口9次已保留，每work unit0.208 µs、63波，13.119 µs对17.392 µs。
主要global load共0.161 µs/work unit，另有9次max更新；没有再次漏掉窗口次数。
缓存已按全DDR miss，普通访存按理想合并、带宽服务处理。
下一步核对窗口访问到事务量的映射，以及每线程max链的完成约束；不能把“逻辑字节正确”等同“服务时间准确”。

### F08：GroupConv1d与AdaptiveMaxPool2d【绝对差额小，完成时间边界待证】

GroupConv保留31轮，每work unit0.572 µs、1波，绝对差额2.148 µs；AdaptivePool保留当前最大81次窗口访问，
每work unit1.725 µs、1波，绝对差额3.171 µs。两者缓存均为全DDR miss。

这些结果主要由字节/带宽决定，设备内首次请求、依赖链和未达稳态吞吐的成本没有被逐项建模。
这是一组值得单列的固定边界问题，但尚未证明缺口恰好是某个统一常数。
**CUPTI是kernel device activity，不能用CPU launch/host dispatch耗时去填差额。**
本轮既不拟合“+几微秒”，也不因为输入元素≥8K就把它们当长时测试。

### F09：ReLU【串行算术收费可解释部分高估，剩余不强求拟合】

每work unit的load、compute、store分别为143.035、15.793、143.035 ns，模型直接相加；249波为75.164 µs。
算术单独收费共3.932 µs。只作为算术敏感性检查，若该部分能全部与访存重叠，总数会是71.231 µs，
相对CUPTI仍高8.85%；这不是重新调用模型后的正式预测，也不证明该重叠实际可达。

下一步与GQA一起审查独立工作/跨CTA资源共享的表达；保留0.9利用率，不用改成1.0来对齐。
按既定要求，不为这一级剩余差异强行拟合参数。

## 4. 后续处理优先级（建议，尚未实施）

| 优先级 | 问题 | 要验证什么，不先做什么 |
| --- | --- | --- |
| 1 | F01 副作用调用的线程参与域 | 调用参数/访问/控制共享事实；已知输入下atomic次数正确；不按kernel或1024特判 |
| 2 | F02 有限循环缓存请求 | 区分不变地址、推进地址、跨CTA复用；不直接改命中率或强制全miss |
| 3 | F03/F04/F09 有限与嵌套区域到DAG | 明确哪些periodic结果真正进入native，哪些顺序来自依赖、哪些仅来自源码顺序；保留现有控制结果 |
| 4 | F05/F06/F07 服务与完成时间 | 先核对官方接口能表达的延迟、事务/广播、reduction/状态链约束；不新造按case拟合的成本 |
| 单列 | F08 数微秒边界 | 保持披露，不把CPU launch或任意常数加到CUPTI比较中 |

这些不是已获审阅的实施方案。本轮只输出证据与候选处理方向；需要修改时再形成统一方案。
整体原生路径目前还普遍固定 `resident_ctas_per_sm=1`，不能把报告里的1误读成对寄存器或物理occupancy的测量。
本轮没有更改这个既有假设，也未把它当作所有误差的共同根因。

## 5. 证据和复现

- [原始证据与阶段明细归档](../manifests/source-error-followup-20260910.tar.gz)：新捕获7例、同版复用5例、每例TIR、
  profile、实际成本调用、原始/派生bundle、输入recipe、日志、离线分析、环境和源码哈希。
- [上一轮值解析验收](workload-value-analysis-20260910-cn.md)：同版5例来源。
- [更早工作量修正表](../manifests/source-work-count-comparison-20260910.json)：上一版预测与冻结CUPTI来源。
- 新增 `tools/summarize_source_error_followup.py` 只读取上述记录，生成误差表和逐阶段说明，不修改profile输入或计算成本。

对于9个纯串行有限区域，离线累加“实际Timing×RegionIR次数”均与native的per_work_unit_s一致；
对GEMM、GEMV、DeltaFP32周期路径不作这种串行相加，不将service总和当关键路径或实测phase时间。
正式原始记录与分析表同时保留。

环境仍为183的H200 GPU1，UUID `GPU-3a3112ff-837c-3b87-38d1-cb203d656589`，观测频率1500/3201MHz。
TileLang v0.1.12，TileOps `95ba6cae78856ec2f610535fde3d44df198d39e8`，
官方TileSight `48e4158459bee5df830ae4ab7dda541edaa3dc4d`；TILELANG_DISABLE_CACHE=1。
全部adapter源码哈希与本轮前已审阅版本一致，没有产品实现变化。
首轮因cwd在adapter目录导致找不到tests/ops，保留error-followup-r1日志；
第二轮在固定TileOps根目录运行成功，不将首轮环境错误算作模型失败。

实际单例重算命令模式（在TileOps根目录运行，PYTHONPATH包含adapter/src和TileOps/src）：

```sh
python /path/to/adapter/tools/export_source_runtime_reference.py \
  --baseline /path/to/previous/case/observation.json \
  --output /path/to/new/case
```

分析表可在归档展开后用 `tools/summarize_source_error_followup.py` 重建，参数和源码哈希保存于 `error-analysis-final/manifest.json`。
没有新CUPTI、没有新microbenchmark，没有commit/push，也没有在本轮重新审阅或修改模型实现。
