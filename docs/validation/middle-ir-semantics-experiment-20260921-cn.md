# 中间层 IR：同线程组分支片段与 TMA 到达语义补充实验

> 历史实验记录。后续独立审阅发现请求属性不能证明实际 arrival/async；已由 [R2a 修正](middle-ir-transport-remediation-20260921-cn.md) 收窄接受范围。下文自动 WS GEMM complete 是修正前结果，不代表当前支持状态。当前四代表模型回归通过，但正式 profile、runtime/联合分析的中间 IR 接线尚未完成。

日期：2026-09-21。状态：两个解析补充及周期槽/等待者对齐已实现；五个代表中间层实例可返回 latency。全仓扫描完成：272 项中 191 项输出 latency，81 项待处理；尚未完成中间层正式迁移。

## 全仓扫描结果

最新异步提交组进展见[提交组解析与验证](middle-ir-copy-groups-20260921-cn.md)。

扫描后的第一轮修改见[工作量阶段问题及修改记录](middle-ir-work-gaps-20260921-cn.md)：
补充中间层 shuffle 签名与同条件分支的值传递，新增 1 个端到端成功测例。
下文 191/272 保留为修改前全仓基线；未用局部重跑冒充新全仓结果。

272/272 均已记录终态：191 complete（70.2%）、58 failed、20 unsupported、3 timeout。
这里统计的是固定测例数，不是不同 kernel 或 Op 的数量，也不是精度达标率。

未完成的 81 项按最终停留阶段：语义建图 15，值与工作量 38，TileSight native 21，
构建入口 6，中间层 lowering 1。三个 360 秒超时分别为 Argmax、Argmin 的工作量阶段和
persistent noncausal GQA 的 native 阶段。阶段分类不是最终根因分类，尚待逐项归因。

**对执行边界的更正：**扫描器自身在 LowerTileOp 前停止，但六个 GatedDeltaNet 相关
入口在到达捕获点之前存在构建/导入问题，其中两例实际调用了 NVCC 并因 sm_50 不支持失败，
另两例因目标 sm_50 不支持 async_copy 失败，两例要求可见 CUDA 设备。
因此不能宣称整个批次从未触发 CUDA 编译。这是测例入口隔离缺口，原始错误保留；没有借此
放开设备执行、修改目标或重跑。本轮未采集 NCU/CUPTI。

扫描期间未改解析器、模型或 kernel。原始完整数据见远端 `full-middle-scan/results.json`、
`results.csv`、`summary.json`；本机 `../gemm-lowering-inspection-20260921/` 下对应
`middle-scan-results-progress.json`（现为完整 272 项）、`middle-scan-results.csv`、`middle-scan-summary.json`。

## 最新进展：周期槽补充与全仓扫描

前文实验之后，用户要求完成补充再扫描全仓。已进一步修改周期对齐：

1. 使用实际连接异步完成与等待事件的槽集合形成候选周期坐标，不用 barrier 数组分配长度冒充槽组长度。仍逐轮核验所有 actor 的覆盖与固定偏移。
2. 对齐参与者包含 `mbarrier_wait`：consumer 后面即使是同步 `T.gemm` 而非显式 WGMMA，也属于同一条数据流水。
3. 没有改变有限事件图或删边。周期模板长度仍沿用既有算法，未声称得到最小周期。

新增 `tests/test_periodic_slot_streams.py` 覆盖分离/偏移/非连续槽、同步 consumer、跨轮偏移及缺失/不一致的等待关系。最终本次所选 97 项测试通过（7.31 秒）。

重新运行四例高层和中间层、另加自动 WS GEMM，共九次 native 分析，全部 complete；四例原有数值不变。
自动 WS GEMM 中间层新增 kernel-body 预测 **2610.305638 μs**，单逻辑轮 best II **625.491045 ns**，分析内部耗时约 8 秒。
下文第 4、5 节保留的是本次周期修复之前的历史记录，不再代表自动 WS GEMM 当前状态。
GEMM 与 GQA 的层间数值差异仍未归因，未据此宣称精度验收。

扫描入口为 `tools/scan_middle_ir.py`。固定套件共 272 个测例，覆盖 221 个 kernel 声明、228 条 Op–kernel 关联；另有 23 个非独立 kernel 声明单独保留。
上游版本仍为套件 snapshot 中的 `ec7637d9bc886aceb861a4c99782ac9b42c614cf`。
这不是穷举所有合法参数，测例范围不扩展、不修改 kernel。

扫描在 183 的 tmux `middle-ir-20260921` 中运行，4 个隔离 worker，每例 360 秒上限。
输出：`/home/ang.gao/gemm-lowering-inspect-20260921-JCqml0/full-middle-scan/`，日志为同级 `full-middle-scan.log`。
输入固定为每例 JIT 配置下的 `LowerTileOp` 前 IR，扫描器在捕获后主动停止 lowering；不生成 CUDA、不执行 GPU、不采 NCU/CUPTI。
套件各例的 target 原样保留（例如 `sm_90a`），不同于前面固定 `sm_90` 的代表实验，不能把两套测例数值直接当成同条件比较。
扫描开始后冻结实现，只记录问题。最终结果以批次完成后生成的 `summary.json` 和完整 `results.csv` 为准。

## 1. 范围与基线

从 `7cfa9f45d634f98d724848d5fe62c2e66c954077` 独立克隆，实验分支为
`experiment/middle-ir-semantics`。正式仓库和正式入口未改动，未提交或推送。

本轮只补两项：相同线程参与域的分散分支组成同一个 actor；读取 TMA 的
`emit_arrive` 属性，建立正确的同步约束。不按 GEMM、Attention 等名字识别结构，
不修改官方成本、依赖合法性检查或测试预期。

分析输入沿用上一轮实际导出的、经过调度和布局推导但尚未执行 `LowerTileOp`
的 IR 对象序列化文件。回放并非解析打印文本。本轮未重新编译、未执行 GPU kernel，
也未调用 NVCC、PTXAS、NCU 或 CUPTI。

实验脚本仍将 `thread_extent` 转换成等价的 thread-binding For，供现有提取器读取
grid 和线程轴。该归一化尚未迁入产品入口；不能把本实验称为开箱即用的中间层支持。
实验产物中的既有 `semantic_tir` 来源标签也不能作为正式中间层来源标识。

远端使用 183 的 TileLang 开发环境（自报版本 0.1.12），CUDA 设备不可见，
`V2P_NUM_SMS=132`，目标为 `sm_90`。TileSight 使用预览版
`7dd2179f0e8f89039cd1296b184750cde759fa5d`。远端实验副本继承先前预览验证环境的
兼容修改；本地实验分支没有顺带合并那些修改。这是该环境下的实验验证，不是 wheel 发布验收。

## 2. 同一个 actor 可以拥有多个有序语句片段

例如编译器将一个 producer 分支拆成四段：

```python
if 256 <= tx < 288: load_q0()
if 256 <= tx < 288: load_q1()
if 256 <= tx < 288: arrive_q()
if 256 <= tx < 288:
    for k in ...:
        load_k_v_and_synchronize()
```

按共同父作用域、线程轴和求得的参与坐标集合组织分支。参与域完全相同的片段共用
actor 身份，保留各自原始 region，按原树顺序解释；不同域仍须满足原有互斥与数据交换规则。
部分重叠的线程域不因此被当作独立并行 actor。

仅有寄存器策略、没有共享数据交换的宽线程域，不作为一个额外 actor。
相同域中的无访存 arrival 片段随组保留。此规则不扩大到任意不同作用域的分支合并。

同步解释器和 CTA 工作量遍历共同消费这个分组：跨片段保留标量状态、提交顺序、
待完成搬运和待等待的异步组，不在每段重新初始化。树本身不被展平或改写。

涉及：`model/graph/partition.py`、`model/graph/synchronization.py`、
`model/work/cta_census.py`，以及 `contracts/source/partition.py` 的语义说明。

## 3. TMA emit_arrive 不等于搬运完成

`model/semantics/catalog/tma.py` 集中解释该属性；提取器把它保存为 typed primitive
argument，而不是下游再次读文本或猜函数名称。缺省和 0 不产生隐式到达；1 产生一次
选举线程到达。其他值明确拒绝。

当前支持明确可证明的单次到达合同：目标槽对参与线程一致，expected arrivals 为 1。
不把 128 个 producer 线程误计为 128 次到达。记录中用一个参与坐标代表 elected lane，
并在 assumptions 中明确它不是实测或物理线程分配结论。

依赖关系仍然是：

```text
TMA A 完成 ─┐
TMA B 完成 ─┼─→ barrier release → consumer wait 通过
一次 arrival ┘
```

TMA B 的隐式 arrival 使用该提交事件，不另造第二条搬运操作；工作量不重复。
arrival 与异步搬运完成是独立的必要条件，不因有 arrival 就允许 consumer 提前使用数据。

`contracts/source/synchronization.py` 为 SyncAction 增加可选的
`arrival_participating_coordinates`，保留完整操作参与域。旧 payload 缺该字段按空值解码，
新记录验证其为原参与域的子集且满足单次到达合同。此处尚属实验合同，正式发布前仍需
决定版本及迁移方式。

## 4. 验证结果

最终同一命令运行 12 个相关测试文件，**151 passed，18.61 秒，无跳过**。
新增测试覆盖分散片段的同一 actor、跨片段待完成事务与提交顺序、两次搬运加一次到达、
不重复工作量、序列化往返、缺失完成边拒绝、无属性不猜到达、非法属性及不支持的到达范围。
同时覆盖原有嵌套线程域、CTA 工作量、同步、异步 copy、依赖和流水合同。
这不是全仓测试或独立 session 审阅。

测试文件：`tests/test_middle_ir_semantics.py`；新增文件 Ruff 检查通过，`git diff --check` 通过。

以下为同一 native 分析入口的 kernel-body 预测时间，单位 μs；不是实际 kernel 计时。

| 测例 | 原始高层 IR（本轮修改后） | 中间层 IR（本轮修改后） | 结论 |
|---|---:|---:|---|
| 公开 GEMM | 2671.962441 | 3302.427094 | 两条路径均返回；中间层比原始层高约 23.60%，与本轮前相同，尚待对账 |
| GQA | 502.698637 | 516.897366 | 中间层由 actor 识别失败转为 complete；约 2.82% 层间差异尚未归因 |
| GELU | 71.231390 | 71.231390 | 相同 |
| Sum | 36.621410 | 36.621410 | 相同 |
| 自动 WS GEMM | 本轮未重跑原始层 | 未得到 latency | 同步已完整，周期折叠仍不支持 |

四例原始高层 IR 的预测值均保持既有基线不变。GQA 中间层的 best II 为 993.536 ns，
原始层为 964.876 ns。得到有限结果不意味着新中间层图、数值或搜索最优性已完成验收。

中间层分析内部耗时（不含进程导入等）：GEMM 4.719 秒、GQA 158.834 秒、
GELU 3.309 秒、Sum 1.736 秒、自动 GEMM 6.621 秒。自动 GEMM 的时间包含失败返回。
GQA 对应进程总耗时 161.537 秒。这些是实验耗时，不是性能基准。

## 5. 新暴露的问题：一个 barrier 数组不是一组周期槽

自动 WS GEMM 同步结果为 complete：两个 actor 分别有 128 和 256 个参与线程，
1801 个事件、2308 条约束，无 unresolved。128 轮的隐式 arrival 均已计入。

随后在 `model/graph/periodic_pipeline.py::_align_coordinates` 返回：
`no_barrier_links_all_repeated_actor_axes`。

原因已可观察：一个六元素 barrier 数组包含 full 三槽和 empty 三槽，当前投影把整个
数组长度 6 当作周期槽数量。对 full 组，实际轮次是 0、1、2、3、4、5；现有公式
`slot + 6 * generation` 给出 0、1、2、6、7、8，因此无法得到一致轮次映射。

后续应按实际参与同一同步协议的槽组建立周期坐标，区分数组分配范围和逻辑环形槽范围。
不能删除跨 actor 对齐检查，也不能写成“数组长度除二”或自动 GEMM 特例。
本轮只记录，没有修改周期投影。

另外需要后续逐步处理：GEMM 层间结果差异、GQA 层间差异、thread_extent 正式接入、
中间层来源标识，以及将“actor 多片段”规则继续核对到其他 region/周期边界消费者。
本轮没有宣称所有多片段嵌套结构都已获得支持。

## 6. 证据位置

本机实验目录：`../gemm-lowering-inspection-20260921/`（相对仓库根目录）。

- `middle-fix-summary.json`：原始层、中间层、修补前后的预测值与状态。
- `middle-fix-progress.json`：逐进程状态和耗时。
- `middle-fix-tests.log`：151 项测试记录。
- `gqa-middle-patched-native.json`：GQA 原生 TileSight 结果及全部 Timing。
- `automatic-middle-patched-sync.json`：自动 GEMM 同步事件和到达记录。
- `adapter-middle-01/`、`adapter-middle-02/`、`adapter-middle-03/`：固定的输入、参数和分测例结果。

183 原始证据：`/home/ang.gao/gemm-lowering-inspect-20260921-JCqml0/`。
本轮结果目录为各测例下的 `normalized-middle-patched/` 和 `formal-source-patched/`。
完整 bundle/work/native、IR 输入和日志保留在这些目录，未覆盖上一轮结果。
