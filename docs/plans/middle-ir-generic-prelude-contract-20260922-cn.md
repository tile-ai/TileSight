# 首批实现：统一解释线程角色分区之前的操作

状态：限定设计审阅通过，实施及集成验证中；不是54项已通过声明。

## 1. 已取得的证据

基线 e4f60976be09d8d7bc50c31002b8f8c889af6fa8。新增范围31项重放结束：
complete 1、unsupported 25、failed 4、timeout 1。结果保存在183的
`/home/ang.gao/middle-main-20260922-RX6Blh/s0-expanded-31`，每例360秒上限，
2个工作进程，CUDA_VISIBLE_DEVICES为空；不是GPU性能测量。
这31项与原23项合计54项，超时项仍保留在范围内。

检查真实 middle.json 的结构发现两种同源缺口：

- attention-decode-nosplit-f16-k8192：Q的TMA在角色分区之前，带emit_arrive，
  consumer在分区中等slot 8；当前仅遍历角色片段，因此漏掉该真实TMA及到达事件。
- deltanet-decode-fp32-b64-h16-d128：分区前有128轮计算、初始化及累加；
  现有generic补齐只接受单次操作，拒绝已知次数的前置循环。

不是在wait处凭空补arrival，也不是把循环工作乘128后搬到任意入口。

## 2. 实现边界

在现有actor_execution模块增加只读的generic前置区域选择函数：
输入semantic、resolved graph、所有actor片段根；输出源顺序排列的最大区域根。
一个候选子树必须：

1. 经现有semantic_region_precedes证明先于所有角色片段；
2. 包含generic可执行phase（操作或独立同步control），不包含其他actor拥有的phase；
3. 没有被跳过的外层时间循环或数据分支。候选内部的有限循环/条件仍由walk解释，
   不扁平化；外层线程绑定可保留，省略不改变执行的sequence包装。

所选最大根互不包含，并覆盖同一合法前缀内的独立arrival/wait/storage_sync，
不能仅因它们不是operation而漏掉。跳过无法完整保留的祖先上下文时，
不在其子叶补一个无条件事件。
不按函数名、buffer名或slot号挑选。对不符合本前置形式的generic操作，
保留现有覆盖检查，绝不标为已执行；交错/后置循环属于后续扩展。

## 3. 唯一执行和数量来源

复用synchronization._Builder.walk、ContextualLoopBounds、FiniteScalarState，
在完整CTA线程域下按上述根顺序执行前置区域一次，再执行原角色片段。
多个前置根共用一次execute_actor和同一个state/protocol生命周期；不能每根重建。
不复制解释器，不新增每kernel处理，不引入第二份Work次数账本。

前置操作通过既有SyncAction、CompletionEvent及phase projection落入图中，
普通时间循环逐轮创建实例，空间循环仍是Work multiplicity，不能再乘线程数。
complete_source_phase_instances对已有实例不再补入口实例。
actor_execution_steps原有state_operation仍只用于角色私有状态求值，不产生Work。
不在本批次新增跨角色状态快照导入，不能解释的相关状态依赖继续报错。

真实TIR测试补充发现CTA Work census也仅计单次generic入口。经独立复核允许：
同一个generic_prelude_regions选择器交给现有Census.walk，一次完整线程域/
state生命周期解释所有前置根；仅从旧entries排除这些根实际覆盖的operation。
未覆盖的交错单次入口沿用原规则，交错时间循环仍拒绝。不新增计数器接口，
同时检查事件次数、census phase_counts与Work总量。

## 4. 分区入口的依赖传递

execute_actor返回其现有逐参与线程的advance frontier；前置区域执行后，
将同一线程坐标的frontier作为各角色的初始frontier。线程轴ID和域必须对应。
每个角色独立继承同一前置frontier，不把前一个角色的结束接到下一个角色。

- 同步操作：继承completion端点。
- TMA等异步提交：继承issue端点，不能强迫所有角色等待搬运完成。
- TMA完成依然经已有barrier group与显式wait连接。

只传递已存在的执行顺序，不增设隐式全CTA barrier。未完成cp.async/WGMMA
组不得因进入角色分区而清空或当作完成；现有未完成组检查继续拒绝。
前置TMA本批只接受现有合同能证明的到达/等待，不能绕过transfer selection。
屏障代际与elected-domain仍用既有检查，另加cut检查防止actor私有代际计数清零：
同一barrier/slot跨前置和角色区域时，本批只接受前置单代TMA/arrival →
每个角色一次parity=0的wait。前置已经wait、角色继续arrival/提交，或后续代际
复用都明确拒绝；不能将角色首个parity=1误认成bootstrap。不同slot不互相影响。

## 5. 验证

- 静态视图：普通前置、有限/嵌套/零次循环、两个分区片段、重命名；
  非前置、分支祖先、外层时间循环不被误收。
- 真实TIR小例：前置同步计算只记一次；两个时间循环次数准确；
  前置TMA到达+consumer wait闭合，actor开始不被错误绑定到TMA完成；
  缺arrival、错误参与线程、错误代际仍失败。
- 事件→phase→Work次数账本对账，不仅检查sync complete；检查初始化一次、
  0轮不计、空间计量不重复。回归原actor私有状态测试。
- 重放A1七项和C四项；本批不承诺一口气解决其后暴露的访问/折叠缺口，
  但逐项保存新结果并继续本54项计划。
- GEMM/GQA/GELU/Sum正式examples回归，预测变化必须解释，不直接改expected。

本批不修BMM的隐式shared publication：固定TileLang的ThreadSync发生于
LowerTileOp之后，需要另行说明中间层的可用合同，不能靠补前置事件解决。
