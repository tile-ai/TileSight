# Warp shuffle独立设计审阅

结论：**DESIGN PASS**。审阅基线`474b45b1c8c027c8d722ebcc00cb7722a6d95fed`，分支`fix/source-shuffle-dependencies-20260914`。已完整阅读`source-shuffle-20260914-cn.md`，核对catalog、extract、Work表达式复用、执行次数、依赖投影和官方成本适配路径。该设计可以实施；以下为设计已有合同的具体落点和实施验收要求，不代表代码已经通过。

范围仅为两个冻结shuffle case；详细诊断证据读取`../tilesight-scan-101-20260911/incomplete-diagnosis/bb0d1e2cad86a438.shuffle-probe.json`及同前缀`.tir.txt`。未修改生产代码，未将探针规则作为正式支持，未审阅BMM/TopK依赖方案，也未检查编译产物或扩展指令成本模型。

## 1. 表示可实施

`model/semantics/catalog/surfaces.py`已经将xor解析为`pure_arithmetic`、`cuda.shuffle.xor`；表达式、Evaluate和Call事实都经`resolve_tir_call_surface`。集中shuffle规则及签名检查有明确接入点，必须同时检查字面量mask/width，不能沿用现有仅传dtype的参数而遗漏值约束。

`extract.py`为Call递归构建全部`operand_ids`，再记录Call结果关联，适合补充设计要求的collective来源事实。探针恰好证明为什么不能依赖`argument_expr_ids`定位：`call:0002`只有value的`expr:0188`，广播`call:0003`只有value/source两个ID；对应表达式则都保有完整四参数。正式数据应保留成员调用身份、四参数及其表达式ID、线程axis、模式与参与假设，并在Work/JSON往返中保持可追溯。

线程组纯值表达式与组级Phase兼容。无需为shuffle添加CTA存储barrier，也无需把调用改为reduction。当前scope含义应明确为值在warp子组之间选择来源；原BufferLoad仍是各lane本地取值。source参数计算若包含真实BufferLoad，保留原访存；仅有lane选择关系时不得合成额外访存。

full mask不单独证明源码调用有效参与。设计已要求记录同步调用有效参与假设；应把它与“签名精确识别”区分。两个输入中的三个shuffle均在条件生产分支之外，位于32线程域，满足本轮采用的源码前提。未知/不支持的参与关系不能由`exact`签名标记隐式升级为已证明的任意lane支持。

## 2. 跨lane数据关系没有要求逐lane建图

探针三个成员为`expr:0191`（down）、`expr:0235`（index）、`expr:0309`（down）。对应Operation及实际图关系如下；箭头均能在探针dependencies中找到，不以Phase总数代替检查。

| 源码关系 | Operation路径 | 证据 |
| --- | --- | --- |
| old_partial累加→第一次down | `0019 → 0020` | `access:0013 → access:0014/0015` |
| down结果→条件lane生产v_new | `0020 → 0021` | `evidence:0006`定义值依赖 |
| 条件lane生产→广播 | `0021 → 0022` | `access:0017 → access:0018`的RAW，另有写后写边 |
| 广播→h_new | `0022 → 0024` | `access:0019 → access:0022` |
| h_new→状态输出及out_partial累加 | `0024 → 0025/0026` | `evidence:0007/0008`定义值依赖 |
| out_partial累加→第二次down→输出 | `0026 → 0027 → 0028` | `access:0026 → access:0027/0028`；`evidence:0009` |

`dependency_projector.py`按buffer组织访问，没有按local scope删除同actor依赖；线程条件分支也没有被当成全组互斥路径。`AccessUseIndex`保持直接访问所有者，`SourceSemanticIndex`能追踪定义引用；probe的定义值依赖边与buffer边共同闭合上述路径。正式实现必须继续保留这两类证据，不能把定义内BufferLoad复制到每个使用者来弥补依赖。

对这两个case，组Phase完成表示所有参与lane的该阶段值就绪，因此`0021 → 0022`已经让广播等到源lane的条件生产完成。两个64轮累加还分别保有distance=1的carry。无需为这两条跨lane关系引入逐lane actor或通信时间。正式重放仍须逐条断言路径和carry，不能只断言`32 phases / 24 dependencies / complete`。

`observable_work.py`按整buffer保留writer，适合该保守组模型；尤其探针中的`old_partial/out_partial/v_new`归一化scope为`scalar_state`，不是普通`local`。`model/work/expressions.py`仅在同Operation复用，键包含有序operand及类型，跨定义所有者保留身份；四参数完整后不会把不同source/width或不同buffer输入误合并。正式测试应按设计核对这些边界。

## 3. 必须落实的计数与成本要求

探针存在设计已预防、但实施不能忽略的计数缺口：`operation:0020`和`0027`的`source_flops`均为2，签名是一次add加一次down，即当前探针只计了一次shuffle；广播`0022`则是96（三项×32）。因此探针的finite/complete成本绝不能视作验收。

具体原因在`model/lowering/work.py::_with_execution_count`：线程乘数依赖显式thread变量、scope=`local`访存或其他特殊条件；down只读取`scalar_state`，参数delta/width又是常量，未触发线程计数。正式实现须让本Operation拥有的collective成员事实证明线程执行域，并复用现有次数归属机制乘入32；不应要求source表达式显式引用thread变量。来自其他Operation定义的shuffle不能再次计数，也不能借用`thread_collective`标记再把线程因子重复加入。

对本例，每次down本身应有32个调用，加法所在Operation在相同线程域合计64个issue-equivalent；广播本身同样32个调用。width=2不是乘数。设计中的“独立循环重复只计一次”应理解为每个循环重复因子只归属一次：若调用实际位于N次循环中，总次数应为`32×N`，不是删除该循环重复。三个本例shuffle均位于64轮循环之外，不应乘64。

`model/backends/tilesight/operation_costs.py`已将pointwise arithmetic映射到官方CUDA engine的`ScalarWorkSpec`，每项`issue_equivalent_flops_per_op=1.0`，可承接设计选择。结构化近似说明应同时进入Work及实际成本binding的可见provenance；仅在语义source中留下说明不足。有限service_time表示官方吞吐近似可消费，不证明shuffle通信延迟精度。本轮不需要新吞吐容量、shuffle专用标定或CUPTI验收。

## 4. 放行边界

可按原设计进入实施。正式交付须补齐统一签名/JSON测试、条件生产到广播到消费路径、down的32线程计数（尤其无显式thread变量的scalar_state输入）、循环次数单一归属、复用和现有xor回归，再重放两个冻结输入并独立代码审阅。此次只对设计放行；探针尚无collective结构化来源且down计数错误，不能替代这些交付证据。
