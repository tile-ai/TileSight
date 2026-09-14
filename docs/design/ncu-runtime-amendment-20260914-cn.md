# NCU runtime 四项补充设计

基线753a4cf830d4749c8d6dc273c577ab65b3d5d138；继续独立runtime工作树/分支，
不修改主dirty工作树，不合并Perfetto，不沿用前次PASS宣称六问题诊断已完备。
流程：本方案→独立设计审阅→实施→定向验证与真实采集→独立实现审阅→本分支提交。

## 1. 有数值依据的独立诊断

新增单一diagnostics规则模块和带版本的阈值配置，报告保留规则ID、采用阈值、实际数值、
计数/分母、scope、阈值来源。默认阈值是工具启发式，不冒称NVIDIA验收标准，CLI可用
JSON配置覆盖。规则给 diagnostic_hint 或 observed_difference，不能仅从utilization推断确定因果。

|问题|最小有效规则|默认值与边界|
|---|---|---|
|pipeline|TC/CUDA/SFU/DRAM高利用，barrier/scoreboard高stall|利用>=80%、stall>=20%给资源/等待线索；低于阈值仅本规则未触发，不等于无瓶颈|
|流量/效率|同口径sector/request较高，local/spill非零；有joint时各采用集合观测/原估计比|LSU sectors/request>16仅提示分散或宽访问，不能单凭它判定低效率；同组流量>1.25倍原估计为实际观测差异|
|cache|同层同方向hit/total低、或hit>total不一致|hit率<20%给低复用线索；没有期望复用证明不称确定异常；不同比例不可相加平均|
|overlap|汇总计数没有Phase起止|始终insufficient_evidence，说明不能定位实际重叠|
|负载|SM周期(max-min)/avg离散；theoretical与achieved occupancy差距|离散>=0.25、occupancy差>=15百分点为线索；不把平均warp数当物理容量|
|模型差异|同源同scope数值差异|显示signed difference，是否可作精度结论由独立环境判断决定|

问题摘要给出简明中文结论；证据细节HTML折叠，JSON/CSV完整同源。缺核心分母或本规则全部
缺指标仍insufficient_evidence，不用evidence_available取代诊断。保留原有源tile/Phase索引。

## 2. 命中计数反馈：LSU global read → L2 demand

官方ProfilingGuide 2.11.2明确L1 sector misses产生L2请求；2.11.3区分L2 miss到device/system/peer
及ECC等额外流量。因此本次实现一个物理口径明确的read路径，而不是L2miss×32=全部DRAM。

输入为现有真实NCU指标 `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum` 和
`l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum`。同launch、scope、单位sector，
0<=hit<=total、total>0；派生miss=total-hit，保存hit/total/miss及原始metric来源。
派生量是普通LSU global load未被L1满足而请求L2的sector bytes，不是L1.5命中率或DRAM实际流量。

根正式ObservedModelInputs新增有类型的ObservedCacheCounts，可选cache_counts字段；
selector仅在没有已采用直接L2/read/all流量时选择。binder从完整cache访问owner集合内，
先证明所有global read的访问路径：显式scalar/vector LDST，现有direct-LDST语义判定，
或exact tl.tileop.copy从global到local/fragment/register的操作可归普通LSU；显式TMA可排除。
不能只用cache层把None默认成coalesced_ldst的标签。未分类读（包括无可核验操作的standalone、
implicit global→shared、cp_async未知口径）使整个derived候选不采用；同一cache记录混合LSU/TMA也不采用。
全部可能贡献LSU global-read计数的读必须唯一纳入，只有明确TMA可排除并保留其原需求。
按该集合原L2请求需求×完整发生次数作权重，分配 (total-hit)*32 bytes，再除发生次数得到
每Phase occurrence L2需求。使用原make_op_group(l2_io=...)→Timing→native调度，无新成本。

一个资源/方向的all owner与LSU子集合owner互斥；duplicate派生owner拒绝。不同资源、
不同方向各自独立。零权重、缺失scope证据、混合/未分离方向、外部发生次数未知按现有规则
不采用。保存原需求、计数总量、权重、采用值、未覆盖路径；计数率不按Phase时间折算。
单个LD/ST L1指标永远不覆盖TMA，不把L1/TEX代入官方L1.5。L2 hit→DRAM本轮仍不支持，
清楚说明目的地和额外流量边界，不能称所有cache反馈已完成。

真实验证：现有GELU记录含4194304 global read sectors、0 hit sectors，作为只读计数依据。
补充capture配置允许显式metric_keys清单，保留requested/not-requested证据；新专属目录
真实采集同源GELU，仅不请求直接L2read计数，让命中计数派生需求自然进入正式模型。
这不是篡改观测副本或伪造缺失；同时保留full-metrics原报告证明direct优先。无需重采全仓。

## 3. 数值差异、环境匹配、精度结论分离

同源验证仍由manifest+receipt+observation_digest保护；比较还需双方timing_scope=kernel_body。
旧v2记录中duration_s的注册定义是单kernel GPU body，其默认scope明确记录为该旧合同定义；
显式scope不同拒绝比较。duration<=0或缺失不给除法结果。

无论环境未知还是不匹配，只要源/scope一致即显示baseline、joint、NCU和
(model-observed)/observed的signed relative difference，中文标明“观测条件下数值差异，非精度达标”。
环境判断单独返回matched/mismatched/unknown和逐字段理由：GPU/SM、采集cache/clock/replay/
warmup、实际频率与一份显式带出处的参考采集条件比较；缺参考则unknown。
官方arch.max_freq只列配置值，不当成准确实测定标频率，不把它直接用作mismatch定论。
可选comparison_reference由CLI传JSON、带source标识及GPU/SM/频率/采集设置；只比较实际可证明
字段，有显式冲突mismatched、全必要字段齐全且匹配matched，否则unknown。
精度阈值评价只有matched且用户显式提供允许差异阈值才可给，默认not_assessed；任何环境
状态都不调整官方成本。报告不再以eligible=False永久隐藏数值差异。

## 4. CSV结构失败不得吞行

定位唯一raw header后逐条校验。空白记录可忽略；表格内非空record列数不符立即抛
带逻辑行号/期望列数/实际列数的结构错误。long表要求完整metric列；wide表要求完整单位行，
单位行身份列为空且后续记录ID非空。重复header、截断记录、残缺第二launch不能被丢弃。
唯一允许尾部是独立单字段以NCU结构标记 `==PROF==` 开头的行；标记后禁止再出现表格记录，
不根据其自然语言内容判成成功或失败，采集成功仍由进程退出码/report/CSV结构决定。
csv.reader strict模式捕获未闭合引号。原CSV不重写；capture保留日志/错误，import CLI失败
不生成伪成功observation（stderr给结构原因）。

## 验证与结束条件

定向测试涵盖low/high规则确实变化、阈值覆盖/缺失、同范围流量对比、三个环境状态、
signed difference与零/错scope、四种CSV畸形、单位行和尾部边界、direct/derived互斥、
派生总量守恒和TMA隔离，实际native memory对象digest一致。四case纯模型仍不退化；
复用此前完整四case证据，只有模型需求binder变动涉及的定向正式测试和一个真实GELU联合gate
需新增验证，不重复全仓扫描。最后独立实现审阅处理具体发现至通过，明确未支持边界。

官方依据：https://docs.nvidia.com/nsight-compute/ProfilingGuide/#memory-tables
（2026-09-14实际查询L1/TEX、L2 Cache和Device Memory表格定义）。
