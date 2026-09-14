# NCU runtime 四项修订验证与边界

2026-09-14；修订基线`753a4cf830d4749c8d6dc273c577ab65b3d5d138`，仍在
`feat/ncu-runtime-joint-20260914`独立工作树。主仓库、Perfetto均未合并或修改。
本记录取代前次报告能力的过宽理解：六个问题表头不等于诊断完成；前次没有命中计数反馈，
也不应把固定`eligible=False`解释成正确的完整比较功能。

## 本轮结论

四项补充实现及独立审阅通过；真实H200受控GELU验证了新增LSU命中计数→L2需求候选。
功能不是“所有cache统计均能回灌”：明确支持普通LSU global-read完整集合，未知路径整组拒绝；
L2 miss→DRAM、TMA专属命中反馈仍未实现。报告能给数值依据的诊断线索与观测差异，
但不能从汇总counter确定Phase级瓶颈、实测重叠或精确CTA负载。

|发现|补充结果|
|---|---|
|固定六问题说明|集中版本化规则、可覆盖阈值及出处；low/high改变判断；cache/流量/利用/stall/SM离散有数值证据，missing和矛盾计数不标正常|
|无hit反馈|新增根正式ObservedCacheCounts；LSU L1 hit/total派生L2请求字节，完整源读路径证明、按原需求和发生次数分配、direct优先及单owner|
|误差永久隐藏|同源同GPU kernel-body范围显示三套原值与signed relative difference；环境单独三态，精度默认not_assessed；六处显式scope冲突均拒绝|
|CSV吞坏行|严格长/宽表、完整单位行、截断/多列/第二launch残行/未闭引号报结构错；只允许空行及明确尾部边界，保留原raw|

规则是筛查启发式，不是NVIDIA性能阈值。当前默认利用80%、stall20%、低命中20%、
sector/request>16、同组流量/原估计>1.25、SM周期离散0.25、occupancy差15百分点。
例如高sector/request可能是宽向量访问，低命中可能是合理流式访问；不会据此确定原因。

## 独立审阅

设计：`ncu_runtime_joint_integration/design_review`独立session提出一项阻断：不能仅匹配
默认coalesced标签并遗漏其他可能的LSU读。方案修订为全读集合语义证明后复审PASS。
所有可能贡献counter的global read必须唯一归入；只允许排除显式TMA；未分类或混合记录
使整个派生候选not_applied，不是把总量分给已知子集后保留另一个潜在贡献者。

实现：`ncu_runtime_joint_integration/implementation_review`重新独立审阅，通过33项runtime
定向测试及额外只读探针，核验baseline集合不匹配时不比较、exact global→fragment copy纳入、
implicit global→shared和未知cp_async拒绝。随后独立检查真实CSV、artifact哈希、分配总量、
native消费摘要和环境unknown时显示差值，给最终PASS。最后补查六处scope声明冲突拒绝，维持PASS。
Reviewer不承担实现，没有以审阅替代现场执行。

## 真实证据

本地只新增`C:/Users/AG/新建文件夹/tilesight-runtime-evidence-20260914/amendment/`；
原证据只读。远程新目录`/home/ang.gao/ncu-runtime-amendment-20260914-AkmruzsX`。
183配置经现成`tileops-dev`SSH访问，未改权限、驱动或锁频；NCU2026.1.1.0，
`RmProfilingAdminOnly=0`，H200132SM，目标UUID
`GPU-a4b256c9-c56a-0ef5-19fa-482196cc3274`，driver595.71.05，采集时SM1500MHz、memory3201MHz。
TileLang0.1.12；官方TileSight保持pin`48e4158459bee5df830ae4ab7dda541edaa3dc4d`。

GELU67108864个BF16元素，grid32768×1×1，block128×1×1，singleton cluster，warmup5，
application replay，cache/clock control均none，profiler启动后精确main_kernel一次。
新request仅不请求`l2_read_sectors`，并保留metric_keys与实际argv；没有改CSV或观测值伪造missing。
新报告66supported、1missing（明确not requested）、1unsupported（SFU）；capture/import/version退出码均0。

首轮新采沿用了旧presentation index未含phase_ids的manifest，当前driver包含phase_ids，
完整receipt摘要严格拒绝联合。保留这份失败关联证据，没有修改摘要绕过；重新prepare→新request→
新目录采集`gelu-capture-r2`后闭环成功。这不是权限问题，也没有重试规避权限。

`gelu-capture-r2/capture.ncu-rep` SHA256：
`963300fb50a1f27a752b44ff091d96d5ca6dd3f37d10fe81ecd7f4fcc95ef33f`。
`joint-consumer-proof.json`及`verify_amendment_evidence.py`保存可重复校验：

- global LSU read total4,194,304 sector，hit0；miss×32=134,217,728B，原计数及分母保留。
- 访问`access:0000`是exact global→private-register copy，完整覆盖LSU读集合；32768次，权重1，
  每次4096B，owner为`l2/read/lsu_global`，没有重叠的`l2/read/all`。
- native实际消费的memory payload摘要
  `a758ea33242b35bddb2d1d84c1d8fa90b522c1623e4e300facb36c0335812b52`完全一致。
  官方`make_op_group`的L2需求4096B/occurrence，service time`5.38110593574585e-08s`；
  没有改L1.5或按总时间生成Phase。此case派生值恰等于原估计；非零hit的效果另由守恒测试验证。
- 原full capture仍采用direct L2/read，拒绝同时加入derived；未重采全指标覆盖原证据。

|同源kernel body|数值|相对NCU有符号差异|
|---|---:|---:|
|原纯模型|71.231390476μs|−14.6479696%|
|联合模型|71.246403348μs|−14.6299807%|
|NCU|83.456μs|仅对照，不输入成本|

这些是观测条件下数值差异，不是精度达标。缺同源官方采集条件参考，environment=unknown、
accuracy_assessment=not_assessed；官方max_freq不当作精确实测定标频率，不进行频率缩放。
新报告还指出scoreboard25.77%的等待线索、同范围L2写流量较原估计高；
L2 write hit6,294,061超过total6,290,502，明确标invalid_evidence，不派生该组命中率。
其原因未证明（可能涉及采集/replay差异），不篡改计数使其自洽。overlap仍证据不足。

## 测试与安装

- 本地定向最终63passed、16skipped、18subtests：本地官方依赖缺失对应skip。
- 183最终双wheel隔离安装，从site-packages运行：79passed、18subtests，无skip。
- 最终runtime-only Windows venv中根包不可导入，仍成功导入报告模块、生成真实独立报告及
  已有joint离线HTML/CSV。源准备/联合执行才需要根包，依赖方向未反转。
- 最终交付wheel重跑四个代表源case（仅正式纯模型建模，未新采其它GPU kernel）：
  GEMM/GQA/Sum/GELU均complete，prepare/model身份一致，kernel秒数及完整source-matrix.json
  与前次记录逐字一致，分别为0.0026717558313185392、0.0005026986365502127、
  0.00003662140952380952、0.00007123139047619047。
  无observed inputs时binder提前返回，纯模型无反馈证据，不以NCU新采范围替代纯模型验证。

交付wheel位于本地amendment/wheels-delivery/，版本均0.3.0：

|包|SHA256|
|---|---|
|根包|`960aa182696f48c09a91388bbdb4dcab511b7d7ea4533171ca09cf25377e1ab6`|
|runtime|`87b8e785958121ecc98d4e990a4a5019cf9047299ed8544a1e1a13209f9dfea9`|

可复现核心命令（输出使用新路径，勿覆盖原证据）：

```sh
python -m pip wheel --no-deps --no-build-isolation . ./runtime -w /new/wheels
python -m pytest tests/test_ncu_runtime.py tests/test_ncu_runtime_amendment.py tests/test_refactor_runtime_contracts.py tests/test_source_pipeline_cost_entry.py tests/test_source_synchronization.py tests/test_source_residency_grid.py -q
tilesight-tilelang-runtime prepare --entry gelu-entry.json --output new-manifest.json
tilesight-tilelang-runtime capture --request new-request-with-current-manifest.json --output new-capture --ncu /usr/local/cuda/bin/ncu
tilesight-tilelang-runtime joint --entry gelu-entry.json --observation new-capture/observation.json --output new-joint.json
tilesight-tilelang-runtime report --observation new-capture/observation.json --joint new-joint.json --output new-report
```

新request的metric_keys、argv、manifest、receipt和全部原始导出见amendment证据；报告可分别查看
`delivery-runtime-report/report.html`和`final-joint-report/report.html`。

## 未完成边界与集成提示

未新采GEMM/GQA/Sum；Sum旧报告只是历史导入。persistent/非singleton cluster、未知读路径、
L2 miss→DRAM、TMA专属统计回灌、动态SASS恢复workload、spill归属、Phase实测重叠和精度认证
均不宣称完成。C类始终只诊断，不修改官方能力；纯语义和原纯模型结果不覆盖。

main现已发布至`a99c68fecc02271f34f5780d2570d46d08592f67`，本分支仍基于旧baseline，未自动
merge/push。未来集成必须检查memory_costs.py两侧supplemental access计量与observed demand
权重/完整owner的交互，不只解决文本冲突；Perfetto报告接口由联合JSON消费点另行集成。
