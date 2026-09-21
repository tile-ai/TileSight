# Copy 中间层意图回退：独立设计审阅

2026-09-21。结论：**限定 DESIGN PASS**。可按本方案实施首版 managed full-CTA 与单选举组 TMA bundled-arrival 回退；未发现必须重新设计的阻断。不是 CODE PASS，不承诺原 F01 的 23 项全部取得 latency。

本审阅遵循用户已确认的行为改变：缺可靠逐 copy device 证据时，可以选择完整的中间层协议估计并报告假设；**不得再以“没有证明实际 lowering”作为这类请求的整体拒绝理由**。证明范围仍限于所选模型的同步、访问版本及计费自洽，不补造实际执行事实。

## 审阅依据

完整读取 copy 方案、总方案及 optional-device 方案 A；只读核查 `transfer_requests.py`、同步动作/代际构建、CopyGroups、async-copy/TMA catalog、成本统一入口、cache/topology transport 读取点、profile payload 与 HTML/Perfetto 出口。未运行 GPU、lowering、编译器、模型或昂贵测试，未修改产品。

独立核对固定 TileLang 源码：copy.cc 的 leader_scope_threads 默认来自当前 thread bounds，显式值为正的 32 倍数；producer 的 expect_tx/copy/可选 arrive 同受 shuffle_elect 包围。intrin.h 使用 canonical warp index 对 ceil(H/32) 取模并在合资格 warp 内选一个 lane，不按 actor 起点重新编号，也没有固定 lane 0 的保证。CurrentThreadBounds/ComputeThreadBounds 确实使用当前约束下的界，而非无条件 CTA 大小。

源码 SHA 与方案一致：copy.cc `0c528350d7222e89b6c1757f713f4fcfb194450af7607db4f22f401e9c4a9f88`；intrin.h `88a8b7ec73c833f94bde974932a515b715138ed155c9702b2d2cb3c02b1203ec`。这只支持建模规则，不是本次操作的 device origin 证明。

## 成立的关键合同

1. **单一机制/完成协议选择。** TransferModelingPlan 独立于原始 requested_transport，绑定 semantic、schedule、quantity/input context 与版本；四入口、同步、成本及报告消费同一选择与 digest。成本不再独立猜机制，选择成功也不等同 sync/data complete。不存在必须获得 actual 标记才允许估计的隐性门槛。
2. **managed copy 不重复计数、不补同步。** 每个逻辑 copy 只有一个 Work owner；issue 提供该 copy 的 completion，commit/wait/publication 为控制。复用现有组队列及空 commit ordinal；wait(N) 不能隐式 commit，storage barrier 不能完成在途组，wait 不能替代跨线程发布。完整 CTA/uniform actor 的限定明确，不把分区 actor 改名后放行。
3. **TMA arrival 与 tile Work 一致。** 首版限制为恰好一个选举组；arrival 贡献为一，完整 actor 仍拥有一次逻辑 tile Work。抽象代表只标识 elected domain 的 arrival token，不得用于 lane 相关地址/parity 求值或推断硬件 lane 跨次不变。候选 lane 的 payload/slot 一致性和稳定代际参与域必须通过既有值/访问证明，无法核对时返回具体未支持。
4. **代际与访问版本不降级。** 最后一个 emit_arrive 纳入同 barrier/slot 的所有尚待通知 transfer completion，再由显式正确 parity wait 释放；不能只等待最后一笔 copy。count/overlap、错误代际、提前读写、未到达 transfer 退出等仍拒绝。新 full-CTA TMA 路由只是进入已有解释器，不等同协议完成。
5. **假设必须可审计。** report_facts 保存实际消费的 per-op plan、digest、动态 sync 引用，之后 unsupported 也保留记录；HTML 的显式审计分组、summary、Perfetto 顶层元数据及已有 phase/resource 关联均覆盖。报告不重新运行选择器；旧报告只显示未记录，runtime 测量不能自动把本模型假设升级为 actual。

## 与 optional-device 方案 A 的接口

无设计冲突，职责应保持如下分离：

| 合同 | 负责的问题 | 不负责的问题 |
| --- | --- | --- |
| KernelExecutionSelection + 可选 DeviceExecutionContext | 同次完整 capture、kernel 归属、是否采用 kernel 级线程/shared/机制增强、runtime eligibility | 不确认逐 copy transport/completion |
| TransferModelingPlan | 每个目标 copy 采用何种中间层假设协议、资格/不活跃/未支持原因、消费身份 | 不证明唯一实际 device launch，不补 runtime eligibility |

`device_execution=None` 且 kernel selection 经过验证时，copy 选择正常按 middle 事实进行；device 已采用但没有 per-op 证据时，copy 仍是 middle_ir_assumption。两项可同时成立，报告必须分别展示，不能把 kernel 的 not_applied/adopted 状态复用为 copy basis。

plan 若保存到 Prepared，使用独立字段及中央 codec，不能占用 KernelExecutionSelection。正式 source 的 kernel 验证仍执行；copy 的 selected 也不能授权缺失 kernel 选择证明的正式 source。plan digest 进入同步/成本相关上下文，不需要扩展 V4 runtime 的身份含义或构造新 manifest 平台。

## 实现与 CODE REVIEW 必查项

- 迁移的是旧总 guard，不是删除所有检查：保留全 launch 不活跃证明、输入变化重准备、supplied projection 身份校验；inactive 不进入异步路线，不污染隐式/显式 commit 检测。旧 request_gap 不可继续兼任“识别请求”和“拒绝请求”两个职责。
- 单选举组与候选 lane payload/slot 一致性要覆盖新回退 generation 中**全部 TMA producer，包括前序 emit_arrive=0**，不能只检查最后带 bundled arrive 的 op。必要负例：前项 H=32/actor128、末项 H=128/actor128；前项四组不能被最后一次合法 arrival 掩盖成一次 tile Work。这是方案“每次逻辑 TMA op 恰好一个选举组”的具体落点，不要求扩展多组支持。
- 同 elected domain 的显式全员 arrival 与 bundled token 混用，不能凭一个代表坐标去重。保留真实 contributor/代际冲突诊断；本轮无须泛化新身份或 barrier 求解器。
- 对每个被选择的操作核对 requested/selected transport、cache binding、topology transfer、资源 Timing 和 event completion 的同源性；实际值相等不能代替消费凭据。控制零服务与 copy 工作量分开，不能既在原 phase 又在有限 event phase 计一次传输。
- unsupported 报告也应测试：选择已完成、后因缺 publication/wait/访问版本失败时，记录和假设仍可见；无时间 placement 的 Perfetto 仅保留元数据，不造时间片。kernel device adopted/not_applied 两路均验证 copy basis 不升级。
- 重放保留 23 项完整分母及阶段结果；具体协议缺口替代旧 actual-unproved 错误是允许的阶段进展，不能等同 complete。四代表、全套及 wheel 按主 session 合并末版共用一次，不要求额外 GPU/NCU 或重新证明 actual lowering。

上述为本次行为改变的验收要点，不新增协议范围或架构。F02 kernel 单 launch 证明由独立子项负责；R1/R3/R4 既有修复、MLA 数据版本、FP8 工作次数及 shared-expert down 范围问题不纳入本结论。

终次确认：已复读方案第 5.3 节与反例新增内容，明确所有纳入 generation 的 producer（含 emit_arrive=0/缺省前项）各自通过资格，并加入“四组前项 + 单组末项”及前项 payload/slot 不一致负例。补充已关闭，无待澄清设计阻断；维持限定 DESIGN PASS，可进入分组实施，最终以独立 CODE REVIEW 核查。

同次复读第 5.2 节对“一维”的澄清：依据绑定 tag 和非退化轴，允许 extent=1 的 threadIdx.y/z，完整坐标保留，不依据显示变量名。此项与单选举组范围一致，避免误拒绝标准三轴记录，不是扩展非退化多维协议；新增退化轴/改名正例及非退化 y/z 反例可接受。
