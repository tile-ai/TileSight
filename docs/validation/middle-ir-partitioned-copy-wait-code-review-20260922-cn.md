# S3b 分区 copy/commit/wait：独立代码审阅

日期：2026-09-22。审阅者：独立 session `/root/identity_test_fixture`。

当前结论：**限定 CODE PASS；R1 已修复并独立复现关闭。** 最终 decoder 变更的固定远端真实回归仍由主会话在冻结扫描结束后补做。已按 [批准方案](../plans/middle-ir-partitioned-copy-wait-design-20260922-cn.md) 核查中央 transfer/synchronization 合同、wait_publication 查询、执行器 group 增量和新增测试；没有修改产品。初审反例保留如下。

## 已核对通过的部分

- 静态 query 保留固定安装身份、target、disable flag、原 direct SeqStmt/Evaluate/Call 证据，按 graph 是否含 partition 选择新规则；候选不是实际采用证明。
- 新鲜执行器要求 threadIdx.x 唯一、其它线程轴 extent=1/min=0、域为连续warp对齐区间；issue/wait 仍须完整 actor 参与。未登记 compiler 和复杂域不能借新规则准入。
- CopyGroups 保持 per-actor，wait(N) 先移动已完成组，publication 只清 completed，不清 pending/uncommitted。不扩大 implicit copy，不创建跨actor边，不改 Work 或成本。
- 新group action记录规则/编译身份/线程轴；group边区别于full-CTA。后续跨actor读的真实测试要求数据证明不完整，未因组内publication获得互见。
- 无partition继续旧rule，v1及旧full-CTA v2字段与假设路径保留。新规则roundtrip测试及旧格式测试仍在。

## R1：group 边可改标为 full-CTA 并跳过域校验

`validate_synchronization_plan` 只进入 `compiler_actor_wait_publication` 分支。独立 CPU 构造中央合同认可的 group publication plan（128线程连续域、同actor copy completion→eligible wait release、新rule和identity证据），先正常 JSON 往返通过；随后只将边 reason 改为 `compiler_full_cta_wait_publication` 并删除 wait 的 group-axis evidence，JSON 回读仍通过。

因此同一非generic actor可以被报告为 full-CTA publication，并规避新域证据要求。不是要求验证器重跑 compiler 或全量异步队列，而是新旧scope边界缺少直接检查。

最小修正：对两种 compiler publication reason 先做共同的同actor copy完成→wait释放、policy/eligible/identity检查；full reason要求 actor:generic；group reason继续要求新rule与完整warp域。增加group→full改标的JSON负例。旧generic/full规则和新policy下generic实际wait均须保持兼容。

## 独立测试

```text
PYTHONPATH=src;runtime/src
python -m pytest -q tests/test_partitioned_copy_publication.py tests/test_compiler_wait_publication.py tests/test_partition_empty_commit.py tests/test_managed_copy_groups.py --tb=short -rs
31 passed, 25 skipped, 1.65s
```

本地缺 TileLang/固定官方库，25项跳过不计通过。主会话提供固定环境 `/tmp/s3b-contracts-r2.xml` 为56 passed、8.55秒，包含真实分区识别fixture修正后的测试；本独立会话未重复远端lowering。两个native原例 `s3b-two-r1` 当时仍在运行，未据此登记complete。

R1修复后再给限定CODE结论，不要求扩大本批分析范围。

## R1 复审与正式推进

最终中央校验对两种 compiler publication reason 统一检查同actor、copy completion→wait release、eligible control及policy/identity证据。full-CTA reason只接受actor:generic；group reason要求新rule、非generic actor、完整warp域和唯一axis evidence。新增full_cta JSON篡改反例符合最小修复，不扩展离线执行重放。

独立临时CPU探针4项通过：原旧rule的generic/full记录、新rule下generic/full记录、新rule的group记录正常回读；group改标full且去掉axis evidence后明确以 `compiler full CTA publication requires generic actor` 拒绝。原反例已关闭。

同一命令复跑结果为 **31 passed、26 skipped，1.77秒**；多1项skip是新增真实TileLang负例，本地仍不计通过。主会话保留扫描期间远端代码冻结，待结束后同步最终decoder并复跑57项/原full-CTA集成，此处不提前登记远端最终通过。

主会话报告两个native原配置正式均complete：DeltaNet **63.22199365079356us**，GLA **25.55599388749616us**。这是正式入口推进结果，不代表实测精度验证或固定54项全部完成；最终decoder修正不修改它们的生成路径、依赖、Work或成本。
