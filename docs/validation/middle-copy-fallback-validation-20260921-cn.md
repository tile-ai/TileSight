# Copy 中间意图回退：定向验证记录

日期：2026-09-21。对应 [批准方案](../plans/middle-copy-fallback-plan-20260921-cn.md) 和 [独立代码审阅](../plans/middle-copy-fallback-code-review-20260921-cn.md)。本文仅记录本子项；正式 fresh 23 项、四代表、全套及 wheel 由主 session 统一执行，不能用这里的历史 bundle 诊断替代。

## 实现边界

中央 `TransferModelingPlan` 保存每 op 的 transport/completion 配对、中间层假设、未采用逐 copy device 证据原因、semantic/schedule/input-context 摘要。managed 请求接入既有完整 CTA CopyGroups；TMA bundled 请求及同 barrier 的前置 producer 都检查单选举组和候选 lane payload 一致性，保留 expected=1、同 barrier/slot 固定单域限制。选举坐标只是抽象代表，不是实际硬件 lane。

同步、periodic、native、官方成本入口共同验证选择；实际 cache transport 和 completion Work owner 与选择核对，成本保存每 op/phase 消费记录，JSON 冷加载检查顶层、nested synchronization 和成本消费记录一致。JSON、HTML、Perfetto 均显式显示中间层假设。不存在最终 device copy 指令确认或新增成本定标。

独立审阅发现并关闭的缺口：

- CF-1：CopyGroups/data 当前按 buffer ID 分组，不能证明跨 view 字节别名。首版对 fallback 目标任一 operand 存在相同 `storage_identity` 的其他 buffer view 明确返回 `transfer_storage_alias_mapping_unproved`；同形/异形、managed/TMA 反例均覆盖。没有扩大全局 alias 分析，也没有改变非目标路径。
- CF-2：在实际成本绑定后核对 cache evidence 的 transport、唯一 issue/completion Work owner，再记录该 memory evidence 与组合 Timing 摘要。篡改实际 cache transport 会拒绝，而非只给入口结果添加标签。
- CF-3：合法顶层 plan 下，nested synchronization 换成不同 input context 并重签内部摘要也被冷报告拒绝；成本消费 transport 被改写也拒绝。没有在 report-only 路径重新运行模型。

## 定向测试

本地 18 个相关模块：**145 passed、57 skipped、2 subtests passed，16.75s**。覆盖 transfer、managed、sync、pipeline/classes/contracts/cost-entry/finite/periodic/quantity、async、report、cache 和 middle semantics；本地无 TileLang/固定官方成本环境的项目保持 skip。

远端隔离目录 `/home/ang.gao/copy-fallback-20260921-akQHsG`：`test_transfer_modeling.py`、`test_managed_copy_groups.py`、`test_transfer_request_acceptance.py` **58 passed，8.99s**，包含固定官方 TileSight CPU 成本路径及上述成本/冷报告反例。没有运行 GPU、CUDA codegen 或 latency。

证据：

- 本地 XML：`C:/Users/AG/新建文件夹/copy-fallback-local.xml`，SHA256 `7ff260c65afb7060c94b17b1bbb8cd28b7031399aecd61be468618f85e9c97e6`。
- 远端 XML：隔离目录 `copy-targeted.xml`；本地副本 `C:/Users/AG/新建文件夹/copy-targeted.xml`，SHA256 `0e5948c119f401492b6edacfc842f0cb0fcfd242cf9466e364a8bf289e8e67ab`。
- 远端命令环境：`PYTHONPATH=src:.:runtime/src CUDA_VISIBLE_DEVICES='' V2P_NUM_SMS=132 PYTHONDONTWRITEBYTECODE=1 TILESIGHT_SOURCE_ROOT=/home/ang.gao/tilesight-preview-20260920-r29R3c/upstream`；Python `/home/ang.gao/tilesight-source-venv-final-gvyoKK/bin/python`，`-m pytest -q tests/test_transfer_modeling.py tests/test_managed_copy_groups.py tests/test_transfer_request_acceptance.py --junitxml=copy-targeted.xml`。

## 冻结 23 项 CPU 诊断

输入只读来自 `/home/ang.gao/device-context-20260921-JWu6ay/formal-full-scan/<case>/bundle.json.gz`。原历史 profile 的 quantity context 对当前合同全部 stale，未修改或重签该证据。经主 session 批准，用原 semantic 和原 case 参数经既有 `prepare_source_values` 重新派生上下文；每行保留原 gzip SHA、新派生 bundle/context 摘要及 semantic 字段变化清单。成功派生的 17 项在所比较 axes/loops/controls/accesses/buffers/regions/operations 中均无字段变化；6 项缺历史 extent 记录停止，不补造旧事实。

完整逐 op selection、sync/data 原因在远端隔离目录 `frozen-copy-final.jsonl`，本地 `C:/Users/AG/新建文件夹/frozen-copy-final.jsonl`。SHA256 `bc2fd007e40befd972afd04c7b6f76fbb5982210a0fb2b9afaebeb9c52097657`。诊断脚本同目录 `probe_copy_fallback.py`；每 case 子进程 60s 上限、sync 20000 events 上限；23 项合计 65.44s，无超时。

| 分组 | 数量 | 结果 / 具体限制 |
| --- | ---: | --- |
| 历史 contextual extent 缺失 | 6 | decode-nosplit、mha-paged-decode、paged-decode、sliding、sliding-varlen、unmapped-mha-decode；`axis:0008`，不作为当前产品失败或正式通过 |
| sync complete，数据范围仍未证明 | 2 | bmm-fp8、conv1d；`access_image_enumeration_limit`，conv1d 另有 read version unresolved |
| sync complete，后续 generic multiplicity 缺口 | 4 | deltanet-fp32、gated-deltanet-fp32/native、gla-fp32；`unbound_generic_time_multiplicity` |
| sync 缺 publication | 3 | bmm-f16、gdn-dh scan、unmapped-gemm-basic |
| 分区 managed 未支持 | 2 | deltanet-native、gla-native；TMA 成功不掩盖 managed 缺口 |
| 非连续访问形状 | 2 | gemv m1/m2；`sparse_access_image` |
| 未完成 barrier generation | 3 | attention-bwd 两例 slot16/17；unmapped-gqa slot8，另有 named-barrier blocked |
| 已知 storage view alias | 1 | conv2d operation:0001；新精确范围限制，不为计数放松 |

总计 **6 sync complete、11 sync incomplete、6 历史上下文不足**；不声称 23 项已成功，更不声称通过数据版本或获得 latency。旧 actual-completion 总 guard 不再无条件拒绝，剩余具体阻断保持原证明强度并交由正式 fresh 入口重新定位。

## 产品冻结点

以下是提交主 session 启动正式 gate 时的关键文件 SHA256；后续若代码审阅要求修改须重新通知主 session，不能沿用该冻结 gate。

| 文件（均位于 `src/tilesight_for_tilelang/`） | SHA256 |
| --- | --- |
| contracts/source/transfer_modeling.py | `d347b99e80884f32448683fad2146826bef5dc5c9995abba2af320bcb0243343` |
| model/graph/transfer_requests.py | `dbf59ccc3998dbc8c026c34e3a5979a299511fe674a91c7d4ea96eef4c82e86d` |
| model/graph/synchronization.py | `27bf7eec3d02683734e75a079f9b1ab7bfc849537da53ea5da4bf65f0c4d6dee` |
| model/backends/tilesight/source_pipeline_costs.py | `b2b170857fb60cc9f0d57532db73ad7fc3b2d39faab297b2a0995c4997d5ef5a` |
| contracts/results/source.py | `974782569a265931ab03cb760d62cef443db87122e54009891c0ffd18a4242dd` |

`git diff --check` 无空白错误；既有其他子项 dirty 修改保留。未 commit、push，未修改冻结输入或 R3 基线目录。
