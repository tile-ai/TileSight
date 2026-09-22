# 中间 IR 前置操作：首批实现验证

基线：e4f60976be09d8d7bc50c31002b8f8c889af6fa8；本批尚未提交。
总范围仍为54项，本文件只记录第一批，不代表整体完成。

## 实施与审阅

[具体方案](../plans/middle-ir-generic-prelude-contract-20260922-cn.md)
已获[限定设计通过](../plans/middle-ir-generic-prelude-design-review-20260922-cn.md)。
实现复用中间语义树和既有有限循环解释：

- actor_execution维护共用的前置区域选择，不按kernel、buffer或barrier名字识别。
- synchronization统一执行这些根，保持独立同步control与时间坐标；
  将逐线程advance frontier分别交给各角色，不把异步提交改成同步等待。
- CTA census复用同一组根和自己的既有Work遍历，避免仍按单次入口漏掉循环。
- 已登记的control-only token元数据不生成generic Work事件，仍须通过后续
  requires_zero_work_metadata验证；未知control不能以此忽略。
- 同一屏障槽跨前置/角色区域仅接受已审阅单代关系，代际复用不猜测。

不改phase成本、kernel源码或测例参数，不删除数据依赖，不改周期折叠规则。

## 原始结果

183目录：`/home/ang.gao/middle-main-20260922-RX6Blh`。
Python：`/home/ang.gao/tilesight-source-venv-final-gvyoKK/bin/python`。
TileSight：`/home/ang.gao/tilesight-preview-20260920-r29R3c/upstream`，
revision `7dd2179f0e8f89039cd1296b184750cde759fa5d`。
固定TileLang 0.1.12开发环境。CUDA_VISIBLE_DEVICES为空，V2P_NUM_SMS=132；
只做CPU lowering和模型分析，没有新NCU/CUPTI/GPU运行。

补充31项基线 `s0-expanded-31`：1 complete、25 unsupported、4 failed、1 timeout。
timeout仍在54项范围内；result.json的elapsed_seconds可能只是最后checkpoint，
例如persistent的56.16秒不是完整耗时，该例达到了360秒工作进程上限。

第一批11项正式重放 `s1-prelude-11-r1`：全部仍为unsupported，不能记为新增latency覆盖。
重放后逐例用保存的bundle和对应value_analysis重建同步/访问证明，结果为：

| 测例组 | 项数 | 同步解析 | 下一个问题 |
|---|---:|---|---|
| attention bwd h16/kv16与h16/kv4 | 2 | complete；前置动作各2个 | unordered read/write frontier |
| decode、MHA paged、paged、WGMMA prefill、MHA decode | 5 | complete；前置TMA各1个；访问证明也complete | no_barrier_links_all_repeated_actor_axes |
| DeltaNet fp32、GatedDeltaNet fp32/native、GLA fp32 | 4 | complete；前置动作774/777/777/647 | correlated multidimensional access；GLA另有重叠非同形范围 |

这证明前置漏遍历已修复，不代表后续访问和流水表达已解决。新增循环坐标保留，
不能删除它们、将它们随意塞进异步周期来取得数字。

## 测试与回归

183最终相关合同组：**111 passed、0 skipped，17.65秒**，
`s1-prelude-contracts-final.xml`。含generic prelude、CTA census、actor私有状态、
同步协议、transfer请求、事件phase、周期折叠、quantity context及contextual cost。
新增真实TIR用0/2×3轮前置循环验证唯一phase实例、Work次数和前置写量：
`outer × 3 × 64 × 4`字节；初始化/前置与角色状态重放不能重复收费。

开发中一次public GQA回归失败保留在`s1-prelude-public-r1`：
`unsupported_partial_actor_action:control:0001:synchronous`。
原因是前置元数据被当作可执行动作；已按catalog通用分类修复，补了独立根和
sequence内元数据两项测试，没有GQA名称特判。

四个public examples复验在`s1-prelude-public-r2`，全部complete且预测值与基线完全一致：

| Example | kernel body（微秒） |
|---|---:|
| GEMM | 3302.427094456787 |
| GQA | 516.8973663419234 |
| Sum | 36.62140952380952 |
| GELU | 71.23139047619047 |

本地/183的三个产品文件及新增测试SHA256逐项相同。
actor_execution `d835508b2bbe0987282851170ff6897826b3f813012ed3284ba4e0230c623bf7`；
synchronization `e74950b2558e81ad8a1a5146db63b17bb61b7cdeb18a361399a173cf49ed9621`；
cta_census `a86e25292ed1c2e5765d5b5e9a50ee6f99c75b74ce2cdc2d9bd58987f017e72c`；
test_generic_prelude `18691e04f9775853eeb0e111cc33c57ba20f34a1b345e4fc012df9548689311c`。
最终独立代码审阅以[审阅记录](middle-ir-generic-prelude-code-review-20260922-cn.md)为准。

## 本批额外记录的数量缺口

新增真实小例还发现原Work projector对`if tx < 32 / else`中两个标量读写叶
沿用64线程乘数：两个写叶合计512字节，实际逻辑应为256字节；读量也相应翻倍。
前置64线程Work计量正确，census与已有Work输入对账一致，但角色参与数尚需
在Work投影阶段处理。这是S4需要系统解决的数量问题，不在本批改旧Work口径，
也不把该小例声称为整kernel总量完全正确。
