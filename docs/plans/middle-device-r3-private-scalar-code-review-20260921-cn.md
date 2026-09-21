# R3 私有 scalar 排除：独立代码审阅

2026-09-21。最终结论：**限定 CODE PASS；未发现产品逻辑阻断，共用四代表集成 gate 已闭合。** FP8 仅关闭私有标量依赖误判，未恢复完整 latency；不据此批准其后续工作量求值修复。

范围为 `dependency_proofs.py` 新增 `_private_for_exclusion` 及 `private_exclusion` 调用切换、`tests/test_source_private_scalar.py`、原依赖测试的 scalar expected 及说明。同文件下部正在实现的等价 guard 不计入本结论。未修改产品或测试、未运行 GPU/编译器、未抢跑四代表或全套测试。

## 源码与反例

- 原 `_private` 完全保留；新增资格先复用原 local 路径，scalar_state 则要求 local_allocation、非空字符串 storage_identity，且全部 buffer 中没有其他同 storage view。当前访问仍指向 scalar、另有 shared/unknown alias 的情形亦被拒绝。
- 只有 `private_exclusion` 改用新资格；其相同 buffer、同一 control/condition、相反 arm 和 `_invariant` 检查未变。reaching-store 的入口仍调用旧 `_private`，没有新增 scalar_state 状态求值域。没有删除已有顺序、前沿、效果或 payload 检查。
- 原 scalar expected 修改附有能力扩展说明；新增独立测试验证无来源、参数来源、缺失/空/非字符串 identity、shared/scalar/unknown 同存储别名、变化循环谓词、同臂不排除及 reaching-store 不扩张。真实 `T.alloc_var` 提取测试确认 scope/source、两个操作和两个写访问均保留，并得到携带 buffer 证据的私有排除。
- 两项测试加强建议已关闭并复读：`residue_fixture(store=True)` 原 local 得到 disjoint，仅将 private buffer scope 改为 scalar_state 后保持 unknown；另将 guard 叶子替换为真实 access_leaf 形式的 BufferLoad，确认 private_exclusion 拒绝。没有为测试修改产品支持域。

审阅者通过 AST 独立比较本地与 `/home/ang.gao/r3-dependency-20260921-gm3eBN` 的 `_private`、`_private_for_exclusion`、`private_exclusion`、`_invariant` 及两个测试文件，全部一致。因另一子项并行修改同文件，不以整文件 hash 冒充 scalar 独立身份。

## 独立核证的执行记录

最初独立读取远端 `r3-private-scalar-tests.xml` 为 44 tests、0 errors、0 failures、0 skipped，3.141 秒；其中真实 local.var 集成测试未跳过。两项反例补齐后，再次独立读取更新的 XML：**46 tests、0 errors、0 failures、0 skipped，2.987 秒**。主 session 末版本地记录为 45 passed / 1 skipped，1.14 秒，不把本地跳过算通过。

独立读取并完整比较 `r3-fp8-projection-before.json` 与 `r3-fp8-projection-after.json`：

- 同一冻结 bundle SHA256 `7daac042a8259e96efeaf423fff44d9d5879751d896961bb19212dca1c1b4d24`，同一 semantic facts digest `451591f18193e0a1956f8026ad2cdf934460da7f6c27cc8d5a53cc7bfbc7e755`。
- 原 21 条依赖的完整列表逐字段精确相同，edge SHA256 均为 `67ec9af2ab60b7a6fa7ca4fdf58a2c3513303d340d8a7e3784e7124391e216a2`。
- 原一条包含 22 action hazard 的诊断消失；修复后 diagnostics 为空。不是删除原有 21 条边。

审阅者另在本地对同一保存事实进行纯 CPU 关系查询：展开原 22 个 action hazard 内的同 buffer access 组合，共 **39 对访问，全部 disjoint，理由均为 private_invariant_opposite_branches**；每条结果均携带对应 buffer、control:0000、expr:0030 证据。没有调用 capture、lowering、workload 求值或 latency。

正式 FP8 `r3-fp8-formal/fp8-lightning-indexer/result.json` 已独立读取：`status=failed`、`stage=values_work`、`SourceValueError: cannot determine required workload count`、`gpu_execution=false`，process 6.073544 秒。表明此前依赖阶段已越过，但后续工作量求值仍阻断；不得写为 prepared/native/latency complete。

## 共用集成 gate：已闭合

与等价 guard 合流后的远端六模块 XML 已独立读取：124 tests、0 errors、0 failures、0 skipped，5.155 秒。四代表均 complete，五份 IR 和模型 latency 对 R1 baseline 精确一致；完整 profile 递归比较在既有身份/摘要/capture 耗时类别外差异为 0。详见[等价 guard 独立审阅](middle-device-r3-equivalent-guards-code-review-20260921-cn.md)中的原始路径、完整核证范围及数值表。没有重复运行六例或新增全套重跑。

两子项分别 CODE PASS，共用 gate 已关闭；不扩大到 fragment/register、scalar reaching-store、数据谓词推理或 FP8 后续求值修复。guard 的 down 后续 native 范围失败亦不由此批准绕过。
