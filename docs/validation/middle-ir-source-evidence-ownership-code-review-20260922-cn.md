# S0d 原生输入与源证据分离：独立代码审阅

日期：2026-09-22。审阅者：独立 session `/root/identity_test_fixture`。

结论：**限定 CODE PASS，无代码阻断；四 examples 集成结论仍待正式结果。** 对照 [设计审阅](../plans/middle-ir-source-evidence-ownership-design-review-20260922-cn.md) 完整核查 capture.py 增量与 test_capture_source_isolation.py。S0c 的 JSON 编译副本方案不恢复，S0d 是替代其对象所有权合同的新实现。

## 核对结果

- source_json 在 lowering 前取自原生 module，load_json 仅建立独立的 source evidence module；source_prim_func 取自该证据模块的唯一根，没有第二份独立重建产生根身份不一致。
- 唯一 `lower_to_host_device_ir` 调用明确传原生 `module`，不传证据副本。没有 DeepCopy、renew_defs 或按名字恢复 Layout placeholder。
- 在 lowering 前及返回前都检查 evidence module 的 JSON 仍与事前 source_json 逐字相等；返回的对象快照绑定证据模块/根。没有用原生对象事后状态覆盖源 artifact。
- capture.verify 原有 source module/root/artifact 以及 middle/normalized/host/device 的校验保持。optional late failure 仍只有源与中间层的证据，没有伪造可执行 device。
- API docstring 明示原生输入可能被上游修改、返回 source 为不可重编译的证据对象、再次编译须重新取得原生输入。没有继续宣称调用者对象不变。

新增/迁移测试在成功和 late failure 中确认 lowering 收到的确是原对象，刻意修改 module 后捕获证据仍保留事前原文；公开 source 不 same_as 原对象但 root 确属自身 evidence module；替换成已变的原 module 后 verify 必须拒绝。另真实公开 GEMM Layout 直接 capture 要求无 lowering_failure 且有 device_module，避免把 partial capture 当成 Layout 回归已修复。

## 验证口径

独立本地运行：

```text
PYTHONPATH=src;runtime/src
python -m pytest -q tests/test_capture_source_isolation.py tests/test_optional_device_context.py tests/test_device_execution_context.py --tb=short -rs
41 skipped, 0.43s
```

本地缺真实 CPU TileLang，跳过不计通过。主会话报告固定远端真实合同批次 **45/45 passed，10.13 秒**，包含 GEMM Layout 和成功/late-failure 输入修改反例；本独立 session 未重复远端 lowering。

四 examples 正式 `s0d-public-r1` 当时运行中。GEMM finished 不单独等于整批数值验收通过，须按最终四例状态/数值记录恢复 S0 集成结论。审阅者仅新增本文档，没有修改产品、测试或远端文件。

## 后续正式推进

主会话随后报告 `s0d-public-r1` 四 examples 全部 finished，GQA 为 516.897366us、未回退；GEMM/Sum/GELU 的精确数值对照当时仍待采数，因此不提前写成四例数值精确一致。NSA selected 正式 complete。sliding 不再由 Layout 失败降级并触发不实容量拒绝，推进到已单列的 synchronization_attribute 角色缺口；sliding 此时不计 complete，也不由本记录宣称固定54项全部通过。
