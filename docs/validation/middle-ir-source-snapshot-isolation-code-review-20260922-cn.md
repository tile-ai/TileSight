# S0c 源快照隔离：独立代码审阅

日期：2026-09-22。审阅者：独立 session `/root/identity_test_fixture`。

当前结论：**此前限定 CODE PASS 已因真实 GEMM 回归撤回，待修复。** 原审阅仅验证源对象隔离，没有证明 TileLang 自定义 Layout 经 JSON 重建后保持可编译语义；不能继续用于批准集成。原核查记录保留如下，修正方案见 [补充审阅](../plans/middle-ir-source-snapshot-isolation-revision-review-20260922-cn.md)。

## 实现核查

- 在保存完整 source_json 后，以 `tvm.ir.load_json(source_json)` 建立 compiler_module，唯一 lowering 调用改为接收此工作对象。
- 公开 source_module/source_prim_func、source artifact、单根限制和模块属性保留逻辑均未变。
- middle/host/device 仍来自同一次官方 lowering。没有重写 artifact、改变 capture tap、配置或 pass，没有放松 verify 的任何完整性条件。
- 新真实测试分别覆盖正常 lowering 和 middle 后故意失败：确认工作模块与原 module/PrimFunc 不 same_as、初始 JSON 和模块属性一致、update_func 只影响工作对象、原 module/PrimFunc JSON 不变、公开 source 仍是原对象，并调用 result.verify。

## 验证证据

独立本地设置 `PYTHONPATH=src;runtime/src` 执行：

```text
python -m pytest -q tests/test_capture_source_isolation.py --tb=short -rs
```

结果：**2 skipped，0.12 秒**，本地没有真实 CPU TileLang，不记作通过。

主 session 报告固定环境 `s0c-contracts-r1.xml`：**34/34 passed，7.66 秒**。这是成功/late failure 和既有 capture 完整性回归的真实环境证据，本独立 session 未重复 lowering。

NSA selected 后续正式重测尚未完成；NSA topk 旧批在 values_work 360 秒 timeout，均不由本次审阅计为 complete。仅隔离输入对象不代表其它输入或分析性能问题已经解决。

仅新增审阅记录，未修改产品/测试，未执行 GPU/NCU/CUPTI，未提交或推送。

## 正式推进补证

主 session 随后报告 `s0c-selected-r1` 的 NSA selected 已从原 kernel 正式 complete，固定 54 项累计 **22 complete**。此状态只更新 selected；NSA topk 的 values_work timeout 不因 selected 成功而关闭。本记录引用主 session 结果，未独立重复 profile。
