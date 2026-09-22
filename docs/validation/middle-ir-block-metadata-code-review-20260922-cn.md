# S0b SBlock metadata：独立代码审阅

日期：2026-09-22。审阅者：独立 session `/root/identity_test_fixture`。

结论：**限定 CODE PASS，未发现必须修改项。** 独立静态审阅 `capture_selection.py` 修改及 `tests/test_middle_block_metadata.py`；真实 TVM 执行证据来自主 session 183 批次，不声称本地运行过这些依赖测试。

## 核查结论

1. `_has_effectful_references` 复用原直接引用图，改成迭代遍历加 seen；Call/BufferLoad 判定不变，不将 statement 子树当成当前 statement 的表达式。
2. 仅外层 SBlock 使用临时 metadata 探针：reads/writes 为空，body=Evaluate(0)、init=None，其余 iter_vars、alloc_buffers、match_buffers、annotations 保留。未变更原 IR 或用于选择 launch 的原 OccurrenceIndex。
3. 原 body/init 仍存在于原 statement 清单，逐项通过原 launch 外执行/控制检查。多个 launch、外层 If/For 并未因 metadata 探针而跳过。
4. 不采用全局表达式 ID 删除。共享 BufferLoad 若同时出现在真实 Bind、allocation shape/stride/offset、iter domain 或 match source 中，仍按对应使用检查。
5. 固定 visitor 不遍历 annotations，因此补查 Mapping/Sequence 容器内 PrimExpr；每个表达式用既有 OccurrenceIndex 和表达式预算检查。未反射 opaque Layout 内部，不扩大解释器范围。
6. 新测试同时覆盖合法声明读取、原 IR JSON 不变、上述保留字段负例、init call、annotations 直接/嵌套容器，以及多个 launch 和外层控制。

## 验证证据

独立本地执行：

```text
PYTHONPATH=src;runtime/src
python -m pytest -q tests/test_middle_block_metadata.py --tb=short -rs
```

结果：**15 skipped，0.14 秒**，原因均为本地缺真实 CPU TileLang；不是 15 项通过。

主 session 的固定 TVM 环境记录 `s0b-contracts-r3.xml`：**32/32 passed，7.40 秒**。据其反馈，r1 暴露 annotations 被 visitor 跳过及 IfThenElse 测试缺少 None，r2 暴露错误 container 命名空间；当前实现已分别以显式 annotations 查询、合法测试构造和 Mapping/Sequence 接口修复。当前审阅的代码与这些修订一致。

## 范围与后续

两项 NSA 的 `s0b-nsa-r1` 正式入口当时仍运行中，不提前计 complete。capture 准入成功后仍必须进行真实执行 body 的语义/输入/数据证明，声明读取被排除不代表 body 中相同 load 不需要输入。

本次只写审阅记录，未编辑产品/测试，未启动 lowering/GPU/NCU/CUPTI，未提交或推送。
