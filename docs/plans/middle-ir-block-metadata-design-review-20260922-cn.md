# S0b SBlock 声明性范围：独立设计审阅

日期：2026-09-22。审阅者：独立 session `/root/identity_test_fixture`。

结论：**限定 DESIGN PASS，可实施 metadata 探针。** 已完整阅读 [方案](middle-ir-block-metadata-design-20260922-cn.md)，核对 `capture_selection.middle_launch_path`、`OccurrenceIndex` 的直接引用与 statement 遍历方式。

## 根因与边界

当前外层 wrapper 检查对 SBlock 直接引用的表达式递归查 Call/BufferLoad，没有区分 reads/writes 声明字段。因此声明性 BufferRegion 中的索引 load 可以被误作 launch 外执行。只排除这两个声明字段是合理分类修复，不能据此忽略执行体中相同 load。

批准保持原 IR 不变、仅重建临时 SBlock metadata 探针：reads/writes 为空，body 为 Evaluate(0)，init 为 None，其余字段保持。探针只替换当前 SBlock 的表达式检查，不替换原 OccurrenceIndex 的 statement 清单、launch roots、路径或后续语义提取。

## 必须保留的三项区别

1. **body/init 是执行结构。** 它们不在 metadata 探针中检查，但仍在原 statement 清单逐项检查。init 有 call 或额外 launch 不得因探针 init=None 而遗漏；外层 For/If/While 原限制保留。
2. **其它元数据可能决定真实执行。** iter_vars、alloc_buffers、match_buffers、annotations 继续检查。重建时保留这些字段并不自动证明默认 visitor 实际访问了其中全部表达式：实施必须用带 BufferLoad 的 allocation shape 反例核查；若固定 visitor 不遍历某字段，应仅显式补该保留字段的表达式根查询，不能把它当成安全常量。
3. **同一个表达式对象可有不同用途。** 不从全局表达式集合扣除 reads/writes 中出现的 ID。OccurrenceIndex 对重复引用仍保留使用边，因此外层 Bind/shape 真实使用相同对象时必须继续拒绝。原 body 中使用则继续进入普通语义和数据依赖分析。

没有必要修改通用 OccurrenceIndex 的节点共享模型，也不要求重新分类所有 TVM 元数据。首版只处理 SBlock reads/writes；不放宽无关 wrapper、多个 launch、动态执行或来源归属。

## 验证口径

原方案中的 reads/writes 声明正例、共享 BufferLoad 用于 Bind/alloc 的负例、init call、外层控制和多个 launch 足够。加上原 body 使用同一节点仍保留真实 use 的断言，可明确证明不是全局删除数据依赖。

两个 NSA 原输入应走正式入口记录下一状态；仅 capture 成功不算端到端 complete，也不说明动态输入问题已经解决。实现后独立代码审阅需确认 metadata 探针实际字段遍历及上述负例。

本次仅设计审阅及文档记录，未改产品，未执行 lowering/GPU 测试，未提交或推送。

### 固定 visitor 动态分配探针补证

主 session 在固定 TileLang CPU 环境只读构造 `alloc_buffers=[decl_buffer(shape=(BufferLoad(input,[0]),))]`，确认原 OccurrenceIndex 实际保留对应 BufferLoad 表达式；reads BufferRegion 也保留该节点。因此当前固定版本可用 metadata 探针保留动态 allocation 检查，无需先扩通用 visitor。正式实现仍应固定此负例，并核 match_buffers、annotations、iter_vars。此结果为主 session 探针证据，非本独立 session 重跑。
