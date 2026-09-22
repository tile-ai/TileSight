# S0b：外层 SBlock 的声明性读写范围

2026-09-22，主session实施，待独立审阅。

两项NSA在capture时被拒绝 `MIDDLE_OUTSIDE_EXECUTION_UNSUPPORTED: call/load in outer SBlock`。
重新运行官方CPU lowering并检查保留的middle IR：触发的是根SBlock的 `reads` 声明里的
BufferRegion范围，例如 `offsets[token_indices[i_c,0]]`，不是launch外真的执行这些load。
执行体内仍有对应实际读取，必须继续正常提取，输入数据需求不能被此修复绕过。

当前 `middle_launch_path()` 复用OccurrenceIndex直接引用表，对SBlock的所有表达式字段
一视同仁检查。SBlock.reads/writes是TVM编译器的访问区域摘要，不是host执行语句。

## 最小方案

只在外层SBlock的“是否存在执行性表达式”检查中排除声明性的reads/writes字段。
采用同类SBlock的只读metadata探针：保留iter_vars、alloc_buffers、match_buffers、annotations，
reads/writes置空、body替换为Evaluate(0)、init置None；通过原OccurrenceIndex/typed visitor
检查剩余字段。原IR不修改，返回的launch path不变，原body/init语句仍由原statement清单逐项检查。
不做“减去在reads中出现过的expression ID”：同一对象若也用于真实Bind/shape等位置，仍拒绝。

仅改变capture对声明字段的分类，不删semantic事实、不忽略执行body的BufferLoad或call、
不放行launch外循环/分支/副作用、动态分配量或多个launch，不改变归属和成本。

## 验证

外层SBlock reads/writes包含BufferLoad范围但执行体仅有一个合法device scope：准入。
相同BufferLoad对象用于外层Bind或allocation shape：仍拒绝。
外层init带call：仍拒绝；多个device scope、外层If/For现有反例保持拒绝。
原capture/occurrence/语义覆盖测试及两个NSA原例正式profile，后续输入/语义失败不算成功。
实施后独立代码审阅。
