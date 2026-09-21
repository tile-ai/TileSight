# Stage A 首个来源标记实验

日期：2026-09-21。依据：[v0.2 方案](../plans/middle-ir-compiled-sync-plan-20260921-cn.md)
及[独立设计审阅](../plans/middle-ir-compiled-sync-design-review-20260921-cn.md)。

状态：**Stage A 未通过，不进入 B/C 产品接线。**
本轮只新增实验工具与记录，没有修改语义、同步、成本或正式入口实现。

## 方法

工具 `tools/probe_middle_ir_origins.py` 对同一 BMM 测例做两次 fresh builder + 官方 lowering：

- original：不插标记；
- marked：在 LowerTileOp 前，为 Evaluate / BufferStore / For / IfThenElse 加自有 AttrStmt 来源标记。

记录真实 IR 对象与打印文件。比较时只剥除本工具的 AttrStmt，
使用 TVM structural_equal(`map_free_vars=True`)，不删布局、同步或其他字段。
此选项也允许自由变量映射，比计划限定的绑定变量 alpha-renaming 更宽；
本次返回 true 的项只是初步比较，不能作为完整透明性证明。
中间 IR 没有经 JSON 恢复后再参与 lowering；保留 live IR 对象供比较。
这只是首个透明性探针，尚未实现逐同步关联、坐标关系证明或完整 Stage A 验收器。

## 结果

测例：`bmm-f16-b2-8192`，使用原始参数、配置和 `sm_90a` target。
脚本记录实际加载的 TileLang / TVM 库路径及 SHA256，不只记录版本字符串。

| 检查 | r2 结果 |
|---|---|
| fresh source、有效配置相同 | 是 |
| 两组官方 lowering 成功 | 是 |
| 插入 / 最终保留的 origin 数 | 20 / 20 |
| 剥标记后 final host/device IR 结构相同 | 是 |
| ThreadSync 前及两次 pass 后结构相同 | 是 |
| LowerTileOp 前比较 | 不通过，首处位于 `layout_map[a_smem]` |
| LowerTileOp 后比较 | 不通过，首处位于 `layout_map[c_local]` |
| 模型接线 / latency 计算 / GPU 执行 | 未进行 |

打印文本未展示出 LowerTileOp 前的差异，但默认打印省略了布局 metadata；
不能用文本相同推翻结构比较结果。

由于首个不等已发生在标记插入前，不能直接将它认定为标记改变编译语义。
仍须区分：布局对象相等性规则、live 对象后续变化，或两组 lowering 的实际差异。
目前只定位到布局 metadata，尚未查清根因，更没有放宽比较或宣布透明性通过。

独立 session 已复核停止判断，见[设计审阅中的探针复核](../plans/middle-ir-compiled-sync-design-review-20260921-cn.md)。
另两项验收器缺口：当前自由变量映射过宽；当前只比较实际捕获到的 label，
尚未实现固定必需检查点与 pass 序列的完整性校验。后续正式验收必须补齐，
不能因最终 device IR 初步相等就宣布 A 通过。它们不影响本次失败并停止的结论。

r1 的分类过于笼统，写为 `marker_changes_ir`；r2 增加完整 structural mismatch 诊断，
将插标记前就不等单列为 `pre_insertion_comparison_unresolved`。
保留两份结果，不覆盖 r1，不把 r2 说成新模型版本。

耗时：r1 总计约 6.00 秒，r2 约 7.29 秒；
r2 原 lowering 约 2.42 秒，标记组约 1.57 秒，其余为身份采集、比较和文件写出等。
不是 kernel 运行时间，也不据两次顺序运行判断编译加速。

## 停止点及下一步

仍保留已批准的比较标准。在比较失败原因明确之前：

- 不回填 barrier、不改 copy 协议、不产生新成本；
- 不继续扩大代表测例或运行全仓；
- 不通过忽略 `layout_map` 或改用打印文本比较使实验通过。

下一步应先核对布局类型的比较合同及保存检查点的方法。
如果需要改变比较或标记机制，补充方案并审阅；不能让 A 的未通过自动许可 B/C。

## 证据

183 根目录 `/home/ang.gao/gemm-lowering-inspect-20260921-JCqml0/` 下：

- `origin-probe-bmm-r1/`、`origin-probe-bmm-r2/`：case/probe 摘要、库身份、pass 序列、配置、origin 表、检查点 IR 和结果。
- 同名 `.log`：日志。

本地仓库旁 `gemm-lowering-inspection-20260921/` 保存同名目录和
`origin-probe-bmm-r1.json` / `origin-probe-bmm-r2.json` 汇总。
本实验没有对 layout JSON 往返问题作修复声明，也没有新增端到端通过数。
