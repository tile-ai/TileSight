# S0c 源快照隔离回归：独立修正方案评估

日期：2026-09-22。审阅者：独立 session `/root/identity_test_fixture`。

状态：**原 JSON 编译工作副本方案暂停批准。替代方案待固定编译器复制接口的证据，不授权实施。**

## 回归及机制

主会话报告 `s4b-public-r1` GEMM 在官方 LayoutInference 失败：JSON 工作副本的 Layout output_shape 含 `_i/_j`，不同于原生常量形状 `(3,1,16,512)`。此前隔离测试的 JSON 相同和对象不 same_as 不足以证明自定义对象语义等价；此前 CODE PASS 已撤回，四 examples 集成验收尚未通过。

独立读取本地上游源码 `tilelang-progressive-origin-20260921`，commit `2d63708c8ad57196051c4636a1167c5453c73a48`，`src/layout/layout.cc`：

- `getPlaceholder` 持有进程内静态 Var 表，`InputPlaceholder` 返回 canonical Var。
- Layout 构造器将输入 Var 替换为这些单例，`GetVarMap`/`UpdateAnalyzer` 又用同一单例绑定范围，`OutputShape` 依赖该绑定。
- JSON 重建表达式中的同名 Var 不保证恢复这些单例身份。这与报错机制一致；须由主会话在固定安装版本核对，而非把该本地 checkout 冒充实际加载库。
- 上游 `LayoutNode::IsEqual` 本身还比较 OutputShape 和应用共同变量后的 Forward，而不只比较 AST，进一步说明 JSON/通用 structural_equal 不是充分验收。

## 方案 A：原生工作副本（优先，但有条件）

必须确认官方复制接口的具体语义：脱离普通可变源 Var/String，同时保留 Layout/Fragment 的 canonical placeholder 关系及其它自定义状态。IRModule 外壳 shallow copy 或 CopyOnWrite 名称本身不能证明递归隔离；把每个节点全部 DeepCopy 也可能复制 canonical placeholder，重现同一错误。

最小批准证据为：真实 GEMM 的 Layout output_shape、Forward/Fragment 映射在副本中不变；NSA selected 的源命名不被 lowering 改写；成功和 late failure 下源对象与源 artifact 一致。保留原 module 属性、函数和 capture verify，不手工按 `_i/_j` 名称修 Var，不引入 kernel 特例。

## 方案 B：原生对象 lowering，源文本独立取证

若没有可靠复制接口，可以让官方 lowering 使用原生输入，以 pre-lowering 序列化文本作为不可变源证据。但这必须明确更改对象所有权和公开合同，不能伪装成旧隔离保证：

- source artifact 的职责是冻结取证，不宣称经 load_json 重建后仍可作为编译输入。
- 公开 source_module/source_prim_func 如果仍指向被编译器修改的 live 对象，必须明确其是工作对象及 before/after 关系；不能使用 lowering 后新 snapshot 冒充原始 source artifact。
- `verify` 应按明确区分的对象/证据校验，不以 structural_equal 跳过旧字节差异，也不直接删除 source 的完整性检查。若更改字段含义，须版本化并迁移对应测试/消费者。
- 调用者的原 PrimFunc 可能变化，必须明确披露。若仍要求 API 不修改调用者对象，则此方案不满足要求，不能仅改报告蒙混通过。

当前产品内 source 字段的直接消费者搜索集中在 capture.py，但这不自动保证外部调用者不依赖原合同。方案 B 需要单独的最小接口设计，而非直接交换 source/working 字段。

## 验收边界

无论选哪条路线，最终必须实跑四公开 examples，GEMM 不再 LayoutInference 失败，NSA selected 源证据问题保持关闭；旧 mutation、checkpoint、late failure 检查不退化。其它 S4b/扫描成功不替代这一验收。

本次只读审阅及修改审阅文档，没有修改产品，没有新采 GPU/NCU/CUPTI。
