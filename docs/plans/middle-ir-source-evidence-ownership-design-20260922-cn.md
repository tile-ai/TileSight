# S0d：原生编译输入与只读源证据分离

2026-09-22，主会话，待独立审阅。修复 S0c 在公开 GEMM 上的回归。

固定安装版实验：JSON 重建后 Layout 的 canonical placeholder 身份丢失，LayoutInference
比较失败；ffi.DeepCopy 连全局 Op 也复制，tl.region 身份匹配失败；s_tir.renew_defs
未重映射 TileLang 注解中的 buffer，报告 a_smem 不在 block。不能用这三种方式复制编译输入。

## 合同

- 一次官方 lowering 消费调用者提供的原生 PrimFunc/IRModule，保留 Op、Layout 等身份。
  与原 TileLang 调用一样，该过程可能修改输入对象；不再承诺调用者对象不变。
- lowering 前保存 source JSON，并建立独立的 source evidence 对象。它只供存档、来源查询
  和一致性校验，不是可重新编译的等价对象。捕获结果的 source_module/source_prim_func
  指向这份证据，不再指向调用者原始对象。返回前 source JSON 必须仍逐字相等。
- 原始编译对象不作为事后源证据，不拿编译后快照覆盖编译前快照。不降低 verify：
  source artifact、源模块、源函数仍相互校验；middle/host/device 与对应快照全部保持。
- JSON clone 只限证据使用，绝不再交给 lowering。一个 source、一次 lowering、一个 middle
  checkpoint，optional late failure 的行为不变。不新增 source 高层模型 fallback。
- 这是进程内对象所有权澄清，不改变持久化 capture schema 的 source JSON 字段含义。
  API docstring 明确输入可能被上游改变，需再次编译时应从 builder 重新取得原生输入。

## 验证

人工受控上游修改输入后，捕获的 source evidence 仍保持原快照；公开函数不再承诺同一对象身份。
成功、late failure 两条路径都检查 verify，改动证据仍必须被拒绝。
带自定义 Layout 的真实公开 GEMM 与 NSA selected 必须成功；四 examples 保持原预测值。
原捕获/设备归属/快照负例合同测试不退回。独立代码审阅后才能恢复 S0 类通过结论。
