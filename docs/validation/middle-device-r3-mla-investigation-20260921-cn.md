# R3 MLA：同步与数据版本分开调查

2026-09-21。只读调查，无产品修改。使用 R1 重建的 `attention-mla-decode-split1-k8192/bundle.json.gz`，没有使用旧损坏 occurrence 图。

静态依赖层仍有 buffer:0008 的 action:0001/action:0045 写写顺序未定，以及多项零距离访问环。源码将最终输出 O_shared_r 与初始 Q_shared_r 复用为同一存储，不能仅凭不同变量名视为不同 buffer，也不能按两个 actor 的词法顺序补边。

进一步直接调用既有有限同步解释与数据版本证明，仅检查 CTA 坐标0，未调用 TileSight cost 或 native：

- 1000 事件预算不足，所得不完整结果不能当作源协议错误。
- 20000 事件预算：同步解释完整，3个线程角色、8207个同步动作，未定项0；首次独立检查8.40秒，联合检查8.98秒。
- 接着现有 phase 实例投影得到9359个实例、307848条边，累计33.29秒。
- 数据版本证明仍 incomplete，累计67.06秒（进程90秒上限内）：存在 `unordered_write_frontier`、`correlated_multidimensional_access_image`、`read_version_unresolved` 以及访问0092/0125的未定冲突。

结论：不是简单“没有识别 barrier”。已有同步解释能完成，但并不代表共享访问版本及别名生命周期也已证明。不得绕过 Work/assessment 阻断直接宣布完整，也不能把上述未定项直接说成 GPU 真实竞争。

其中唯一列出的 `unordered_access_conflict` 是 `sum_exp_shared`（buffer:0021）：operation:0034 / region:0078 的 access:0092 写，与 operation:0044 / region:0114 的 access:0125 读。两者位于不同计算线程组的收尾阶段。源码尚需核清发布该值的同步是否完整，不能为了输出 latency 自动补一条完成边。几何未定例 access:0136 则来自 K_pe 的逐元素 global 读取，属于另一类范围投影问题，应与收尾同步区分。

下一步需分别核对相关访问几何及输出复用前后的完成关系；形成明确的有限访问/版本方案后再实施。本记录不批准扩展到 device 层任意同步关联。诊断脚本在独立 copy-origin checkout 的 `tools/probe_saved_mla_dependencies.py`，只读保存事实。
