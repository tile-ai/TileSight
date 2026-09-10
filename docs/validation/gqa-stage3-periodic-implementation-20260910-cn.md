# GQA 第 3 步：周期与有限边界实现记录

状态：独立 CODE PASS。仅完成结构接入，不宣称已经得到正式 H200 预测时间。

## 输入与产物

固定测例沿用主计划：TileOps `7435f7411ec797075a9f08c3b6d08f41feb01071`，
B1/Hq16/Hkv4/D64/FP16，Sq=Sk=8192，noncausal、softcap=0、无 RoPE。
TileSight 固定 `48e4158459bee5df830ae4ab7dda541edaa3dc4d`。

输入来自 183 的 Python/TIR 捕获；本阶段在本地 CPU 分析，不编译或执行 kernel。

- 输入：`artifacts/gqa-dense-ws-20260910/stage2-final-work/bundle.json`。
- 同步关系：`artifacts/gqa-dense-ws-20260910/stage2-sync-final/synchronization.json`。
- 最终产物：`artifacts/gqa-dense-ws-20260910/stage3-final-projection/`。
- 独立重建：`artifacts/gqa-dense-ws-20260910/stage3-review-reproduction/`。

两组产物中的 projection、coverage、data、periodic、synthetic、summary 六份 JSON
由独立审阅者按完整对象比较，全部一致。

## 结果

| 项目 | 结果 |
|---|---|
| 有限实例/边 | 4255 / 5418 |
| 实际访问实例/读取版本 | 3734 / 2564，全部有来源且冲突有序 |
| 源 phase 归属 | 108 个已有实例、4 个入口操作、42 个零轮体、2 个恒假分支、16 个待核验零工作量的元数据项 |
| 周期 | 两个逻辑迭代组成一周期，132 节点 / 168 边 |
| 周期边 | 159 条 distance=0、9 条 distance=1；112 条 start、56 条 done |
| 完整窗口检验 | 第 2～31 个内部窗口全部平移一致 |
| 非模板首尾实例 | 83 个，保留在有限图，不套用稳态模板 |
| TMA/WGMMA | 130 / 256，保持前阶段计数 |

周期坐标由 `buffer:0009` 的 ready 交接证明，producer `axis:0012` 与两个 consumer
`axis:0038`、`axis:0114` 的偏移均为 0；不是因为三个循环值看起来一样。

普通和异步操作只拥有一份工作量，映射为同一 backend phase 的 start/done。
named sync 的 entry 和 release 保留两个零工作节点，防止把自己的到达和等待收缩成自环。

数据版本检查不用旧 521 条静态边与同步边取并集。它检查实际实例的全部操作读写，
并为旧关系保留去向说明。对共享和 fragment 地址，先证明实际索引像是连续矩形；
不把首线程或稀疏访问的包围盒当成整个操作。局部覆盖保留旧初始化与新切片写来源。
非矩形、超出有限枚举范围和需要逐线程 private-storage 版本分析的情况明确未解析。

## 官方接口验证

真实结构使用每个工作实例 1 ns、无资源占用的合成 Timing，仅作接口测试：
组合周期 II 约 20 ns，完整有限图约 654 ns。它们不是 H200 结果，不能用于和 CUPTI 比较。

资源顺序另有小型合同测试：边界重叠、完成锚点、iteration_offset、有限裁剪重连、
矛盾顺序拒绝。有限计算调用官方 `_finite_periodic_boundary(..., iterations=1)`；
内部 II 来自折叠图，二者没有混淆。未复制官方性能算法。

## 验证和独立审阅

- 既有合同进程：120 passed、5 dependency skips、2 subtests passed。
- 独立正式 checkout 进程：新增 17 项加旧的 2 项官方成本绑定测试，19 passed。
- 审阅者独立执行同步和本阶段四个文件：28 passed。
- 本阶段九个新增/检查文件 Ruff 通过。

曾把所有测试与正式 checkout 混在一个进程：旧测试先导入旧 TileSight 路径，正式 loader
正确拒绝 foreign import，出现 2 failures/3 errors。分成上述两个独立进程后通过；
没有放宽产品 loader，也没有把报错结果记为成功。

本阶段新增模块尚未接入旧正式路由，因此不重复五例数值重算；前阶段冻结结果仍然保留。
第 4 步改变正式入口后必须重跑这五例。

审阅结论：[独立代码审阅](gqa-stage3-periodic-code-review-20260910-cn.md)。
第 4 步仍须核验 16 项零 Timing、接入官方真实成本、grid 与正式入口，不得把本记录当作全目标完成。
