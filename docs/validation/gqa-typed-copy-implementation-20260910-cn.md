# GQA 类型转换成本修正：实现与结果

状态：已实施，独立代码审阅CODE PASS。2026-09-10。
审阅范围与结论见 [独立审阅记录](gqa-typed-copy-code-review-20260910-cn.md)。

## 修正内容

对已证明为 typed copy、且读写元素数相等的不同存储类型复制，补计数值转换。
不新增 phase、不改变图依赖、不把 memory 操作按名称猜成 copy。
`tl.work.copy_conversion` 是唯一记录，保存存储类型、基础元素数、执行次数和两个访问事实ID。
外层执行计数只在 Work 投影中乘一次；后端不再重复乘。

转换的语义 FLOPs 为0，CUDA issue 工作量为元素数。官方 TileSight 的通用 CUDA 吞吐表
负责计算服务时间；这不是单独测得的 dtype-pair 转换延迟，证据明确标为通用近似、低置信度。
存储类型保持原值；如需用 int32 吞吐表示 int8 转换，只改变 issue 类型并记录映射。

原有访存投影仍单独负责字节和 memory service。fragment→fragment 没有额外 SMEM 搬运；
fragment→shared 同时具有 CUDA 转换和 SMEM 写入，分别只有一个资源 owner。
两者按现有官方 full-resource-overlap-max 规则组合；本次不引入新的串行常数。

## 三组真实文件入口结果

固定版本、输入和设备条件见 [CUPTI报告](gqa-dense-ws-model-cupti-20260910-cn.md)。
模型仍只用 Python/get_tir；计时复用已核对身份的 CUPTI，不执行新的 kernel 计时。

| Sq=Sk / 配置 | 旧II µs | 新II µs | 旧有限CTA µs | 新有限CTA µs | kernel预测 µs（未变） | CUPTI µs |
|---|---:|---:|---:|---:|---:|---:|
|8192/noncausal|0.940563|0.964876|61.220502|62.837330|339.491146|731.6105|
|16384/noncausal|0.940563|0.964876|121.318809|124.491684|1357.964583|2868.38|
|8192/softcap50|1.599237|1.623550|103.539296|105.131819|603.448555|1031.273|

三例均只改变6个含转换的静态 phase 的 compute 成本；显式 finite/periodic 图结构未变。
8192元素的 FP32→FP16 复制新增 CUDA service 24.313244ns；4096元素的输出复制新增12.156622ns。
后一 phase 同时保留44.100076ns SMEM service，合成 completion 仍由 SMEM 决定。

这里的 kernel 预测仍低估53.60%、52.66%、41.49%。**本次修复了漏计，但没有解决总时间低估。**
不能将模型II视为实测II，也不能将搜索到的一项候选解释为全局最优。

## 旧路径回归的实际变化

五例冻结回归中四例完整 periodic/native JSON 保持不变。
旧 `GQAPrefillDenseFwdKernel` 的 periodic JSON不变，native时间由563.404612µs增至575.852993µs。
原严格相等检查因此返回失败，未修改冻结预期来“通过”。

差异仅涉及两个复制 phase：循环内新增12.156622ns转换，循环128次；输出复制增加同样CUDA service，
但被原有286.069841ns memory completion覆盖。故总差值为
`12.156622ns × 128 × 8 waves = 12.448381µs`，与实际输出差一致。
这是同一语义修正在旧路径的预期影响，不是 kernel 特例。

## 验证与证据位置

- `tests/test_typed_copy_conversion.py`：19项用例，含不同rank等元素、执行/已提取周期轴、零次数、
  同类型、未知域、显式TMA拒绝、generic memory拒绝、storage/issue分离、JSON往返和低置信度。
- 最终相关Work/binding/数量上下文/同步/周期/正式入口测试：74 passed。新文件及两个成本合同文件Ruff通过。
- `artifacts/gqa-typed-copy-20260910/summary.json`：三例逐phase前后变化、官方binding、组合Timing和身份摘要。
- 同目录 `result-*`：三组真实文件入口结果；`regression/`：五例冻结重算。
- `tools/summarize_gqa_typed_copy_correction.py`：重新核对图结构、输入身份及只有转换compute发生变化。
- fresh capture存在stable_id变化；除stable_id及其facts digest外原始bundle内容一致。
  比较器保留来源digest并逐字段核对显式图结构，不将摘要不同误报为拓扑变化。稳定身份问题暂不在本次修改。
- 三组重算先于独立代码审阅的两个边界修正；最终补跑8192正式文件入口，完整results与operation_cost
  同修正前重算逐对象一致。两个边界修正分别由generic memory及FP32→int8反例验证，三组GQA均为FP32→FP16 typed copy。
  最终源码归档与当前167个生产Python文件及1个入口工具逐字节一致；不宣称三组都重新跑过最终源码。
- 便携证据：`docs/manifests/gqa-typed-copy-correction-20260910.tar.gz`，
  SHA256 `beb2fe99b7d6cdd14b69fa5a9b49d5edde0dc0b85937feb0fd1752517c81ddf9`。
  内含三例、最终8192确认、五例回归、逐phase摘要及两版源码归档。

## 剩余问题及处理方向

1. 当前多CTA组合是 TileSight `resource_bound`。它用资源总服务下界组合完整grid，
   不构造多个CTA之间的依赖可行时间表，因此单CTA的新增依赖成本可能被吞掉。
   下一项候选方案是保留现有下界，同时另接官方 constructive resident scheduling。
   必须先确定外部DDR/L2资源的scope/上下文和有限边界合同，不能只替换policy字符串。
2. 源层线程/shared容量推得2 CTA/SM，不等价于实际寄存器限制后的占用率。
   本轮不使用编译产物修正，不把请求寄存器上限当成已证明的实际分配。
3. 官方microbenchmark配置与1500MHz测量时钟不同，且通用 CUDA 近似不是逐类型转换测量。
   当前需求是消费官方成本，故保留差异，不另建校准或经验倍率。
4. 单CTA候选可行，不证明整块GPU能实现资源下界；已有resident诊断只是一种构造的候选，
   也不能拿它宣称真实执行时间。实验保留在 `tools/probe_gqa_resident_schedule.py`，不进入自动路由。

本阶段审阅完成后按主计划启动全仓8K+扫描：先统计全部成功/失败和误差，再按共同原因设计修改。
不以必须逼近三组CUPTI为理由无限延长单例修补。
