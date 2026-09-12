# BitwiseNot bool 路径：只读诊断

> 后续更新：已完成 101 上 bool/uint8 BitwiseNot 和两种 ReLU 配置的 NCU 采集，见 [LU 激活函数排查](lu-activation-diagnosis-20260912-cn.md)。下文保留采集前的原始判断；“未新增计时”指当时状态。NCU 已确认 direct 路径的实际 DDR 吞吐偏低，但尚不能认定为 bool lowering 性能 bug。

本次只检查已有101全仓结果、原始TIR和固定版本源码，未修改实现，未新增计时。TileOps revision=`7435f7411ec797075a9f08c3b6d08f41feb01071`，TileSight=`48e4158459bee5df830ae4ab7dda541edaa3dc4d`。101未锁频。

## 现有对比

均为67108864个元素，时间单位µs。

| kernel / dtype | 真实策略 | 模型 | 101 CUPTI | 误差 | 三次稳定观察 |
|---|---|---:|---:|---:|---|
| BitwiseNot / bool | direct | 35.508 | 186.558 | −80.97% | 是 |
| BitwiseNot / uint8 | register_copy | 35.616 | 34.352 | +3.68% | 否，仅参考观察 |
| BitwiseNot / int8 | register_copy | 35.616 | 34.416 | +3.49% | 否，仅参考观察 |
| BitwiseNot / int32 | register_copy | 142.036 | 131.343 | +8.14% | 是 |
| BitwiseNot / int64 | register_copy | 284.070 | 262.911 | +8.05% | 是 |
| LogicalNot / uint8→bool | direct | 35.508 | 186.640 | −80.97% | 是 |
| LogicalNot / int8→bool | direct | 35.508 | 186.703 | −80.98% | 是 |

“稳定”沿用全仓工具的三次观察规则，不代表锁频精度认证。uint8/int8 BitwiseNot 数字不能作为严格精度通过结论。

## 已确认的区别

TileOps `_policy.py::choose_unary_strategy` 将 bool 输入强制为 direct；窄整数输入、bool输出也选择direct。源码给出的理由是向量 bool 类型的 lowering 限制。`BitwiseNotFwdKernel.op_func` 对bool执行 `x == False`，对uint8执行 `x XOR 255`。

真实TIR：

- bool：grid=262144，256 threads，`T.Parallel(256)`，每线程一个元素，直接全局load/compare/store。
- uint8：grid=32768，128 threads，每CTA2048元素；global→fragment copy，`T.Parallel(128,16)` 计算，再fragment→global copy。

bool配置字典虽然含 `num_per_thread=4`，但 direct builder 只消费 threads，IR明确每CTA256元素。不能按这个未被使用的参数再乘4。

两者元素均按1 byte存储；各读64 MiB、写64 MiB，合计128 MiB。bool没有被误算成1 bit，未发现元素或字节数漏计。bool每CTA工作为256次比较、256-byte读和256-byte写；model中的cuda service=1.214 ns，DDR service=17.879 ns。

## 当前时间模型在哪里抹平了差异

bool的实际模型组合：262144 CTA，估计8 CTA/SM，132 SM，249 waves。每CTA completion=17.879 ns；resident_group=143.035 ns。最终35.508 µs基本等于128 MiB除以3.78 TB/s有效带宽。

uint8虽有不同phase和不同grid，最终也基本按同样总字节数/带宽得到35.616 µs。`memory_costs.py::_phase_memory_timing` 向官方 `make_op_group` 提交DDR/L2/L1.5/SMEM字节数，没有提交每条访存指令的向量宽度或固定CTA成本。

因此已经确认：dtype触发了不同kernel策略；我们的IR抓取保留了不同grid/循环/phase，但本次访存成本输入和resource-bound组合不能充分体现这种区别。不能据此说bool比较本身慢5倍，或说是工作量少算5倍。

bool实测对应约0.719 TB/s的有效payload带宽，远低于模型假设。尚未独立区分访存请求/指令吞吐、CTA调度成本、实际驻留或其他实现因素各自的贡献。连续地址的标量访问仍可能合并，不能把direct直接等同于“不合并访存”。

## 建议下一步（未实施）

若继续定位，使用相同dtype、元素数和正确性条件，显式改变每CTA工作量与访问组织，区分dtype和策略的影响；不要用 `bool × 某系数` 修改成本。优先判断现有官方TileSight接口能否消费IR中已有的线程/工作分配与访问组织信息，再决定是否存在adapter的信息丢失。模型理想化与实际实现达不到峰值之间的部分另行说明。

原始证据：`../tilesight-scan-101-20260911/bitwise-diagnosis/` 中 bool case `4af73a4ad5fa14d8`、uint8 case `5cb9d921b44da989` 的 `.tir.txt` / `.profile.json`；完整分类对比来自 `reports/tileops-three-way-20260912/released/ledger.csv`。原扫描产物未改。
