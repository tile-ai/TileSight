# Sum 的实际资源驻留限制：183 NCU 检查

2026-09-11，用户在终端通过 sudo 启动独立采集。没有改 kernel、adapter、TileSight、锁频或驱动配置。

## 结论

两组 Sum 的 NCU launch 资源预算均为最多 **6 CTA/SM**，不是先前源层简化计算的 7，也不是硬件统一限制为 4。
这是实际编译/launch 配置下的理论驻留上限；不表示整个运行期间始终驻留 6 个完整 CTA。

| 项目 | 8192×8192 | 16384×8192 |
|---|---:|---:|
| CTA 数 | 4096 | 8192 |
| threads/CTA | 128 | 128 |
| 寄存器/thread（使用 / 分配） | 76 / 80 | 76 / 80 |
| 寄存器限制 CTA/SM | 6 | 6 |
| shared-memory 限制 CTA/SM | 6 | 6 |
| warp 容量限制 CTA/SM | 16 | 16 |
| barrier 限制 CTA/SM | 21 | 21 |
| block 架构上限 | 32 | 32 |
| 理论 warp occupancy | 37.5% | 37.5% |
| 实测平均 active warp occupancy | 34.899434% | 35.093895% |
| 平均 active warps/SM | 22.335638 | 22.460093 |
| NCU 单次 kernel 时间 | 37.728 µs | 68.608 µs |

NCU shared-memory 配置为 233472 B（228 KiB）；每 CTA dynamic=32768 B，driver=1024 B，总分配33792 B（33 KiB）。
因此按 shared-memory 预算计算 `floor(228/33)=6`。先前代码只算 `floor(228/32)=7`，漏掉固定 driver 保留量。
寄存器按每线程分配80、每CTA128线程也允许6个CTA，但此信息只用于本次诊断，不引入源层模型输入。

4 CTA×4 warp=16 warp，即25% occupancy。两次观测平均 active warp 数均超过16，说明该运行不是一直被限制在4 CTA/SM。
但本次没有控制驻留数做性能对照，不能证明4→6带来多少延迟隐藏收益，也不能据此解释TileSight为何将构造性跨CTA调度限制为4。

## 条件与身份

- GPU 0：GPU-a4b256c9-c56a-0ef5-19fa-482196cc3274，183 H200。
- 前后设备检查 SM1500 / memory3201 MHz；`--clock-control none --cache-control none`，不刷L2。
- TileOps冻结95ba6cae，FP16，沿末轴求sum，block_m=2、threads=128；同地址预热5次。
- NCU 2026.1.1，LaunchStats与Occupancy，每组目标kernel采集1次、1 pass，不使用CUDA event。
- 复用driver会发出20次调用，NCU launch-count=1仅采集第一条目标main_kernel；不能把这次单条计时当三轮CUPTI汇总的替代。
- 两组正确性通过，primfunc摘要与9月9日原测例严格相同。
- 8192 TIR：ac1a78e6b3214495963e91f6a88cd4b129a546923132e70ed991a0478f672eac。
- 16384 TIR：244f7058b419efcd0b10d5dd3db34986c053c52a74d39f699955dcf2fad82c88。

原始结果：183 `/home/ang.gao/gqa-fa3-ncu-183-20260911-rOsF14/sum-occupancy-20260911-113727/`。
本地副本：主工作目录 `tilesight-for-tilelang-ir-python/artifacts/sum-ncu-183-20260911/`，包含summary、CSV、ncu-rep、driver JSON和日志。
summary.json保存实际命令、输入身份、报告哈希及前后环境信息，状态complete。

## 对实验分支的意义

源层容量估计应纳入公开的硬件保留量，并显式记录SMEM carveout假设；这不需要读寄存器或指令。
NCU确认源层当前的7存在已知预算遗漏，但不能用实测6直接填入所有kernel，也不能把TileSight调度器4的限制当硬件规则。
本记录未修改正式occupancy估算或CTA组合实现。
