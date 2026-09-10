# 非方形 GEMM 预测偏慢：cache 遍历方向诊断

## 结论

后续状态：本文保留修复前的诊断记录。正式坐标映射修复及 Attention/GQA 对比见
[修复与验证报告](cache-axis-fix-attention-cupti-20260909-cn.md)。

已定位模型内部差异的直接来源：**cache 输入的遍历方向使非方形 GEMM 的 A tile 被预测为
几乎每次都从 DDR 读取**。不是多算矩阵乘、K-loop 或 grid，也不是 tensor 吞吐不同。

同时发现 adapter 的明确不一致：无显式 swizzle 时报告“row-major”，但提交的是
`PanelTraversal(row_panel=1, raster_axis="legacy")`，在逻辑 `(M,N)` 网格上实际沿 M 优先。
冻结 IR 中 `blockIdx.x` 对应 N，`blockIdx.y` 对应 M。若采用 x 优先的默认网格线性化假设，
转换到 `(M,N)` 后应是 N 优先，不能直接用 panel=1 代替。

只在诊断实验中把遍历换成 N 优先、其余官方模型/DAG 不变，非方形预测为 2.417245 ms，
CUPTI 为 2.414159 ms，误差 +0.128%。生产代码尚未修改，也没有将这个实验数值替换进正式报告。

这强烈支持遍历假设是本 case 的主要问题，但不证明实际 GPU 使用严格 x 优先调度。
IR 可以证明坐标映射，不能证明所有 CTA 的实际 admission/SM 分配次序。

## 同量对照

| 内容 | 方形 | 非方形 |
| --- | ---: | ---: |
| M×N×K | 8192×8192×8192 | 16384×4096×8192 |
| tile | 128×128×64 | 128×128×64 |
| tensor FLOPs | 1,099,511,627,776 | 1,099,511,627,776 |
| CTA 数 / K 循环次数 | 4096 / 128 | 4096 / 128 |
| 逻辑 M,N 网格 | 64×64 | 128×32 |
| 物理 launch x,y 网格（IR） | 64×64 | 32×128 |
| block / stages | 256 / 3 | 256 / 3 |
| wave 数（现有 1 CTA/SM 模型） | 32 | 32 |
| 每轮矩阵乘 service | 331.534 ns | 331.534 ns |
| 每轮 A load completion | 255.499 ns | 562.043 ns |
| 每轮 B load completion | 188.351 ns | 188.351 ns |
| 每 CTA 输出 completion | 1144.279 ns | 1144.279 ns |
| 已搜索 best II | 620.251 ns | 926.795 ns |
| 完整模型时间 | 2.582128 ms | 3.837733 ms |
| CUPTI | 2.418751 ms | 2.414159 ms |

两张 DAG 的依赖与 token 相同。B 的 cache service 明细有差异，但没有改变 B phase 的
completion，因为它仍由同一个 L1.5 service 主导。所有周期 phase 中只有 A load 的
completion 不同。

完整时间差可直接复算：

```text
ΔA = 562.043070695 ns − 255.498902084 ns = 306.544168610 ns
ΔII = 306.544168610 ns
Δkernel = 32 waves × 128 iterations × ΔA
        = 1.255604914629 ms
        = 3.837732765883 ms − 2.582127851254 ms
```

因此这 1.256 ms 的形状相关增量已全部追到 A 的 cache/DDR cost；不必先猜 occupancy、
launch overhead 或两张 DAG 使用不同流水。

## Cache 输入哪里不同

adapter `lowering/cache_projection.py` 从 lhs/rhs 的地址依赖建立逻辑 `(M,N)` 轴，
在无 swizzle 时取 `row_panel=1`，然后构造 `PanelTraversal`。
官方 `cache/traversal.py::_panel_coordinates` 对该参数产生：

```text
实际提交的逻辑坐标： (0,0), (1,0), (2,0), ...    # M 优先
N 优先假设的逻辑坐标：(0,0), (0,1), (0,2), ...
```

前者让同一批 CTA 主要复用 B，A 的行 tile 更频繁变化。非方形输入的 M tile 数从 64
变成 128，N tile 数减为 32，官方模型因而预测明显更差的 A cache 复用。

| 生产 cache 结果 | 方形 | 非方形 |
| --- | ---: | ---: |
| A 的 DDR miss 比例 | 44.657% | 98.235% |
| B 的 DDR miss 比例 | 1.754% | 0.585% |

两者每次请求的 A/B payload 均为 16384 bytes；DDR 带宽参数相同。
差别来自预测 miss 比例，不是搬运粒度或 H200 定标表变化。

## 控制变量实验

实验调用同一固定版本官方 `model_cache`、`make_op_group`、周期调度器及 `model_native`。
只在实验脚本的隔离调用范围内替换 CacheProblem 输入；未改生产路由或正式结果。
从原始 semantic bundle 重建，无编译产物作为模型输入。

| Cache 输入 | 方形预测 | 非方形预测 | 非方形误差 |
| --- | ---: | ---: | ---: |
| 当前 M 优先，512 抽样，seed=0 | 2.582128 ms | 3.837733 ms | +58.97% |
| 当前 M 优先，观察全部外层请求，seed=0 | 2.671756 ms | 3.808143 ms | +57.74% |
| N 优先，观察全部外层请求，seed=0 | 2.671756 ms | 2.417245 ms | +0.128% |

后两行的抽样配置、seed 和所有成本参数相同，只有 traversal 不同。这样可以区分遍历方向与
抽样的影响，而不是同时改两项后把改进全部归给某一项。

非方形在 N 优先时 A/B DDR miss 分别变为 3.743% / 22.075%。方形因 M,N 和 A/B tile
对称，互换方向主要交换 A/B 的 cache 角色；完整预测几乎不变。这解释了为什么方形样例
不能充分暴露这个方向错误。

另外测了当前方向 seed=1/2/3，非方形 A miss 仍在 95.9%–98.8%；不是挑选某个 seed
能够消除的主差异。seed 同时影响官方波内置换和抽样位置，不能把 seed 差异全称为抽样噪声。

“观察全部外层请求”不等于精确模拟所有 K 迭代。官方仍使用 `anonymous_inner` 压缩内循环，
其结果是模型推断的 cache 比例，不是 NCU 实测命中率。没有用 CUPTI 选择 seed 或拟合成本。

## 仍需诚实保留的限制

- 正确性明确的部分：当前“row-major”标签与实际提交的 traversal 不一致；IR 中 M/N 与 x/y
  的映射可核对；形状相关 1.256 ms 增量由 A load cost 完整解释。
- 强支持而非实测证明：N 优先的默认遍历假设更合理，并且在保持官方模型不变时解释了该非方形误差。
- 方形在观察全部外层请求后误差为 +10.46%，不能只展示非方形的 +0.128%，宣称模型已经全面达标。
- 单个 case 对得上不是实际 cache hit-rate、CTA 调度或 occupancy 已经被验证的证据。
- 本轮没有重采 CUPTI、没有改生产代码，也没有修改既有错误/正确结果文件。

## 建议下一步

统一处理“逻辑访问轴 ↔ blockIdx 轴 ↔ cache 遍历坐标”的映射。无显式 swizzle 时，明确标记
采用的默认线性化假设，并按轴映射生成遍历；有显式 swizzle 时走对应的显式规则。
不能只给 GEMM 换一个常数，也不能按 square/non-square 分类。

回归应同时包含：M/N 与 x/y 互换、方形和矩形、A/B 访问投影、显式 swizzle，以及小网格
坐标枚举与 cache 请求计数。抽样预算/seed 的稳健性作为第二项处理，不用 seed 选择来做精度修正。
本报告仅提出修复方向，未实施。

## 证据与复算

- [完整诊断 JSON](../manifests/gemm-shape-cache-diagnosis-20260909.json)：官方 CacheProblem、
  访问量、miss 比例、抽样配置、前 8 个坐标、官方完整 latency 和 phase Timing。
- 工具：`tools/inspect_shape_cache_difference.py --latency`，输入上一轮保存的 semantic bundle。
- 官方 TileSight revision：`48e4158459bee5df830ae4ab7dda541edaa3dc4d`。
- CUPTI 条件和输入身份沿用 [完整组合修复报告](large-kernel-native-boundary-fix-20260909-cn.md)。
- 154 个生产 Python 文件 SHA256 与该报告的模型源码摘要一致；本轮生产代码零修改。
