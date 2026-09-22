# S2a：对齐融合轴访问证明验证

日期：2026-09-22。实施者：主 session。范围仍为固定 54 项，此文不是整体验收通过声明。

## 修改

在 `model/queries/access_images.py` 增加对齐 div/mod 的联合矩形证明，
由原 `pipeline_data._rectangular_intervals` 调用。使用 axis fact ID 和原 value resolver，
不修改访问记录格式、同步边、Work、TileSight 或测试输入。

完整连续非负 parallel 轴 `[L,U)` 在 `N>0` 且起止对齐时，
`(x//N,x%N)` 的精确像是 `[L//N,U//N) × [0,N)`。
保留绑定的 CTA/时间坐标与固定 offset；未覆盖写法仍使用原证明或明确拒绝。

## 测试与真实数据重放

本地命令：
`python -m pytest tests/test_aligned_access_images.py tests/test_source_pipeline_contracts.py tests/test_pipeline_access_frontier.py -q --disable-warnings`

首次结果：121 passed，3 dependency skips，2.71 秒。
含大轴不枚举、小域独立穷举对照、非零起点、不同轴同名、截断/缩放/溢出拒绝、
未知 mask、线程代表值和 private 域保护；同步 issue 不冒充 completion。

183 保存件：`/home/ang.gao/middle-main-20260922-RX6Blh/s1-prelude-11-r1`。
从 bundle 和 profile.quantity context 恢复后重新计算同步、有限实例和数据证明：

| case ID | 同步 | 数据证明 | 访问实例数 | 本次重放耗时 |
|---|---|---|---:|---:|
| deltanet-decode-fp32-b64-h16-d128 | complete | complete | 1467 | 4.192 s |
| gated_deltanet-decode-fp32-b64-h16-d128 | complete | complete | 1468 | 4.121 s |
| gated_deltanet-decode-native-b64-h16-d128 | complete | complete | 1468 | 4.149 s |
| gla-decode-fp32-b64-h16-d128 | complete | incomplete | 1222 | 4.206 s |

GLA 剩余 `access_frontier_unsupported:non_equal_overlapping_rectangles`：
`q_shared` 共 257 次访问，先整体 `[0,128)`，后续 128 个单元素范围各访问两次。
同 storage/view 的部分覆盖应由版本证明处理，不是新同步协议。

## 正式入口验证

随后通过 `tools.scan_middle_ir` 对上述四例重新执行正式入口，workers=2，timeout=360，
结果保存于 `.../s2a-four-r1`，四项均到达 tilesight_native，尚未产生 latency。
前三项下一阻断为 `finite_instance_has_unaligned_time_axis`；
GLA 为上述部分覆盖导致的 `periodic folding requires complete access-version proof`。

这意味着 S2a 修复有效，但新增端到端通过数仍为 0，不能把数据证明 complete 当作 latency complete。
本轮没有运行 GPU、NCU、CUPTI；没有修改输入或期望预测值。
