# Conv 单次循环 carry 核实（2026-09-20）

结论：`test_reduce_and_conv_are_full_native_without_fake_periodic_axes` 末尾要求 Conv `carries` 为空的断言已过时。该 case 保留 accumulator 的结构性 distance=1 自 carry，但单次有限执行没有对应实例边，也没有第二次 contraction。本轮不需要修改实现；核实后新增独立回归测试 `tests/test_single_iteration_carry.py`，未修改产品。

范围固定为 contracts `95d0ab38980a1e486abeb60d3acd348198359cbd`、TileSight `48e4158459bee5df830ae4ab7dda541edaa3dc4d`，只运行 `conv2d_1x1_n1_c128_h64_w64_o256_fp16`。183 上使用 `tileops-95ba-anchor/src` 优先于 contracts `src`、`runtime/src` 的 PYTHONPATH；未运行全套，未处理旧 persistent 失败。

## 源操作到结构 carry

- manifest 的 `c_in=128`、`block_k=128`，生成 TIR 是 `for k_iter in T.serial(1, annotations={"num_stages": 2})`；循环外先 `T.fill(out_local, 0)`，循环内一次 `T.gemm(..., out_local, ..., clear_accum=False)`。
- `loop:0006` 是 `trip_count=1`、`trip_count_expr_id=None` 的 pipelined loop。`operation:0003` 是 contraction，其 accumulator `access:0007` 同时读写 `buffer:0007`。
- semantic `_extract_observed_carries` 已产生 `carry:0000`：同一 `access:0007` 是 source write 和 target read，owner 是 `loop:0006`，distance=1。Stage-3 `_carries` 原样投影成 `carry.0000`，两端都是 `phase.operation.0003`；`evidence.carry.0000` 指向 `carry:0000` 与 `operation:0003`。本例不是 nonclearing fallback 新推导的 carry。
- projection 仍是 8 个 phase、完整 native root、没有 periodic descriptor。结构 carry 表示 `mma(i) → mma(i+1)`，不要求有限域 `{0}` 中存在 `mma(1)`。

## 有限实例的实际证据

诊断将上述 8 个真实 phase 和 6 条普通 dependency、1 条 carry 交给固定 TileSight 的 `_finite_periodic_boundary(iterations=1)`，用 Python trace 读取该函数实际生成的 constraints。结果为 **8 个事件、6 条边、0 条 carry 边**。事件编号与 `phase.operation.0000` 至 `.0007` 顺序一致：

| 实际边（均为 iteration 0） | 原因 |
| --- | --- |
| 0 → 3（两条） | clear 到 contraction 的源依赖 |
| 1 → 3、2 → 3 | 两个输入 copy 到 contraction |
| 3 → 6 | accumulator 到输出转换 |
| 6 → 7 | 输出转换到最终 copy |

TileSight 仅在 `0 <= source_iteration + iteration_distance < iterations` 时实例化 dependency，因此自 carry 的候选目标 iteration=1 被排除。诊断随后删除 carry 再调用同一官方函数，结果对象完全相同；不是手写公式或修改 expected 后的推断。

另沿正式 `build_source_dag → build_execution_region_plan → _build_recursive_official_ir → TileSight.evaluate_region` 路径核实：8 个不同 phase occurrence 各执行一次，contraction `phase:f9e60f9f9122e390f377` 恰好出现一次，无 periodic axis。两项检查都使用每 phase 1µs 的合成 timing，只证明结构与次数；前者有限依赖图为 4µs，后者 native serial composition 为 8µs，不能当作性能测量或互相比对的延迟预测。

仓库外复现材料：本地 `../tilesight-preview-validation-20260920/conv_carry_audit.py` 和同名 `.json`；183 对应 `/home/ang.gao/tilesight-preview-20260920-r29R3c/conv_carry_audit.py`、`.json`。脚本含无 carry 实例边、删除 carry 结果不变、native 8 个唯一 occurrence 与一次 contraction 的断言，执行退出码为 0。

独立回归测试在相同固定环境下定向运行 `python -m pytest -q tests/test_single_iteration_carry.py`，结果 **1 passed**。它同时检查源 read_write carry、distance=1、loop trip_count=1、无 periodic descriptor、官方有限边数与移除 carry 的等价性，以及正式 native 各 phase 恰好一次。

## 最小测试建议

保留现有 phase 数、完整 root、无虚构 periodic axis、pipeline capacity 检查。将“carry 为空”改为验证上述源 recurrence：唯一 carry 的两端等于 contraction phase、distance=1、evidence 可追到源 semantic carry，其 owner loop 的 trip_count=1；同时保留有限一次实例无跨迭代边、contraction 只出现一次的验证。不要只把 expected 改成 carry 数量为 1，也不要为满足旧断言删除 semantic carry。若后续发现正式实例化不遵守有限域，应另开实现 commit/push，不并入本轮测试维护。
