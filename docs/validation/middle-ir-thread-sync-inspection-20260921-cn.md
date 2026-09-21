# 中间 IR 的同步截取边界：实证补充

日期：2026-09-21。实验分支 `experiment/middle-ir-semantics`。
本轮只检查官方 lowering 的 IR，不改解析器、成本、DAG 或 kernel；没有重新采集 GPU 时间。

后续：[独立证据审阅](middle-ir-sync-evidence-review-20260921-cn.md)已完成，结论 NEEDS DESIGN；
[实施方案](../plans/middle-ir-compiled-sync-plan-20260921-cn.md)另行接受设计审阅。
这份实证记录不作为自动补同步的授权或已通过实现验收的结论。

## 1. 结论

`LowerTileOp` 前保留 tile 操作、逻辑地址及循环，但不包含所有最终执行所需的线程同步。
`ThreadSync` 位于 `LowerTileOp`、设备拆分、shared allocation 合并之后。
该位置可以看到补入的同步，但 tile copy / gemm 已经展开。

因此，不能把“当前中间 IR 没有 barrier”解释成 kernel 本身缺少 barrier，
也不能把 `ptx_wait_group` 直接解释成 CTA barrier。
本轮没有提前执行 ThreadSync、没有向分析图凭空加边、没有放宽同步验证。

## 2. 实测检查点

使用固定扫描测例及原 pass 配置，调用 `lower_to_host_device_ir`；
通过 pass instrument 保存 LowerTileOp 和两次 ThreadSync 前后的 IR，并保存最终 device IR。
该 API 不执行 CUDA codegen / NVCC。本轮没有 GPU kernel 执行。
另外做一组只覆盖 `tl.disable_thread_storage_sync=True` 的对照，不能把它当原测例结果。

下表统计 IR 中静态 `tirx.tvm_storage_sync` 调用节点，不是动态执行次数，
也不表示每处都是完整 CTA 同步。

| 测例 | ThreadSync 前 | shared pass 后 | shared.dyn pass 后 | 禁用两次 pass 后 |
|---|---:|---:|---:|---:|
| BMM `bmm-f16-b2-8192` | 0 | 3 | 6 | 0 |
| Conv2D `conv2d_kernel-explicit-f16` | 1 | 1 | 5 | 1 |
| GLA `gla-decode-native-b64-h16-d128` | 1 | 3 | 6 | 1 |
| Mamba `mamba-chunk-scan` | 5 | 8 | 11 | 5 |

四例在 `after-LowerTileOp` 均已没有 `tl.tileop.copy` / `tl.tileop.gemm`。

### BMM：不止 wait 后的发布同步

实际 IR 的关键顺序如下（省略展开的计算和地址）：

```text
循环体：
    storage_sync(shared.dyn)
    下一 tile 的 cp_async
    commit_group
    wait_group(2)
    storage_sync(shared)
    矩阵乘与完成等待
循环后的剩余工作：
    wait_group(1) → storage_sync(shared) → 矩阵乘
    wait_group(0) → storage_sync(shared) → 矩阵乘
写回前后另有 shared.dyn 同步
```

shared pass 在 wait 后补入可见性同步；shared.dyn pass 根据访存冲突补入其他同步，
包括循环体开头的同步。仅补 wait 后发布不能代表全部同步结构。

### GLA：同步范围不是一律完整 CTA

wait 后实际出现 `tvm_storage_sync("shared", 3, 128)`，
位于分区线程执行体内。后续解析必须保存其参与线程域，不能直接扩大到完整 CTA。
本轮未对参数 `3` 的底层 barrier 编号进行成本建模。

### Mamba / Conv2D：展开后的 copy 仍有来源标记

并行存储所在循环带有：

```python
annotations={"parallel_async_without_async_commit_wait": True, ...}
```

现有 semantic extractor 已把循环 annotation 保存为 `SemanticAnnotationFact`，
关联 loop / region；缺的是其后续语义消费，不是要靠 kernel 名字反推。

但该 annotation 本身不保证所有存储最终都是 cp.async。
`lower_tile_op.cc` 还检查目标 async-copy 能力、`parallel_prefer_async`、
`tl.enable_async_copy`，并只转换满足条件的访问。
本例 Conv2D 原配置包含 `tl.enable_async_copy=False`，
不能把整个标记循环无条件加入异步提交组。

## 3. 取证时发现的序列化问题

BMM 和 Mamba 从旧 `source.json.gz` 反序列化后重新 lowering，遇到布局不一致错误，
且尚未到达 LowerTileOp 检查点。重新直接调用相同测例 builder 取得对象后，
原配置和禁用同步配置都成功完成 device IR lowering。

本轮因此采用 fresh builder 的 BMM / Mamba 结果；保留失败记录。
这说明不能将该失败当成 kernel 或新同步解析器的错误。
布局 JSON 往返的具体原因尚未修复，也没有通过删布局 annotation 来绕过。

fresh BMM 两组耗时约 2.37 / 1.45 秒；fresh Mamba 约 1.60 / 1.35 秒。
这是 builder 加 IR lowering、检查点写盘的墙钟时间，不是模型或 GPU latency。

## 4. 后续实现边界建议

1. 主体继续使用 LowerTileOp 前 IR：结构、工作量、地址、tile 操作。
2. 后续 IR 若用于补同步，应保留原 pass 配置、作用域与位置依据；
   不能仅按 barrier 总数拼接，也不能默认为所有 wait 补完整 CTA 同步。
3. 先验证同步节点与主 IR 的结构锚点能否可靠关联；关联失败继续明确报告不支持。
   这一步尚未实施，不能宣称现在已取得完整编译后同步图。
4. 并行存储的异步属性沿已有 loop annotation、操作和访问记录消费，
   区分请求、实际转换条件、提交组与 barrier 发布。

这比单纯扩充操作词表多一项明确工作：同步信息的来源边界需要补齐。
不需要读取 CUDA 文本、PTX 文件或二进制，也不需要恢复原 Python 写法。

## 5. 验证范围与证据

本轮没有新增端到端成功项，仍沿用上一轮 21 例中 4 complete / 17 unsupported 的结论。
没有修改实现，因此没有重复运行上一轮 196 项已通过测试，也没有重跑全仓扫描。

183：`/home/ang.gao/gemm-lowering-inspect-20260921-JCqml0/`：

- `thread-sync-inspection/`：冻结 JSON 路径，对照 IR 和结果（含失败）。
- `thread-sync-fresh/`：BMM / Mamba fresh builder 对照。
- `inspect_thread_sync.py`：取证脚本。

本地同名证据目录保存在仓库旁 `gemm-lowering-inspection-20260921/`，
包含脚本、summary 和各检查点 `.tir` 打印文件。
打印文本仅供人工核查；计数由真实 TIR Call 节点遍历产生。
