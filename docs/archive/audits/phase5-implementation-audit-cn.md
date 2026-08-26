# Phase 5 实现与数值 Gate 审计

> 状态：2026-08-26 实现完成，等待外部代码审阅。
>
> 权威运行环境：183 服务器、锁频 NVIDIA H200（SM 1500 MHz，memory 3201 MHz）、
> TileLang v0.1.12、TileSight commit `48e4158459bee5df830ae4ab7dda541edaa3dc4d`。
> 性能对照只使用 CUPTI CUDA kernel activity，不使用 CUDA event。

## 1. 本阶段交付了什么

Phase 5 把此前并列存在的 DAG lowering 和 calibration binder 收敛到一份不可变事实：

```text
AnalysisPlanBundle (facts digest = F)
       |                         |
       v                         v
TileSight DAG lowering    WorkloadModelComponent registry
                                 |
                         BindingCandidate + key
                                 |
                         calibration matching
                                 |
                           CostEvidence
                                 |
                   CostComposer / contextual oracle
       |                         |
       +------------+------------+
                    v
          ModelBackendRegistry -> TileSight
                    v
              ProfileOutcome
```

实现包含：

- `SourceReferencePlan`、`ActorDomainPlan`、`PhasePhysicalBinding` 与稳定 physical IDs；
- `AnalysisFactView` 只读查询边界和 `AnalysisPlanBundle.facts_digest`；
- 可注入、可通过 entry point 延迟发现、冲突确定性的 `WorkloadModelRegistry`；
- 首批 `wgmma_dependency_chain/v1`、`tma_periodic_resource_bundle/v1`、
  `resource_capacity/v1` component；
- `CostBindingPlan`、`CostComposer`、`ContextualCompositeCostOracle`；
- 独立 `ModelBackendRegistry`，公共 `profile_analysis_bundle` 经 registry 选择 TileSight；
- H200 v2 calibration pack 的安装发现、manifest applicability 和 raw payload digest；
- 公共 `profile(file=..., function=..., gpu="h200")` 的自动 component/calibration 路径。

## 2. 关键边界

### 2.1 事实只抽取一次

Component 不读取 raw TIR、CUDA AST、文件名或 parser 私有对象，只读取
`AnalysisFactView`。DAG lowering 和 cost binding 必须记录同一个 facts digest。增加 backend
或 calibration 方法不允许复制一套 TileLang decoder。

### 2.2 Workload 不是 whole-kernel family

Registry 识别局部且可定标的 workload，不先把 kernel 分类为 GEMM 或 Attention。WGMMA key
由 instruction shape/count、dtype、dependency pattern、operand mode、execution scope 和
consumer-WG 数构成，不含 kernel 名、phase 名或文件路径。测试已经覆盖：

- kernel/phase 改名不改变 key；
- 相同 WGMMA 放入名为 Attention 的 graph 仍走同一 component；
- 插入 softcap phase 后，未改变的 WGMMA key 保持不变；
- physical instruction fingerprint 不唯一时返回 ambiguous，不猜测。

### 2.3 Cost composition 不重新调度

Component 只产生 completion latency、resource service 或 manifest 显式 projection。
`CostComposer` 只把不同 evidence 组装成单 phase timing；依赖、resource arbitration、overlap、
II 和 region/grid composition 仍由 TileSight backend 求解。同优先级冲突不取平均，tail
不能复用只适用于 full wave 的 exact observation。

## 3. H200 calibration pack v2

默认 pack 为 `h200-sm90a-1500mhz-v2`，manifest digest：

```text
9d8641e2993f6a5776a332deb528d55f83afd065d64b368f6f1abf1efb4ffa94
```

v2 没有改写 v1 的原始测量值。WGMMA 与 TMA payload digest 分别为：

```text
94b0102f79da3499d6a885aeecac8b43f577d4e32bd9c2a3d3197cacfaab2fa4
877b192da1203f05ccdd9c29ca57a3e709d683a68aae39d4d33d3157cdd6fee5
```

Wheel 安装到隔离环境后，从 `sys.prefix/share/tilesight-for-tilelang/calibration_packs`
发现 v2；验证脚本为
[`verify_installed_calibration_pack.py`](../../../experiments/reproducers/verify_installed_calibration_pack.py)。

## 4. GEMM 端到端 Gate

实验从官方 TileLang GEMM 的文件入口出发，依次经过内部编译、facts、三个 component、v2
pack、cost composition 和 TileSight backend。K=1024/2048/4096/8192 使用同一 grid=132，
CUPTI 对照来自 183 锁频 H200 的 disjoint-slab sweep。

| 指标 | Model | CUPTI | 差异 |
|---|---:|---:|---:|
| steady slope | 381.954 ns/K-tile | 387.409 ns/K-tile | 1.408% |
| K=8192 kernel body | 99.437 us | 105.019 us | 5.316% |

四个尺寸的 WGMMA、TMA 和 tensor-capacity component 均为 exact match。约 4–6 us 的固定
边界低估按项目决策只记录，不加入 whole-kernel empirical patch。

可复核文件：

- [`gemm-component-contract-v1.json`](../../../artifacts/gemm-component-contract-v1.json)
- [`run_public_gemm_component_sweep.py`](../../../experiments/reproducers/run_public_gemm_component_sweep.py)
- [`test_gemm_component_contract.py`](../../../tests/test_gemm_component_contract.py)

## 5. Attention Generic-DAG Gate

该 gate 不调用 Attention classifier，也不调用专用 FA frontend。输入是经过审计的 12 个
primitive phase、actor、dependency、carry、buffer lifetime、TMA/tensor resource order 和
physical execution facts；QK-SS、PV-RS、softmax 与 TMA cost 来自既有 183 锁频 H200 primitive
calibration。它通过 adapter 的公开 backend registry 调用 TileSight generic periodic DAG。

结果精确复现此前直接调用 TileSight 的调度结果：

| 指标 | 结果 |
|---|---:|
| primitive phase | 12 |
| 合法 resource order | 720 |
| model-best II | 1487.643 ns |
| legal-order worst II | 2206.388 ns |

将该 II 区间与已有 persistent grid boundary composition 结合后，S=2048、4096、8192 的
CUPTI kernel body 分别为 85.371、290.975、1081.329 us，三点均落在 adapter 输出区间内。
这项验证证明 generic-DAG backend 接入没有丢失调度语义；它只给静态合法顺序 envelope，
不把 model-best 宣称为当前 TileLang 实现的 point prediction。

可复核文件：

- [`attention-dag-contract-v1.json`](../../../artifacts/attention-dag-contract-v1.json)
- [`profile_attention_dual_wg_adapter_dag.py`](../../../experiments/reproducers/profile_attention_dual_wg_adapter_dag.py)
- [`test_attention_dag_contract.py`](../../../tests/test_attention_dag_contract.py)

## 6. 尚未覆盖的能力

- Attention 双 consumer-WG actor/order 仍由审计 facts 提供，尚未从 TileLang lowering 产物
  全自动恢复；
- QK-SS、PV-RS 和 softmax calibration 尚未迁入 component-format v2 pack；本 gate 使用
  typed static oracle 接入同一 backend，未伪装成 v2 auto-match；
- v2 pack 暂不覆盖 tail 专用 observation、interpolation/uncertainty、其他 WGMMA shape/dtype、
  elementwise/reduction primitive calibration；
- general-GEMM binder 仍作为显式高级/历史数值路径保留，不参与公共默认 component 路径；
- TileOps 全仓 census 属于下一阶段，当前只声明 vertical-slice coverage。

## 7. 最终验证

183 权威环境执行：

```text
python -m unittest discover -s tests -q
Ran 82 tests in 10.836s
OK
```

Wheel 使用 `python -m build --wheel --no-isolation` 构建，并安装到一个不含源码
`PYTHONPATH` 的隔离 venv。安装态验证结果：

```text
available_pack_ids = [h200-sm90a-1500mhz-v1, h200-sm90a-1500mhz-v2]
default_pack_id    = h200-sm90a-1500mhz-v2
entry_count        = 3
manifest_digest    = 9d8641e2993f6a5776a332deb528d55f83afd065d64b368f6f1abf1efb4ffa94
source_path        = <isolated-venv>/share/tilesight-for-tilelang/calibration_packs/...
```

最终残留审计确认：公共默认路径不调用 general-GEMM binder；该 binder 仍有两个显式实验
runner 调用方，因此不是死代码，本阶段不删除。Attention 的原始 calibration/model runner
仍承担复现实验数据的职责，也不与新增 adapter gate 重复。临时报告检查目录未进入工作树。
