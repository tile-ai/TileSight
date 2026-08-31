# 数值验证记录

本目录记录模型在明确实验条件下与测量结果的对照。数值只对文档中声明的 GPU、锁频状态、kernel、
shape、软件版本和 calibration provenance 有效，不是公共接口或跨设备性能承诺。

- [H200 GEMM workload-DAG 验证](h200-gemm-workload-dag-validation-cn.md)：GEMM primitive calibration、
  graph 构造、TileSight 调度和 CUPTI 对照。
- [H200 Attention 双 consumer-WG 验证](h200-attention-dual-wg-validation-cn.md)：QK、softmax、PV 的
  显式 DAG 与双 warpgroup 调度实验。
- [DAG Lowering Stage 0 验证](dag-lowering-stage0-validation-cn.md)：五类 anchor、双 scope request、
  pinned TileSight 合同与 H200 gate 证据。
- [DAG Lowering Stage 1 验证](dag-lowering-stage1-validation-cn.md)：semantic occurrence conservation、
  unknown extern、launch/scheduler 保真与五类真实 PrimFunc gate。

面向用户的入口见[用户指南](../cli-user-guide-cn.md)，模型结构见[架构与工作流程](../architecture-workflow-cn.md)。
