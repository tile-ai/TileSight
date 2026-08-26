# Test fixtures

`hopper_gemm_kernel.cu` 是一个冻结的 TileLang Hopper GEMM lowering 片段，用于验证 physical extractor
和 workload component 对 physical block、warp specialization、register allocation 与 WGMMA fingerprint
的识别。

它是测试输入，不是 profiling artifact，也不会被用户路径或 calibration registry 消费。更新 fixture
必须同步更新 physical extractor tests，并说明对应的 TileLang lowering 版本。
