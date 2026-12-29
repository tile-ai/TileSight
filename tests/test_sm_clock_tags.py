"""SM-clock override: each SM-clock parameter scales from the clock it was measured at (arch.sm_clock_tags_hz)."""

import pytest

import tilesight as sight
from tilesight.arch.h200_sxm import H200_SXM
from tilesight.program.generic_oracle import ArchView


def test_no_override_keeps_every_parameter():
    arch = H200_SXM().set_to_microbench()
    view = ArchView.from_arch(arch, sight.Context())
    assert view.scale_for_param("fp16_tensor_flops") == view.scale_for_param("fp32_cuda_core_flops") == 1.0
    assert view.smem_bandwidth == arch.smem_bandwidth and view.l2_bandwidth == arch.l2_bandwidth


def test_override_scales_each_parameter_from_its_tag_and_leaves_the_memory_side():
    arch = H200_SXM().set_to_microbench()
    f = 1.5e9
    view = ArchView.from_arch(arch, sight.Context(clock_overrides=(("sm", f),)))
    tags = arch.sm_clock_tags_hz
    assert view.scale_for_param("fp16_tensor_flops") == pytest.approx(f / tags["fp16_tensor_flops"])
    assert view.scale_for_param("fp32_cuda_core_flops") == pytest.approx(f / tags["fp32_cuda_core_flops"])
    assert view.scale_for_param("sfu_flops") == pytest.approx(f / tags["sfu_flops"])
    # a parameter without a tag (fp16 CUDA core on H200) scales from max_freq, not from the fp32 tag
    assert view.scale_for_param("fp16_cuda_core_flops") == pytest.approx(f / arch.max_freq)
    assert view.smem_bandwidth == pytest.approx(arch.smem_bandwidth * f / tags["smem_bandwidth"])
    # L1.5 and L2 follow the SYS clock and DRAM the memory clock 
    assert view.l1_5_bandwidth == arch.l1_5_bandwidth
    assert view.l2_bandwidth == arch.l2_bandwidth and view.ddr_bandwidth == arch.ddr_bandwidth
    assert dict(view.clocks_hz)["sm"] == f


def test_arch_without_tags_scales_from_max_freq():
    arch = H200_SXM().set_to_microbench()
    del arch.sm_clock_tags_hz
    view = ArchView.from_arch(arch, sight.Context(clock_overrides=(("sm", 1.5e9),)))
    assert view.scale_for_param("fp16_tensor_flops") == pytest.approx(1.5e9 / arch.max_freq)
    assert view.smem_bandwidth == pytest.approx(arch.smem_bandwidth * 1.5e9 / arch.max_freq)


def test_clock_tags_are_part_of_the_arch_digest():
    a, b = H200_SXM().set_to_microbench(), H200_SXM().set_to_microbench()
    b.sm_clock_tags_hz = dict(b.sm_clock_tags_hz, fp16_tensor_flops=1.9e9)
    assert ArchView.digest_of(a) != ArchView.digest_of(b)


def test_fp16_cuda_work_scales_with_its_own_parameter():
    """An analysis under an SM override scales fp16 CUDA-core work by the fp16 parameter's tag (MI210 tags it)."""

    from tilesight.arch.mi210 import MI210
    arch = MI210().set_to_microbench()
    tags = arch.sm_clock_tags_hz
    view = ArchView.from_arch(arch, sight.Context(clock_overrides=(("sm", 1.3e9),)))
    if "fp16_cuda_core_flops" in tags:
        assert view.scale_for_param("fp16_cuda_core_flops") == pytest.approx(1.3e9 / tags["fp16_cuda_core_flops"])
    assert view.scale_for_param("fp32_cuda_core_flops") == pytest.approx(1.3e9 / tags["fp32_cuda_core_flops"])


def test_derived_tensor_parameters_carry_the_tag_they_are_derived_from():
    """fp8 / int8 tensor are 2 x the measured fp16_tensor_flops on H200 and B200 (int8 = fp16 on MI210): the ratio
    holds under an override."""

    from tilesight.arch.b200 import B200
    from tilesight.arch.mi210 import MI210
    for arch, ratios in ((H200_SXM().set_to_microbench(), {"fp8_tensor_flops": 2.0, "int8_tensor_flops": 2.0}),
                         (B200().set_to_microbench(), {"fp8_tensor_flops": 2.0}),
                         (MI210().set_to_microbench(), {"int8_tensor_flops": 1.0})):
        view = ArchView.from_arch(arch, sight.Context(clock_overrides=(("sm", 1.3e9),)))
        fp16 = arch.fp16_tensor_flops * view.scale_for_param("fp16_tensor_flops")
        for param, ratio in ratios.items():
            assert getattr(arch, param) == pytest.approx(ratio * arch.fp16_tensor_flops)
            assert getattr(arch, param) * view.scale_for_param(param) == pytest.approx(ratio * fp16)


def test_b6000_derives_its_tensor_dtypes_from_the_measured_fp16():
    from tilesight.arch.b6000 import B6000
    arch = B6000().set_to_microbench()
    fp16 = arch.fp16_tensor_flops
    assert (arch.fp32_tensor_flops, arch.fp8_tensor_flops, arch.int8_tensor_flops, arch.int4_tflops) == \
        pytest.approx((fp16 / 2, 2 * fp16, 2 * fp16, 4 * fp16))


def _cuda_op_service(arch, dtype, context):
    from tilesight.program.builder import KernelBuilder, tiles
    kb = KernelBuilder("main", grid={"m": 4}, threads=256)
    X, Y = kb.tensor("X", (256, 512), dtype), kb.tensor("Y", (256, 512), dtype)
    x, y = kb.fragment("x", (64, 512), dtype), kb.fragment("y", (64, 512), dtype)
    kb.copy(X[tiles("m"), :], x, name="load", actor="threads")
    kb.elementwise("op", [x, x], y, (("add", 1.0, "cuda"),), compute_dtype=dtype, actor="threads")
    kb.copy(y, Y[tiles("m"), :], name="store", actor="threads")
    result = sight.analyze(kb.program(), arch, options=sight.Options(cache="fast"), context=context)
    return dict(result.ops["main/op"].cost_groups[0].service_s)["cuda"]


def test_analysis_scales_each_cuda_dtype_from_its_own_tag():
    """MI210 tags fp16 and fp32 CUDA-core work separately: an override scales each by its own tag (no CUDA pipes)."""

    from tilesight.arch.mi210 import MI210
    arch = MI210().set_to_microbench()
    tags, f = arch.sm_clock_tags_hz, 1.2e9
    override = sight.Context(clock_overrides=(("sm", f),))
    for dtype, param in (("fp32", "fp32_cuda_core_flops"), ("fp16", "fp16_cuda_core_flops")):
        base, scaled = _cuda_op_service(arch, dtype, sight.Context()), _cuda_op_service(arch, dtype, override)
        assert scaled == pytest.approx(base * tags[param] / f), dtype
