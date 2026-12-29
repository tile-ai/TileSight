"""Execution pipes, the shared issue slot and the LSU port of each measured GPU.

Per-SM, per-SM-clock values; the new API scales them with the SM clock (generic_oracle.ArchView).  An attribute
an architecture does not declare is not modelled (the previous behaviour):

  supports_tma, supports_cp_async   global -> SMEM load methods the GPU has; the default load method of a copy
                                    that names none is the most advanced one supported (tma, then ldgsts, then ldg)
  mma_operand_path                  how MMA operands reach the tensor unit: "wgmma" (sm90, SMEM descriptors),
                                    "tcgen05" (sm100), "mma_sync" (sm80 / sm120, LDSM into registers), "mfma"
                                    (CDNA, ds_read into VGPRs)
  warp_size                         threads per warp / wavefront
  issue_warp_instr_per_cycle        issue slots per SM per clk (one warp instruction per SMSP per clk)
  issue_max_util                    usable fraction of the issue slots in a mix (H200 register_file: 0.94-0.97)
  lsu_bytes_per_cycle               SMEM-side LSU data pipe: LDS / STS / LDSM / MMA operand reads, LDGSTS at 0.5x
  lsu_global_bytes_per_cycle        global <-> register side (LDG / STG)
  tcgen05_max_m                     rows of one tcgen05.mma per SM (128); a model that merges an SM pair into one
                                    logical SM doubles it, like its other per-SM values (a cta_group::2 MMA has 256)
  ldg_to_smem_lsu, ldg_to_smem_lsu_global
                                    LSU bytes per byte of a global -> SMEM fill without TMA / cp.async; default 3 and
                                    0 (NVIDIA: LDG fills L1, is read into registers, then STS); CDNA 1 and 1
                                    (buffer_load into VGPRs, then ds_write)
  ldg_to_register_lsu, ldg_to_register_lsu_global
                                    LSU bytes per byte of a global -> register load; default 2 and 0 (NVIDIA: LDG fills
                                    L1, then is read into registers); CDNA 0 and 1 (buffer_load through the vector L1,
                                    not LDS)
  fma_lanes_per_cycle, alu_lanes_per_cycle
                                    CUDA-core FMA and ALU pipes (lane operations); declared only where measured,
                                    otherwise the blended cuda engine stays
"""

PIPE_SPECS = {
    # microbenchmark on h200 (sections 2 and 4), smem_ports, wgmma_layout
    "h200": dict(supports_tma=True, supports_cp_async=True, mma_operand_path="wgmma", warp_size=32,
                 issue_warp_instr_per_cycle=4, issue_max_util=0.95, lsu_bytes_per_cycle=128.0,
                 lsu_global_bytes_per_cycle=128.0, fma_lanes_per_cycle=124.7, alu_lanes_per_cycle=63.0),
    # microbenchmark on b200 (tcgen05 SS operand reads share the SMEM read side with LDS)
    "b200": dict(supports_tma=True, supports_cp_async=True, mma_operand_path="tcgen05", warp_size=32,
                 issue_warp_instr_per_cycle=4, issue_max_util=0.95, lsu_bytes_per_cycle=128.0,
                 lsu_global_bytes_per_cycle=128.0, tcgen05_max_m=128),
    # microbenchmark on b6000 (smem_quick: LDS 128, LDS + STS 128)
    "b6000": dict(supports_tma=True, supports_cp_async=True, mma_operand_path="mma_sync", warp_size=32,
                  issue_warp_instr_per_cycle=4, issue_max_util=0.95, lsu_bytes_per_cycle=128.0,
                  lsu_global_bytes_per_cycle=128.0),
    # microbenchmark on a100 (A100-SXM4-80GB smem_quick: LDS 126.5)
    "a100": dict(supports_tma=False, supports_cp_async=True, mma_operand_path="mma_sync", warp_size=32,
                 issue_warp_instr_per_cycle=4, issue_max_util=0.95, lsu_bytes_per_cycle=128.0,
                 lsu_global_bytes_per_cycle=128.0),
    # CDNA2: LDS 128 B/clk/CU (specification); wave64 issue is not modelled
    "mi210": dict(supports_tma=False, supports_cp_async=False, mma_operand_path="mfma", warp_size=64,
                  lsu_bytes_per_cycle=128.0, lsu_global_bytes_per_cycle=128.0,
                  ldg_to_smem_lsu=1.0, ldg_to_smem_lsu_global=1.0,
                  ldg_to_register_lsu=0.0, ldg_to_register_lsu_global=1.0),
}


def apply_pipe_spec(arch, key):
    """Copy PIPE_SPECS[key] onto ``arch`` (called from the architecture constructors)."""

    for name, value in PIPE_SPECS[key].items():
        setattr(arch, name, value)
    return arch
