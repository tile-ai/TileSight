import logging

log = logging.getLogger(__name__)


def compute_occupancy(smem_footprint, reg_footprint, warps_per_block, arch, mma_type="wmma"):
    max_blocks = getattr(arch, 'max_blocks_per_sm', 24)

    # Constraint 1: shared memory
    if smem_footprint > 0:
        smem_limit = int(arch.configurable_smem_capacity / smem_footprint)
    else:
        smem_limit = max_blocks

    # Constraint 2: registers
    if reg_footprint > 0 and warps_per_block > 0:
        reg_per_block_bytes = reg_footprint * 4 * 32 * warps_per_block
        reg_limit = int(arch.register_capacity_per_sm / reg_per_block_bytes)
    else:
        reg_limit = max_blocks

    tiles_per_sm = min(smem_limit, reg_limit, max_blocks)

    tiles_per_sm = max(tiles_per_sm, 1)

    if mma_type == "utcmma_cta2":
        tiles_per_sm = max(tiles_per_sm // 2, 1)

    log.info("occupancy: smem_limit=%d, reg_limit=%d, max_blocks=%d => tiles_per_sm=%d",
             smem_limit, reg_limit, max_blocks, tiles_per_sm)

    return tiles_per_sm
