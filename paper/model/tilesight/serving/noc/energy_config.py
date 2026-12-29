from __future__ import annotations

from dataclasses import dataclass


@dataclass
class NocEnergyConfig:
    l1_pj_per_bit: float = 0
    l2_pj_per_bit: float = 0
    l3_pj_per_bit: float = 0

    def for_layer(self, li: int, L: int) -> float:
        constants = [self.l1_pj_per_bit, self.l2_pj_per_bit, self.l3_pj_per_bit]
        inner_idx = L - 1 - li
        return constants[inner_idx] if inner_idx < len(constants) else constants[-1]

DEFAULT_NOC_ENERGY = NocEnergyConfig()
