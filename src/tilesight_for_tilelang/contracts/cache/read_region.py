"""Evidence separating logical reads from an ideal reused data region."""
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class ReadRegionProof:
    access_id: str
    operation_id: str
    region_id: str
    expression_ids: tuple[str, ...]
    grid_axis_ids: tuple[str, ...]
    grid_shape: tuple[int, ...]
    logical_access_bytes: float
    unique_region_bytes: float
    address_map_digest: str
    method: str = "exhaustive_grid_local_interval/v1"
    assumption: str = "ideal intra-CTA readonly broadcast; distinct buffer identities assumed non-aliasing"

    def __post_init__(self):
        for value in (self.logical_access_bytes, self.unique_region_bytes):
            if type(value) not in (int, float) or not isfinite(value) or value <= 0:
                raise ValueError("read region bytes must be finite and positive")
        if self.unique_region_bytes > self.logical_access_bytes:
            raise ValueError("unique read region exceeds logical reads")
        if not self.grid_shape or len(self.grid_shape) != len(self.grid_axis_ids):
            raise ValueError("read region grid identities disagree")
        if any(type(x) is not int or x <= 0 for x in self.grid_shape):
            raise ValueError("read region grid must be concrete")
        if len(self.address_map_digest) != 64 or any(c not in '0123456789abcdef' for c in self.address_map_digest):
            raise ValueError("invalid read address map digest")
