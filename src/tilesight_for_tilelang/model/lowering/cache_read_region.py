"""Prove phase-local scalar broadcast using the existing semantic value resolver.

No tensor data, instruction model, or kernel-family matching is used here.
"""
from dataclasses import dataclass
from itertools import product
from math import prod
import re

from tilesight_for_tilelang.contracts import content_digest
from tilesight_for_tilelang.contracts.cache.read_region import ReadRegionProof
from tilesight_for_tilelang.model.values.resolver import WorkloadValueResolver

MAX_READ_PROOF_GRID = 262144


@dataclass(frozen=True)
class ReadAddressTable:
    grid_shape: tuple[int, ...]
    addresses: tuple[tuple[int, ...], ...]

    def __post_init__(self):
        object.__setattr__(self, 'grid_shape', tuple(self.grid_shape))
        object.__setattr__(self, 'addresses', tuple(tuple(a) for a in self.addresses))
        if not self.grid_shape or any(type(x) is not int or x <= 0 for x in self.grid_shape):
            raise ValueError("address table requires a concrete grid")
        if len(self.addresses) != prod(self.grid_shape):
            raise ValueError("address table does not cover the full grid")
        rank = len(self.addresses[0])
        if not rank or any(len(a) != rank or any(type(x) is not int for x in a) for a in self.addresses):
            raise ValueError("address table requires fixed-rank integer keys")

    def key(self, coordinate):
        if len(coordinate) != len(self.grid_shape):
            raise ValueError("address coordinate rank mismatch")
        offset = 0
        for value, extent in zip(coordinate, self.grid_shape):
            if type(value) is not int or not 0 <= value < extent:
                raise ValueError("address coordinate outside proved grid")
            offset = offset * extent + value
        return self.addresses[offset]

    def canonical(self):
        return {"kind": "adapter.proved_read_address_table.v1",
                "grid_shape": list(self.grid_shape),
                "addresses": [list(a) for a in self.addresses]}

    def digest(self):
        return content_digest(self.canonical())


def official_read_index_map(table, index_map_base):
    """Implement the official extension point without importing upstream eagerly."""
    @dataclass(frozen=True)
    class ProvedReadIndexMap(index_map_base):
        table: ReadAddressTable

        def key(self, coordinate):
            return self.table.key(coordinate)

        def canonical(self):
            return self.table.canonical()

    return ProvedReadIndexMap(table)


def _integer_bounds(dtype):
    match = re.fullmatch(r"(u?int)(8|16|32|64)", dtype)
    if match is None:
        return None
    bits = int(match[2])
    return (0, (1 << bits) - 1) if match[1] == "uint" else (-(1 << (bits - 1)), (1 << (bits - 1)) - 1)


class ReadRegionProver:
    """One shared read-only value index per cache projection, no repeated extraction."""
    def __init__(self, semantic):
        self.semantic = semantic
        self.resolver = WorkloadValueResolver(semantic)
        self.buffers = {b.id: b for b in semantic.buffers}
        self.axes = {a.id: a for a in semantic.axes}
        self.nonreadonly = {a.buffer_id for a in semantic.accesses if a.access_kind != "read"}
        self.unknown_effects = (
            any(c.resolution != "exact" or "opaque" in c.effect_set for c in semantic.calls)
            or any(o.side_effect_status == "unknown" or (
                o.side_effect_status in {"write", "read_write"} and not o.access_ids
            ) for o in semantic.operations)
        )

    def prove(self, access, operation, block_axes, grid_shape, logical_bytes,
              element_bytes, *, repeated=False):
        # Early exits keep ordinary tile-copy and periodic paths unchanged.
        if access.access_kind != "read" or not access.region_shape or prod(access.region_shape) != 1:
            return None, None, None
        if logical_bytes <= element_bytes:
            return None, None, None
        if self.unknown_effects:
            return None, None, "read broadcast not proved: unresolved call or memory side effects"
        if repeated or any(self.axes[a].kind not in {"block_binding", "parallel", "vectorized", "thread_binding"}
                           for a in access.enclosing_axis_ids):
            return None, None, "read broadcast not proved: repeated/unsupported local execution domain"
        if access.buffer_id in self.nonreadonly:
            return None, None, "read broadcast not proved: buffer has writes, atomics or unknown accesses"
        if not block_axes or tuple(a.extent for a in block_axes) != grid_shape or prod(grid_shape) > MAX_READ_PROOF_GRID:
            return None, None, "read broadcast not proved: concrete grid unavailable or proof budget exceeded"
        if any(type(a.source.details.get("axis_min")) is not int
               or a.id not in self.axes or a != self.axes[a.id] for a in block_axes):
            return None, None, "read broadcast not proved: grid axis binding or start unavailable"
        buffer = self.buffers[access.buffer_id]
        if len(buffer.shape) != len(access.index_root_ids) or any(type(x) is not int or x <= 0 for x in buffer.shape):
            return None, None, "read broadcast not proved: buffer shape unresolved"
        index = self.resolver.values
        dependencies = tuple(sorted({e for root in access.index_root_ids for e in index.value_dependencies(root)}))
        region = operation.region_id
        # Check every dependency, not just a root that could hide integer overflow.
        for expression_id in dependencies:
            expression = index.expressions[expression_id]
            opcode = expression.opcode.removeprefix("tirx.").removeprefix("tir.")
            bounds = _integer_bounds(expression.dtype)
            if bounds is None:
                return None, None, "read broadcast not proved: address dependency is not a supported integer"
            if expression.definition_id:
                index.definition(expression.definition_id)
            elif expression.expression_class == "literal":
                if type(expression.literal) is not int:
                    return None, None, "read broadcast not proved: noninteger literal"
            elif opcode.startswith("var:"):
                if expression.source.details.get("bound_axis_fact_id") not in self.axes:
                    return None, None, "read broadcast not proved: address has an unbound input"
            elif opcode not in {"add", "sub", "mul", "floordiv", "floormod", "cast"}:
                return None, None, "read broadcast not proved: unsupported address operation"
            value = self.resolver.evaluate(expression_id, region)
            if (type(value.lower) is not int or type(value.upper) is not int
                    or not bounds[0] <= value.lower <= value.upper <= bounds[1]):
                return None, None, "read broadcast not proved: dependency interval unknown or may overflow"
            if opcode in {"floordiv", "floormod"}:
                divisor = self.resolver.evaluate(expression.operand_ids[1], region)
                if type(divisor.exact) is not int or divisor.exact <= 0:
                    return None, None, "read broadcast not proved: divisor must be a positive constant"
            if opcode == "cast":
                source = self.resolver.evaluate(expression.operand_ids[0], region)
                if source.lower is None or source.upper is None or not bounds[0] <= source.lower <= source.upper <= bounds[1]:
                    return None, None, "read broadcast not proved: cast may change integer value"
        addresses = []
        for coordinate in product(*(range(n) for n in grid_shape)):
            bindings = {a.id: c + a.source.details["axis_min"] for a, c in zip(block_axes, coordinate)}
            resolver = self.resolver.at_axis_values(bindings)
            values = tuple(resolver.evaluate(root, region).exact for root in access.index_root_ids)
            if any(type(v) is not int for v in values):
                return None, None, "read broadcast not proved: address varies within CTA or is unresolved"
            if any(not 0 <= value < extent for value, extent in zip(values, buffer.shape)):
                return None, None, "read broadcast not proved: address outside declared buffer"
            addresses.append(values)
        table = ReadAddressTable(grid_shape, tuple(addresses))
        proof = ReadRegionProof(access.id, operation.id, region, access.index_root_ids,
                                tuple(a.id for a in block_axes), grid_shape,
                                logical_bytes, element_bytes, table.digest())
        return table, proof, None
