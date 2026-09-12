"""Read-only scalar reuse: address proofs, not activation-family rules."""
import json
from dataclasses import asdict
import pytest

from tilesight_for_tilelang.model.lowering.cache_read_region import ReadAddressTable, official_read_index_map
from tilesight_for_tilelang.contracts.cache.read_region import ReadRegionProof


def test_address_table_is_full_ranked_and_deterministic():
    table = ReadAddressTable((2, 2), ((0,), (0,), (1,), (1,)))
    assert table.key((0, 0)) == table.key((0, 1)) != table.key((1, 0))
    assert table.digest() == ReadAddressTable(table.grid_shape, table.addresses).digest()
    class Base:
        pass
    upstream = official_read_index_map(table, Base)
    assert isinstance(upstream, Base)
    assert upstream.key((1, 1)) == (1,)
    assert json.loads(json.dumps(upstream.canonical())) == table.canonical()
    for coordinate in [(0,), (2, 0), (True, 0), (-1, 0)]:
        with pytest.raises(ValueError):
            table.key(coordinate)
    with pytest.raises(ValueError):
        ReadAddressTable((2,), ((0,),))


def test_proof_keeps_logical_and_unique_bytes_separate():
    table = ReadAddressTable((2,), ((0,), (0,)))
    proof = ReadRegionProof('a', 'o', 'r', ('e',), ('ax',), (2,), 4096, 4, table.digest())
    data = json.loads(json.dumps(asdict(proof)))
    assert data['logical_access_bytes'] == 4096
    assert data['unique_region_bytes'] == 4
    with pytest.raises(ValueError):
        ReadRegionProof('a', 'o', 'r', ('e',), ('ax',), (2,), 4, 4096, table.digest())
