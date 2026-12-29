from __future__ import annotations

from enum import Enum
from typing import List
from typing import Optional
from typing import TYPE_CHECKING
from typing import Tuple
from dataclasses import dataclass
from dataclasses import field
import logging
import numpy as np
from tilesight.serving.noc.traffic_matrix import TrafficMatrix

if TYPE_CHECKING:
    from tilesight.serving.noc.energy_config import NocEnergyConfig

log = logging.getLogger(__name__)

Link = Tuple[int, int, int]  # (layer, u, v)


@dataclass
class Chain:
    hops: List[Link]
    bytes: int
    states_coords: List[List[Tuple[int, int]]] = field(default_factory=list)


class PortSpread(Enum):
    EVEN = "even"
    NEAREST = "nearest"


class TopoKind(Enum):
    SWITCH = "switch"
    ALL2ALL = "all_to_all"
    RING = "ring"
    CHAIN = "chain"
    MESH2D = "mesh2d"
    TORUS2D = "torus2d"
    MCHAIN_NRING = "mchain_nring"
    MRING_NCHAIN = "mring_nchain"


@dataclass
class Topology:
    kind: TopoKind
    shape: Tuple[int, int]
    hop_latency: float = 1.0
    link_bandwidth: float = 1.0
    switch_center_in_bw: Optional[float] = None
    switch_center_out_bw: Optional[float] = None
    left_in: Optional[callable] = None
    left_out: Optional[callable] = None
    right_in: Optional[callable] = None
    right_out: Optional[callable] = None
    up_in: Optional[callable] = None
    up_out: Optional[callable] = None
    down_in: Optional[callable] = None
    down_out: Optional[callable] = None

    def to_id(self, r: int, c: int) -> int:
        M, N = self.shape
        return r * N + c

    def to_rc(self, idx: int) -> Tuple[int, int]:
        M, N = self.shape
        return divmod(idx, N)

    def ports(self, side: str) -> List[int]:
        if self.kind == TopoKind.SWITCH:
            return [-1]
        if self.kind == TopoKind.ALL2ALL:
            fn = {
                "left_in": self.left_in, "left_out": self.left_out,
                "right_in": self.right_in, "right_out": self.right_out,
                "up_in": self.up_in, "up_out": self.up_out,
                "down_in": self.down_in, "down_out": self.down_out,
            }.get(side)
            if fn is not None:
                coords = fn(self.shape)
                return [self.to_id(r, c) for (r, c) in coords]
            M, N = self.shape
            S = M * N
            if S < 4:
                raise ValueError("ALL2ALL needs at least 4 nodes to spread ports over four directions")
            idxs = list(range(S))
            group = {0: [], 1: [], 2: [], 3: []}
            for i in idxs:
                group[i % 4].append(i)
            mapping = {
                "left_in": group[0],  "left_out": group[0],
                "right_in": group[1], "right_out": group[1],
                "up_in": group[2],    "up_out": group[2],
                "down_in": group[3],  "down_out": group[3],
            }
            return mapping.get(side, [])
        assert self.kind in {TopoKind.MESH2D, TopoKind.TORUS2D, TopoKind.RING, TopoKind.CHAIN, TopoKind.MCHAIN_NRING, TopoKind.MRING_NCHAIN}
        fn = {
            "left_in": self.left_in, "left_out": self.left_out,
            "right_in": self.right_in, "right_out": self.right_out,
            "up_in": self.up_in, "up_out": self.up_out,
            "down_in": self.down_in, "down_out": self.down_out,
        }.get(side)
        if fn is None:
            return []
        coords = fn(self.shape)
        return [self.to_id(r, c) for (r, c) in coords]

    def distance(self, a_id: int, b_id: int) -> int:
        if a_id == b_id:
            return 0
        if self.kind in {TopoKind.SWITCH, TopoKind.ALL2ALL}:
            return 1
        M, N = self.shape
        (ar, ac) = self.to_rc(a_id)
        (br, bc) = self.to_rc(b_id)
        if self.kind == TopoKind.MESH2D:
            return abs(ar - br) + abs(ac - bc)
        if self.kind == TopoKind.TORUS2D:
            dr = min((br - ar) % M, (ar - br) % M)
            dc = min((bc - ac) % N, (ac - bc) % N)
            return dr + dc
        if self.kind == TopoKind.MCHAIN_NRING:
            dr = abs(ar - br)
            dc = min((bc - ac) % N, (ac - bc) % N)
            return dr + dc
        if self.kind == TopoKind.MRING_NCHAIN:
            dr = min((br - ar) % M, (ar - br) % M)
            dc = abs(ac - bc)
            return dr + dc
        if self.kind == TopoKind.RING:
            delta = abs(bc - ac)
            return min(delta, N - delta)
        if self.kind == TopoKind.CHAIN:
            return abs(bc - ac)
        return 0

    def route_intra(self, s_id: int, d_id: int) -> List[Tuple[int, int]]:
        if s_id == d_id:
            return []
        if self.kind == TopoKind.SWITCH:
            if s_id == -1 and d_id == -1:
                return []
            if s_id == -1:
                return [(-1, d_id)]
            if d_id == -1:
                return [(s_id, -1)]
            return [(s_id, -1), (-1, d_id)]
        if self.kind == TopoKind.ALL2ALL:
            if s_id == -1 and d_id == -1:
                return []
            if s_id == -1:
                return [(-1, d_id)]
            if d_id == -1:
                return [(s_id, -1)]
            return [(s_id, d_id)]

        M, N = self.shape
        (sr, sc) = self.to_rc(s_id)
        (dr, dc) = self.to_rc(d_id)

        hops: List[Tuple[int, int]] = []

        def id_of(r, c): return self.to_id(r % M, c % N)

        if self.kind in {TopoKind.MESH2D, TopoKind.TORUS2D, TopoKind.MCHAIN_NRING, TopoKind.MRING_NCHAIN}:
            r_path: List[int] = []
            if self.kind in {TopoKind.MESH2D, TopoKind.MCHAIN_NRING}:
                step = 1 if dr >= sr else -1
                for r in range(sr, dr, step):
                    r_path.append((r, sc))
                    hops.append((id_of(r, sc), id_of(r + step, sc)))
            else:  # row is ring (TORUS2D or MRING_NCHAIN)
                delta = (dr - sr) % M
                neg = (sr - dr) % M
                if delta <= neg:
                    for k in range(delta):
                        r = (sr + k) % M
                        hops.append((id_of(r, sc), id_of(r + 1, sc)))
                else:
                    for k in range(neg):
                        r = (sr - k) % M
                        hops.append((id_of(r, sc), id_of(r - 1, sc)))

            if self.kind in {TopoKind.MESH2D, TopoKind.MRING_NCHAIN}:
                step = 1 if dc >= sc else -1
                for c in range(sc, dc, step):
                    hops.append((id_of(dr, c), id_of(dr, c + step)))
            else:  # col is ring (TORUS2D or MCHAIN_NRING)
                delta = (dc - sc) % N
                neg = (sc - dc) % N
                if delta <= neg:
                    for k in range(delta):
                        c = (sc + k) % N
                        hops.append((id_of(dr, c), id_of(dr, c + 1)))
                else:
                    for k in range(neg):
                        c = (sc - k) % N
                        hops.append((id_of(dr, c), id_of(dr, c - 1)))

            return hops

        if self.kind == TopoKind.RING:
            N = self.shape[1]
            delta = (dc - sc) % N
            neg = (sc - dc) % N
            if delta <= neg:
                for k in range(delta):
                    c = (sc + k) % N
                    hops.append((self.to_id(0, c), self.to_id(0, (c + 1) % N)))
            else:
                for k in range(neg):
                    c = (sc - k) % N
                    hops.append((self.to_id(0, c), self.to_id(0, (c - 1) % N)))
            return hops

        if self.kind == TopoKind.CHAIN:
            step = 1 if dc >= sc else -1
            for c in range(sc, dc, step):
                hops.append((self.to_id(0, c), self.to_id(0, c + step)))
            return hops

        raise NotImplementedError(f"route_intra not implemented for {self.kind}")


def make_switch(
    N: int,
    *,
    hop_latency: float = 1.0,
    link_bandwidth: float = 1.0,
    switch_center_in_bw: Optional[float] = None,
    switch_center_out_bw: Optional[float] = None,
) -> Topology:
    return Topology(
        kind=TopoKind.SWITCH,
        shape=(1, N),
        hop_latency=hop_latency,
        link_bandwidth=link_bandwidth,
        switch_center_in_bw=switch_center_in_bw,
        switch_center_out_bw=switch_center_out_bw,
    )


def make_all2all(M: int, N: int, *, hop_latency: float = 1.0, link_bandwidth: float = 1.0) -> Topology:
    assert M * N >= 4, "ALL2ALL needs at least 4 nodes"

    def _mk_group(shape):
        Mx, Nx = shape
        S = Mx * Nx
        ids = list(range(S))
        g = {0: [], 1: [], 2: [], 3: []}
        for i in ids:
            g[i % 4].append((i // Nx, i % Nx))
        return g

    def _left_in(shape):
        return _mk_group(shape)[0]
    def _left_out(shape):
        return _mk_group(shape)[0]
    def _right_in(shape):
        return _mk_group(shape)[1]
    def _right_out(shape):
        return _mk_group(shape)[1]
    def _up_in(shape):
        return _mk_group(shape)[2]
    def _up_out(shape):
        return _mk_group(shape)[2]
    def _down_in(shape):
        return _mk_group(shape)[3]
    def _down_out(shape):
        return _mk_group(shape)[3]

    return Topology(
        kind=TopoKind.ALL2ALL, shape=(M, N), hop_latency=hop_latency, link_bandwidth=link_bandwidth,
        left_in=_left_in, left_out=_left_out,
        right_in=_right_in, right_out=_right_out,
        up_in=_up_in, up_out=_up_out,
        down_in=_down_in, down_out=_down_out,
    )


@dataclass
class Hierarchy:
    layers: List[Topology]
    port_spread: PortSpread = PortSpread.EVEN
    name: str = "default_noc_hierarchy"

    node_mapper: Optional[callable] = None  # f(node_id: int, layers: List[Topology]) -> List[Tuple[int,int]]
    energy_config: Optional["NocEnergyConfig"] = None

    def __str__(self) -> str:
        return str(self.name)

    @property
    def num_devices(self) -> int:
        n = 1
        for layer in self.layers:
            n *= layer.shape[0] * layer.shape[1]
        return n

    def coords_to_nid(self, coords: List[Tuple[int, int]]) -> int:
        assert len(coords) == len(self.layers), "coords must have one entry per layer"
        nid = 0
        stride = 1
        for (r, c), topo in zip(reversed(coords), reversed(self.layers)):
            M, N = topo.shape
            assert 0 <= r < M and 0 <= c < N
            k = r * N + c
            nid += k * stride
            stride *= (M * N)
        return nid

    def nid_to_coords(self, nid: int) -> List[Tuple[int, int]]:
        coords_rev: List[Tuple[int, int]] = []
        rem = int(nid)
        for topo in reversed(self.layers):
            M, N = topo.shape
            size = M * N
            k = rem % size
            rem //= size
            r = k // N
            c = k % N
            coords_rev.append((r, c))
        return list(reversed(coords_rev))

    def map_node(self, nid: int) -> List[Tuple[int, int]]:
        if self.node_mapper:
            return self.node_mapper(nid, self.layers)
        return self.nid_to_coords(nid)

    def first_diff_layer(self, s_coords: List[Tuple[int,int]], d_coords: List[Tuple[int,int]]) -> int:
        for i, (a, b) in enumerate(zip(s_coords, d_coords)):
            if a != b:
                return i
        return len(s_coords) - 1

    def ports_for_cross(self, topo: Topology, direction: str) -> List[int]:
        # direction in {"up_out","up_in","down_out","down_in","left_out","left_in","right_out","right_in"}
        return topo.ports(direction)

    def route(self, src: int, dst: int, bytes_value: int) -> List[Chain]:
        s_coords = self.map_node(src)
        d_coords = self.map_node(dst)
        log.debug("s_coords: %s, d_coords: %s", s_coords, d_coords)
        L = len(self.layers)
        chains: List[Chain] = [Chain(hops=[], bytes=bytes_value)]
        for ch in chains:
            ch.states_coords.append(list(s_coords))
        if self.layers[-1].kind == TopoKind.SWITCH:
            for ch in chains:
                init = list(ch.states_coords[-1])
                init[-1] = (-1, -1)
                ch.states_coords.append(init)

        start_layer = self.first_diff_layer(s_coords, d_coords)

        cur_start_ids = [self.layers[i].to_id(*s_coords[i]) for i in range(L)]

        def hop_dir(topo: Topology, u: int, v: int) -> str:
            (ur, uc) = topo.to_rc(u)
            (vr, vc) = topo.to_rc(v)
            M, N = topo.shape
            if ur != vr:
                if topo.kind in {TopoKind.TORUS2D, TopoKind.MRING_NCHAIN}:
                    return "down" if (vr == (ur - 1) % M) else "up"
                else:
                    return "up" if vr > ur else "down"
            else:
                if topo.kind in {TopoKind.TORUS2D, TopoKind.RING, TopoKind.MCHAIN_NRING}:
                    return "left" if (vc == (uc - 1) % N) else "right"
                else:
                    return "right" if vc > uc else "left"

        def port_sides(direction: str) -> tuple[str, str]:
            if direction == "down":
                return "down_out", "up_in"
            if direction == "up":
                return "up_out", "down_in"
            if direction == "right":
                return "right_out", "left_in"
            if direction == "left":
                return "left_out", "right_in"
            raise ValueError(f"Invalid direction: {direction}")


        def select_index(num: int, layer_idx: int, hop_idx: int) -> int:
            if num <= 0:
                return -1
            x = (int(src) * 1315423911) ^ (int(dst) * 2654435761) ^ (int(layer_idx) * 97) ^ int(hop_idx)
            if x < 0:
                x = -x
            return x % num

        def append_state(ch: Chain, snap: List[Tuple[int, int]]):
            if not ch.states_coords or ch.states_coords[-1] != snap:
                ch.states_coords.append(snap)

        for layer_idx in range(start_layer, L):
            topo = self.layers[layer_idx]
            s_id = cur_start_ids[layer_idx]
            d_id = self.layers[layer_idx].to_id(*d_coords[layer_idx])

            outer_hops = topo.route_intra(s_id, d_id)
            for ch in chains:
                for (u, v) in outer_hops:
                    ch.hops.append((layer_idx, u, v))

            if layer_idx < L - 1:
                inner_topo = self.layers[layer_idx + 1]

                last_snapshot = None
                for hop_idx, (u, v) in enumerate(outer_hops):
                    direction = hop_dir(topo, u, v)
                    out_side, in_side = port_sides(direction)
                    out_ports_outer = topo.ports(out_side)
                    in_ports_inner = inner_topo.ports(in_side)
                    out_ports_inner = inner_topo.ports(out_side)
                    K = min(len(out_ports_outer), len(in_ports_inner), len(out_ports_inner) if out_ports_inner else len(in_ports_inner))
                    if K <= 0:
                        continue
                    sel = select_index(K, layer_idx, hop_idx)
                    out_id = out_ports_outer[sel]
                    in_id = in_ports_inner[sel]
                    inner_out_id = out_ports_inner[sel] if out_ports_inner else in_id

                    inner_cur = cur_start_ids[layer_idx + 1]
                    if inner_cur != inner_out_id:
                        inner_steps_to_out = inner_topo.route_intra(inner_cur, inner_out_id)
                        for ch in chains:
                            snap_base = list(ch.states_coords[-1]) if last_snapshot is None else list(last_snapshot)
                            for (uu, vv) in inner_steps_to_out:
                                ch.hops.append((layer_idx + 1, uu, vv))
                                if self.layers[-1].kind == TopoKind.SWITCH:
                                    vr2, vc2 = self.layers[layer_idx + 1].to_rc(vv) if vv != -1 else (-1, -1)
                                    snap_step = list(snap_base)
                                    snap_step[layer_idx + 1] = (vr2, vc2)

                                    append_state(ch, snap_step)
                                    snap_base = snap_step
                                else:
                                    ll_topo = self.layers[-1]
                                    ll_dir = hop_dir(ll_topo, uu, vv)
                                    ll_out_side, ll_in_side = port_sides(ll_dir)
                                    ll_out_ports_outer = inner_topo.ports(ll_out_side)
                                    ll_in_ports_inner = ll_topo.ports(ll_in_side)
                                    ll_out_ports_inner = ll_topo.ports(ll_out_side)
                                    ll_K = min(len(ll_out_ports_outer), len(ll_in_ports_inner), len(ll_out_ports_inner) if ll_out_ports_inner else len(ll_in_ports_inner))
                                    if ll_K <= 0:
                                        continue
                                    ll_sel = select_index(ll_K, layer_idx+1, hop_idx)
                                    ll_out_id = ll_out_ports_outer[ll_sel]
                                    ll_in_id = ll_in_ports_inner[ll_sel]
                                    ll_inner_out_id = ll_out_ports_inner[ll_sel] if ll_out_ports_inner else ll_in_id
                                    ll_inner_cur = cur_start_ids[-1]
                                    if ll_inner_cur != ll_inner_out_id:
                                        ll_inner_steps_to_out = ll_topo.route_intra(ll_inner_cur, ll_inner_out_id)
                                        for (uuu, vvv) in ll_inner_steps_to_out:
                                            ch.hops.append((-1, uuu, vvv))
                                            vr3, vc3 = self.layers[-1].to_rc(vvv) if vvv != -1 else (-1, -1)
                                            snap_step2 = list(snap_base)
                                            snap_step2[-1] = (vr3, vc3)
                                            append_state(ch, snap_step2)
                                            snap_base = snap_step2
                                    snap_step3 = list(snap_base)
                                    snap_step3[layer_idx + 1] = self.layers[layer_idx + 1].to_rc(vv) if vv != -1 else (-1, -1)
                                    snap_step3[-1] = self.layers[-1].to_rc(ll_in_id) if ll_in_id != -1 else (-1, -1)
                                    append_state(ch, snap_step3)
                                    if ll_in_id != vv:
                                        ll_steps_to_outer = ll_topo.route_intra(ll_in_id, vv)
                                        for (uuu, vvv) in ll_steps_to_outer:
                                            ch.hops.append((-1, uuu, vvv))
                                            vr3, vc3 = self.layers[-1].to_rc(vvv) if vvv != -1 else (-1, -1)
                                            snap_step4 = list(snap_step3)
                                            snap_step4[-1] = (vr3, vc3)
                                            append_state(ch, snap_step4)
                                            snap_base = snap_step4
                                    cur_start_ids[-1] = ll_inner_out_id
                            last_snapshot = snap_base
                        cur_start_ids[layer_idx + 1] = inner_out_id

                    for ch in chains:
                        ch.hops.append((layer_idx, out_id, out_id))
                        ch.hops.append((layer_idx + 1, in_id, in_id))
                        ur, uc = self.layers[layer_idx].to_rc(u) if u != -1 else (-1, -1)
                        ior, ioc = self.layers[layer_idx + 1].to_rc(inner_out_id) if inner_out_id != -1 else (-1, -1)
                        prev = list(ch.states_coords[-1]) if last_snapshot is None else list(last_snapshot)
                        snap_out = list(prev)
                        snap_out[layer_idx] = (ur, uc)
                        snap_out[layer_idx + 1] = (ior, ioc)
                        append_state(ch, snap_out)
                        last_snapshot = snap_out
                        vr, vc = self.layers[layer_idx].to_rc(v) if v != -1 else (-1, -1)
                        inr, inc = self.layers[layer_idx + 1].to_rc(in_id) if in_id != -1 else (-1, -1)
                        snap_in = list(last_snapshot)
                        snap_in[layer_idx] = (vr, vc)
                        snap_in[layer_idx + 1] = (inr, inc)
                        if self.layers[-1].kind == TopoKind.SWITCH:
                            append_state(ch, snap_in)
                        else:
                            ll_in_ports_inner = self.layers[-1].ports(in_side)
                            ll_sel = select_index(len(ll_in_ports_inner), -1, hop_idx)
                            ll_in_id = ll_in_ports_inner[ll_sel]
                            snap_in[-1] = self.layers[-1].to_rc(ll_in_id)
                            append_state(ch, snap_in)
                            cur_start_ids[-1] = ll_in_id
                        last_snapshot = snap_in
                    cur_start_ids[layer_idx + 1] = in_id

                    inner_cur = cur_start_ids[layer_idx + 1]
                    if hop_idx < len(outer_hops) - 1:
                        next_u, next_v = outer_hops[hop_idx + 1]
                        next_dir = hop_dir(topo, next_u, next_v)
                        next_out_side, _ = port_sides(next_dir)
                        next_out_ports_inner = inner_topo.ports(next_out_side)
                        if next_out_ports_inner:
                            sel_next = select_index(len(next_out_ports_inner), layer_idx, hop_idx + 1)
                            inner_out_next = next_out_ports_inner[sel_next]
                        else:
                            inner_out_next = inner_cur
                        inner_steps = inner_topo.route_intra(inner_cur, inner_out_next)
                        for ch in chains:
                            snap_base = list(last_snapshot)
                            for (uu, vv) in inner_steps:
                                ch.hops.append((layer_idx + 1, uu, vv))
                                if self.layers[-1].kind == TopoKind.SWITCH:
                                    vr2, vc2 = self.layers[layer_idx + 1].to_rc(vv) if vv != -1 else (-1, -1)
                                    snap_step = list(snap_base)
                                    snap_step[layer_idx + 1] = (vr2, vc2)
                                    append_state(ch, snap_step)
                                    snap_base = snap_step
                                else:
                                    ll_topo = self.layers[-1]
                                    ll_dir = hop_dir(ll_topo, uu, vv)
                                    ll_out_side, ll_in_side = port_sides(ll_dir)
                                    ll_out_ports_outer = inner_topo.ports(ll_out_side)
                                    ll_in_ports_inner = ll_topo.ports(ll_in_side)
                                    ll_out_ports_inner = ll_topo.ports(ll_out_side)
                                    ll_K = min(len(ll_out_ports_outer), len(ll_in_ports_inner), len(ll_out_ports_inner) if ll_out_ports_inner else len(ll_in_ports_inner))
                                    if ll_K <= 0:
                                        continue
                                    ll_sel = select_index(ll_K, layer_idx+1, hop_idx)
                                    ll_out_id = ll_out_ports_outer[ll_sel]
                                    ll_in_id = ll_in_ports_inner[ll_sel]
                                    ll_inner_out_id = ll_out_ports_inner[ll_sel] if ll_out_ports_inner else ll_in_id
                                    ll_inner_cur = cur_start_ids[-1]
                                    if ll_inner_cur != ll_inner_out_id:
                                        ll_inner_steps_to_out = ll_topo.route_intra(ll_inner_cur, ll_inner_out_id)
                                        for (uuu, vvv) in ll_inner_steps_to_out:
                                            ch.hops.append((-1, uuu, vvv))
                                            vr3, vc3 = self.layers[-1].to_rc(vvv) if vvv != -1 else (-1, -1)
                                            snap_step2 = list(snap_base)
                                            snap_step2[-1] = (vr3, vc3)
                                            append_state(ch, snap_step2)
                                            snap_base = snap_step2
                                    snap_step3 = list(snap_base)
                                    snap_step3[layer_idx + 1] = self.layers[layer_idx + 1].to_rc(vv) if vv != -1 else (-1, -1)
                                    snap_step3[-1] = self.layers[-1].to_rc(ll_in_id) if ll_in_id != -1 else (-1, -1)
                                    append_state(ch, snap_step3)
                                    if ll_in_id != vv:
                                        ll_steps_to_outer = ll_topo.route_intra(ll_in_id, vv)
                                        for (uuu, vvv) in ll_steps_to_outer:
                                            ch.hops.append((-1, uuu, vvv))
                                            vr3, vc3 = self.layers[-1].to_rc(vvv) if vvv != -1 else (-1, -1)
                                            snap_step4 = list(snap_step3)
                                            snap_step4[-1] = (vr3, vc3)
                                            append_state(ch, snap_step4)
                                            snap_base = snap_step4
                                    cur_start_ids[-1] = ll_inner_out_id
                        cur_start_ids[layer_idx + 1] = inner_out_next
                        last_snapshot = chains[0].states_coords[-1]
                    else:
                        inner_target = inner_topo.to_id(*d_coords[layer_idx + 1])
                        inner_steps = inner_topo.route_intra(inner_cur, inner_target)
                        for ch in chains:
                            snap_base = list(last_snapshot)
                            for (uu, vv) in inner_steps:
                                ch.hops.append((layer_idx + 1, uu, vv))
                                if self.layers[-1].kind == TopoKind.SWITCH:
                                    vr2, vc2 = self.layers[layer_idx + 1].to_rc(vv) if vv != -1 else (-1, -1)
                                    snap_step = list(snap_base)
                                    snap_step[layer_idx + 1] = (vr2, vc2)
                                    append_state(ch, snap_step)
                                    snap_base = snap_step
                                else:
                                    ll_topo = self.layers[-1]
                                    ll_dir = hop_dir(ll_topo, uu, vv)
                                    ll_out_side, ll_in_side = port_sides(ll_dir)
                                    ll_out_ports_outer = inner_topo.ports(ll_out_side)
                                    ll_in_ports_inner = ll_topo.ports(ll_in_side)
                                    ll_out_ports_inner = ll_topo.ports(ll_out_side)
                                    ll_K = min(len(ll_out_ports_outer), len(ll_in_ports_inner), len(ll_out_ports_inner) if ll_out_ports_inner else len(ll_in_ports_inner))
                                    if ll_K <= 0:
                                        continue
                                    ll_sel = select_index(ll_K, layer_idx+1, hop_idx)
                                    ll_out_id = ll_out_ports_outer[ll_sel]
                                    ll_in_id = ll_in_ports_inner[ll_sel]
                                    ll_inner_out_id = ll_out_ports_inner[ll_sel] if ll_out_ports_inner else ll_in_id
                                    ll_inner_cur = cur_start_ids[-1]
                                    if ll_inner_cur != ll_inner_out_id:
                                        ll_inner_steps_to_out = ll_topo.route_intra(ll_inner_cur, ll_inner_out_id)
                                        for (uuu, vvv) in ll_inner_steps_to_out:
                                            ch.hops.append((-1, uuu, vvv))
                                            vr3, vc3 = self.layers[-1].to_rc(vvv) if vvv != -1 else (-1, -1)
                                            snap_step2 = list(snap_base)
                                            snap_step2[-1] = (vr3, vc3)
                                            append_state(ch, snap_step2)
                                            snap_base = snap_step2
                                    snap_step3 = list(snap_base)
                                    snap_step3[layer_idx + 1] = self.layers[layer_idx + 1].to_rc(vv) if vv != -1 else (-1, -1)
                                    snap_step3[-1] = self.layers[-1].to_rc(ll_in_id) if ll_in_id != -1 else (-1, -1)
                                    append_state(ch, snap_step3)
                                    if ll_in_id != vv:
                                        ll_steps_to_outer = ll_topo.route_intra(ll_in_id, vv)
                                        for (uuu, vvv) in ll_steps_to_outer:
                                            ch.hops.append((-1, uuu, vvv))
                                            vr3, vc3 = self.layers[-1].to_rc(vvv) if vvv != -1 else (-1, -1)
                                            snap_step4 = list(snap_step3)
                                            snap_step4[-1] = (vr3, vc3)
                                            append_state(ch, snap_step4)
                                            snap_base = snap_step4
                                    cur_start_ids[-1] = ll_inner_out_id
                        cur_start_ids[layer_idx + 1] = inner_target
                        last_snapshot = chains[0].states_coords[-1]


        for ch in chains:
            if ch.states_coords:
                last = ch.states_coords[-1]
                target = list(d_coords)
                if last[-1] != target[-1]:
                    if self.layers[-1].kind == TopoKind.SWITCH:
                        final_snap = list(last)
                        final_snap[-1] = target[-1]
                        if final_snap != last:
                            ch.states_coords.append(final_snap)
                    else:
                        self_id = self.layers[-1].to_id(*last[-1])
                        target_id = self.layers[-1].to_id(*target[-1])
                        final_steps = self.layers[-1].route_intra(self_id, target_id)
                        for (uu, vv) in final_steps:
                            ch.hops.append((L - 1, uu, vv))
                            vr, vc = self.layers[-1].to_rc(vv) if vv != -1 else (-1, -1)
                            final_snap = list(ch.states_coords[-1])
                            final_snap[-1] = (vr, vc)
                            ch.states_coords.append(final_snap)

        return chains


def _build_extended_indexer(h: Hierarchy):
    layers = h.layers
    L = len(layers)
    assert L >= 1, "the hierarchy needs at least one layer"

    base_sizes = []
    for i, topo in enumerate(reversed(layers)):
        M, N = topo.shape
        base_sizes.append(M * N)
    base_sizes = list(reversed(base_sizes))

    l1_extra = 1
    ext_layer_sizes = base_sizes[:-1] + [base_sizes[-1] + l1_extra]

    strides = [1] * L
    for i in range(L - 2, -1, -1):
        strides[i] = strides[i + 1] * ext_layer_sizes[i + 1]

    ext_size = 1
    for s in ext_layer_sizes:
        ext_size *= s

    def coords_to_ext_id(coords: list[tuple[int, int]]) -> int:
        assert len(coords) == L
        eid = 0
        for li in range(L):
            r, c = coords[li]
            M, N = layers[li].shape
            if li == L - 1 and (r, c) == (-1, -1):
                k = base_sizes[-1]
            else:
                k = r * N + c
            eid += k * strides[li]
        return eid

    def ext_id_to_coords(eid: int) -> list[tuple[int, int]]:
        rem = int(eid)
        coords_rev: list[tuple[int, int]] = []
        for li in range(L - 1, -1, -1):
            topo = layers[li]
            M, N = topo.shape
            size_li = base_sizes[li] + (1 if (li == L - 1) else 0)
            k = rem % size_li
            rem //= size_li
            if li == L - 1 and k == base_sizes[li]:
                coords_rev.append((-1, -1))
            else:
                coords_rev.append((k // N, k % N))
        return list(reversed(coords_rev))

    anchor_token = (-1, -1)
    return ext_size, coords_to_ext_id, ext_id_to_coords, anchor_token


def _neighbors_2d(kind: TopoKind, M: int, N: int):
    edges: list[tuple[int, int, str]] = []
    def id_of(r: int, c: int) -> int:
        return r * N + c
    if kind == TopoKind.ALL2ALL:
        for u in range(M * N):
            for v in range(M * N):
                if u != v:
                    edges.append((u, v, "direct"))
        return edges
    if kind == TopoKind.MESH2D:
        for r in range(M):
            for c in range(N):
                if r + 1 < M:
                    edges.append((id_of(r, c), id_of(r + 1, c), "down"))
                    edges.append((id_of(r + 1, c), id_of(r, c), "up"))
                if c + 1 < N:
                    edges.append((id_of(r, c), id_of(r, c + 1), "right"))
                    edges.append((id_of(r, c + 1), id_of(r, c), "left"))
        return edges
    if kind == TopoKind.TORUS2D:
        for r in range(M):
            for c in range(N):
                edges.append((id_of(r, c), id_of((r + 1) % M, c), "down"))
                edges.append((id_of(r, c), id_of((r - 1) % M, c), "up"))
                edges.append((id_of(r, c), id_of(r, (c + 1) % N), "right"))
                edges.append((id_of(r, c), id_of(r, (c - 1) % N), "left"))
        return edges
    if kind == TopoKind.MCHAIN_NRING:
        for r in range(M):
            for c in range(N):
                if r + 1 < M:
                    edges.append((id_of(r, c), id_of(r + 1, c), "down"))
                if r - 1 >= 0:
                    edges.append((id_of(r, c), id_of(r - 1, c), "up"))
                edges.append((id_of(r, c), id_of(r, (c + 1) % N), "right"))
                edges.append((id_of(r, c), id_of(r, (c - 1) % N), "left"))
        return edges
    if kind == TopoKind.MRING_NCHAIN:
        for r in range(M):
            for c in range(N):
                edges.append((id_of(r, c), id_of((r + 1) % M, c), "down"))
                edges.append((id_of(r, c), id_of((r - 1) % M, c), "up"))
                if c + 1 < N:
                    edges.append((id_of(r, c), id_of(r, c + 1), "right"))
                if c - 1 >= 0:
                    edges.append((id_of(r, c), id_of(r, c - 1), "left"))
        return edges
    if kind == TopoKind.RING:
        assert M == 1
        for c in range(N):
            edges.append((id_of(0, c), id_of(0, (c + 1) % N), "right"))
            edges.append((id_of(0, c), id_of(0, (c - 1) % N), "left"))
        return edges
    if kind == TopoKind.CHAIN:
        assert M == 1
        for c in range(N - 1):
            edges.append((id_of(0, c), id_of(0, c + 1), "right"))
            edges.append((id_of(0, c + 1), id_of(0, c), "left"))
        return edges
    return edges


def _side_map(direction: str) -> tuple[str, str]:
    if direction == "down":
        return "down_out", "up_in"
    if direction == "up":
        return "up_out", "down_in"
    if direction == "right":
        return "right_out", "left_in"
    if direction == "left":
        return "left_out", "right_in"
    if direction == "direct":
        return "right_out", "left_in"
    raise ValueError(f"invalid direction {direction}")


def build_extended_bandwidth_matrix(h: Hierarchy) -> np.ndarray:
    L = len(h.layers)
    assert L >= 1
    ext_size, coords2eid, _, anchor = _build_extended_indexer(h)
    bw = np.zeros((ext_size, ext_size), dtype=np.float64)

    def with_coords(li: int, k: int) -> tuple[int, int]:
        topo = h.layers[li]
        M, N = topo.shape
        return (k // N, k % N)

    def iter_outer_coords():
        if L == 1:
            yield []
            return
        # L>=2
        ranges = []
        for topo in h.layers[:-1]:
            Mx, Nx = topo.shape
            ranges.append([(r, c) for r in range(Mx) for c in range(Nx)])
        def rec(idx, acc):
            if idx == len(ranges):
                yield list(acc)
            else:
                for v in ranges[idx]:
                    acc.append(v)
                    yield from rec(idx + 1, acc)
                    acc.pop()
        yield from rec(0, [])
    # L1: switch
    if h.layers[-1].kind == TopoKind.SWITCH:
        L1 = h.layers[-1]
        M1, N1 = L1.shape
        outer_sizes = []
        for topo in h.layers[:-1]:
            Mx, Nx = topo.shape
            outer_sizes.append(Mx * Nx)

        center_bw = float(
            (L1.switch_center_in_bw if L1.switch_center_in_bw is not None else 0.0)
            + (L1.switch_center_out_bw if L1.switch_center_out_bw is not None else 0.0)
        )
        
        for outer in iter_outer_coords():
            for p in range(N1):  # M1==1
                src_coords = list(outer) + [(0, p)]
                cen_coords = list(outer) + [anchor]
                a = coords2eid(src_coords)
                b = coords2eid(cen_coords)
                bw[a, b] = max(bw[a, b], float(L1.link_bandwidth))
                bw[b, a] = max(bw[b, a], float(L1.link_bandwidth))
            if center_bw > 0.0:
                c = coords2eid(list(outer) + [anchor])
                bw[c, c] = max(bw[c, c], center_bw)
    else:
        assert h.layers[-1].kind in {TopoKind.MESH2D, TopoKind.TORUS2D, TopoKind.RING, TopoKind.CHAIN, TopoKind.MCHAIN_NRING, TopoKind.MRING_NCHAIN, TopoKind.ALL2ALL}
        L1 = h.layers[-1]
        M1, N1 = L1.shape
        edges1 = _neighbors_2d(L1.kind, M1, N1)
        for outer in iter_outer_coords():
            for (u, v, _dir) in edges1:
                ur, uc = with_coords(-1, u)
                vr, vc = with_coords(-1, v)
                coords_a = list(outer) + [(ur, uc)]
                coords_b = list(outer) + [(vr, vc)]
                a = coords2eid(coords_a)
                b = coords2eid(coords_b)
                bw[a, b] = max(bw[a, b], float(L1.link_bandwidth))
                
    if L >= 2:
        L2 = h.layers[-2]
        if L2.kind in {TopoKind.MESH2D, TopoKind.TORUS2D, TopoKind.RING, TopoKind.CHAIN, TopoKind.MCHAIN_NRING, TopoKind.MRING_NCHAIN}:
            M2, N2 = L2.shape
            edges2 = _neighbors_2d(L2.kind, M2, N2)
            if L == 2:
                outer3 = [()]
            else:
                L3 = h.layers[-3]
                M3, N3 = L3.shape
                outer3 = [(r3, c3) for r3 in range(M3) for c3 in range(N3)]
            for oc in outer3:
                for (u, v, _dir) in edges2:
                    ur, uc = with_coords(-2, u)
                    vr, vc = with_coords(-2, v)
                    if h.layers[-1].kind == TopoKind.SWITCH:
                        if L == 2:
                            coords_a = [(ur, uc), anchor]
                            coords_b = [(vr, vc), anchor]
                        else:  # L == 3
                            coords_a = [oc, (ur, uc), anchor]
                            coords_b = [oc, (vr, vc), anchor]
                        a = coords2eid(coords_a)
                        b = coords2eid(coords_b)
                        bw[a, b] = max(bw[a, b], float(L2.link_bandwidth))
                    else:
                        out_side, in_side = _side_map(_dir)
                        out_ports = L1.ports(out_side)
                        in_ports = L1.ports(in_side)
                        K = min(len(out_ports), len(in_ports))
                        for k in range(K):
                            or1, oc1 = L1.to_rc(out_ports[k]) if out_ports[k] != -1 else (-1, -1)
                            ir1, ic1 = L1.to_rc(in_ports[k]) if in_ports[k] != -1 else (-1, -1)
                            if L == 2:
                                coords_a = [(ur, uc), (or1, oc1)]
                                coords_b = [(vr, vc), (ir1, ic1)]
                            else:  # L == 3
                                coords_a = [oc, (ur, uc), (or1, oc1)]
                                coords_b = [oc, (vr, vc), (ir1, ic1)]
                            a = coords2eid(coords_a)
                            b = coords2eid(coords_b)
                            bw[a, b] = max(bw[a, b], float(L2.link_bandwidth))

    if L >= 3:
        L3 = h.layers[-3]
        L2 = h.layers[-2]
        M3, N3 = L3.shape
        edges3 = _neighbors_2d(L3.kind, M3, N3)
        for (u, v, direction) in edges3:
            ur3, uc3 = with_coords(-3, u)
            vr3, vc3 = with_coords(-3, v)
            out_side, in_side = _side_map(direction)
            out_ports = L2.ports(out_side)
            in_ports = L2.ports(in_side)
            K = min(len(out_ports), len(in_ports))
            for k in range(K):
                or2, oc2 = L2.to_rc(out_ports[k]) if out_ports[k] != -1 else (-1, -1)
                ir2, ic2 = L2.to_rc(in_ports[k]) if in_ports[k] != -1 else (-1, -1)
                if h.layers[-1].kind == TopoKind.SWITCH:
                    a = coords2eid([(ur3, uc3), (or2, oc2), anchor])
                    b = coords2eid([(vr3, vc3), (ir2, ic2), anchor])
                    bw[a, b] = max(bw[a, b], float(L3.link_bandwidth))
                else:
                    L1 = h.layers[-1]
                    out_side1, in_side1 = _side_map(direction)
                    out_ports1 = L1.ports(out_side1)
                    in_ports1 = L1.ports(in_side1)
                    K1 = min(len(out_ports1), len(in_ports1))
                    for k1 in range(K1):
                        or1, oc1 = L1.to_rc(out_ports1[k1]) if out_ports1[k1] != -1 else (-1, -1)
                        ir1, ic1 = L1.to_rc(in_ports1[k1]) if in_ports1[k1] != -1 else (-1, -1)
                        a = coords2eid([(ur3, uc3), (or2, oc2), (or1, oc1)])
                        b = coords2eid([(vr3, vc3), (ir2, ic2), (ir1, ic1)])
                        bw[a, b] = max(bw[a, b], float(L3.link_bandwidth))

    return bw


def build_extended_traffic_matrix(tm: "TrafficMatrix", h: Hierarchy) -> tuple[np.ndarray, float]:
    ext_size, coords2eid, _, anchor = _build_extended_indexer(h)
    traffic = np.zeros((ext_size, ext_size), dtype=np.float64)

    flat = tm.counts
    nz = np.nonzero(flat)
    max_hop_latency = 0.0
    for s, d in zip(nz[0], nz[1]):
        val = int(flat[s, d])
        if val <= 0 or s == d:
            continue
        chains = h.route(s, d, val)
        for ch in chains:
            hops_lat = 0.0
            for i in range(1, len(ch.states_coords)):
                prev = ch.states_coords[i - 1]
                cur = ch.states_coords[i]
                layer_idx = None
                for li, (a, b) in enumerate(zip(prev, cur)):
                    if a != b:
                        layer_idx = li
                        break
                if layer_idx is None:
                    continue
                a_eid = coords2eid(prev)
                b_eid = coords2eid(cur)
                traffic[a_eid, b_eid] += float(ch.bytes)
                hops_lat += float(h.layers[layer_idx].hop_latency)
                if layer_idx == len(h.layers) - 1 and h.layers[-1].kind == TopoKind.SWITCH:
                    if prev[-1] == anchor or cur[-1] == anchor:
                        c_eid = coords2eid(list(cur[:-1]) + [anchor])
                        traffic[c_eid, c_eid] += float(ch.bytes)
            if hops_lat > max_hop_latency:
                max_hop_latency = hops_lat

    return traffic, max_hop_latency


def get_total_traffic_bytes(traffic_mats: list) -> float:
    if not traffic_mats:
        return 0.0
    total = traffic_mats[0].copy()
    for mat in traffic_mats[1:]:
        total += mat
    return float(np.sum(total))


def build_extended_traffic_matrix_switch_only(tm: "TrafficMatrix", h: Hierarchy) -> tuple[np.ndarray, float]:
    for topo in h.layers:
        if topo.kind != TopoKind.SWITCH:
            raise ValueError("build_extended_traffic_matrix_switch_only supports SWITCH layers only")

    ext_size, coords2eid, _, anchors = _build_extended_indexer_switch_only(h)
    traffic = np.zeros((ext_size, ext_size), dtype=np.float64)

    flat = tm.counts
    nz = np.nonzero(flat)
    max_hop_latency = 0.0

    for s, d in zip(nz[0], nz[1]):
        val = int(flat[s, d])
        if val <= 0 or s == d:
            continue
        chains = h.route(int(s), int(d), int(val))
        for ch in chains:
            hops_lat = 0.0
            for i in range(1, len(ch.states_coords)):
                prev = ch.states_coords[i - 1]
                cur  = ch.states_coords[i]
                layer_idx = None
                for li, (a, b) in enumerate(zip(prev, cur)):
                    if a != b:
                        layer_idx = li; break
                if layer_idx is None:
                    continue
                L = len(h.layers)
                prev_norm = [anchors[li] if li != layer_idx else prev[li] for li in range(L)]
                cur_norm  = [anchors[li] if li != layer_idx else cur[li]  for li in range(L)]
                a_eid = coords2eid(prev_norm)
                b_eid = coords2eid(cur_norm)
                traffic[a_eid, b_eid] += float(ch.bytes)
                hops_lat += float(h.layers[layer_idx].hop_latency)

            if hops_lat > max_hop_latency:
                max_hop_latency = hops_lat

    return traffic, max_hop_latency


def _build_extended_indexer_switch_only(h: Hierarchy):
    assert len(h.layers) >= 1, "the hierarchy needs at least one layer"
    for topo in h.layers:
        if topo.kind != TopoKind.SWITCH:
            raise ValueError("this indexer supports SWITCH layers only")

    L = len(h.layers)
    base_sizes = [(topo.shape[0] * topo.shape[1]) for topo in h.layers]
    ext_layer_sizes = [s + 1 for s in base_sizes]

    strides = [1] * L
    for i in range(L - 2, -1, -1):
        strides[i] = strides[i + 1] * ext_layer_sizes[i + 1]

    ext_size = 1
    for s in ext_layer_sizes:
        ext_size *= s

    def _coords_to_k(li: int, rc: tuple[int, int]) -> int:
        topo = h.layers[li]
        M, N = topo.shape
        if rc == (-1, -1):
            return base_sizes[li]
        (r, c) = rc
        return r * N + c

    def coords_to_ext_id(coords: list[tuple[int, int]]) -> int:
        assert len(coords) == L
        eid = 0
        for li in range(L):
            k = _coords_to_k(li, coords[li])
            eid += k * strides[li]
        return eid

    def ext_id_to_coords(eid: int) -> list[tuple[int, int]]:
        rem = int(eid)
        coords_rev: list[tuple[int, int]] = []
        for li in range(L - 1, -1, -1):
            size_li = base_sizes[li] + 1  # +1 for anchor
            k = rem % size_li
            rem //= size_li
            if k == base_sizes[li]:
                coords_rev.append((-1, -1))
            else:
                N = h.layers[li].shape[1]
                coords_rev.append((k // N, k % N))
        return list(reversed(coords_rev))

    anchors = [(-1, -1) for _ in range(L)]
    return ext_size, coords_to_ext_id, ext_id_to_coords, anchors


def build_extended_bandwidth_matrix_switch_only(h: Hierarchy) -> np.ndarray:
    for topo in h.layers:
        if topo.kind != TopoKind.SWITCH:
            raise ValueError("build_extended_bandwidth_matrix_switch_only supports SWITCH layers only")

    L = len(h.layers)
    ext_size, coords2eid, _, anchors = _build_extended_indexer_switch_only(h)
    bw = np.zeros((ext_size, ext_size), dtype=np.float64)

    def iter_prefix_coords(upto_exclusive: int):
        if upto_exclusive <= 0:
            yield []
            return
        ranges = []
        for li in range(upto_exclusive):
            topo = h.layers[li]
            ranges.append([anchors[li]])
        def rec(idx, acc):
            if idx == len(ranges):
                yield list(acc); return
            for v in ranges[idx]:
                acc.append(v)
                yield from rec(idx + 1, acc)
                acc.pop()
        yield from rec(0, [])

    for li in range(L):
        topo = h.layers[li]
        M, N = topo.shape
        center_loop_bw = float(
            (topo.switch_center_in_bw or 0.0) + (topo.switch_center_out_bw or 0.0)
        )
        for prefix in iter_prefix_coords(li):
            center_coords = list(prefix) + [anchors[li]] + anchors[li+1:]
            center_eid = coords2eid(center_coords)
            for p in range(N):  # M==1
                port_coords = list(prefix) + [(0, p)] + anchors[li+1:]
                port_eid = coords2eid(port_coords)
                bw[port_eid, center_eid] = max(bw[port_eid, center_eid], float(topo.link_bandwidth))
                bw[center_eid, port_eid] = max(bw[center_eid, port_eid], float(topo.link_bandwidth))
            if center_loop_bw > 0.0:
                bw[center_eid, center_eid] = max(bw[center_eid, center_eid], center_loop_bw)

    return bw


def get_extend_max_routes_with_traffic(
    tm: "TrafficMatrix",
    h: Hierarchy,
    dump_perf_log: bool = True,
) -> tuple[float, float, float, np.ndarray | None]:
    if not dump_perf_log:
        hop_time, ext_max, overall_time = get_extend_max_routes_with_traffic(tm, h)

        return float(hop_time), float(ext_max), float(overall_time), None

    if all(t.kind == TopoKind.SWITCH for t in h.layers):
        traffic, hop_time = build_extended_traffic_matrix_switch_only(tm, h)

        _, _, extid2coords, _anchors = _build_extended_indexer_switch_only(h)
        bw = np.zeros_like(traffic, dtype=np.float64)
        nz_src, nz_dst = np.nonzero(traffic)
        for i, j in zip(nz_src.tolist(), nz_dst.tolist()):
            if float(traffic[i, j]) <= 0.0:
                continue
            ci = extid2coords(int(i))
            cj = extid2coords(int(j))
            layer_idx = None
            for li, (a, b) in enumerate(zip(ci, cj)):
                if a != b:
                    layer_idx = li
                    break
            if layer_idx is None:
                loop_bw = 0.0
                for li, rc in enumerate(ci):
                    if rc == (-1, -1):
                        topo = h.layers[li]
                        loop_bw = max(loop_bw, float((topo.switch_center_in_bw or 0.0) + (topo.switch_center_out_bw or 0.0)))
                if loop_bw > 0.0:
                    bw[i, j] = max(bw[i, j], loop_bw)
                continue
            hop_bw = float(h.layers[layer_idx].link_bandwidth)
            if hop_bw > 0.0:
                bw[i, j] = max(bw[i, j], hop_bw)

        with np.errstate(divide='ignore', invalid='ignore'):
            ratio = np.where(bw > 0.0, traffic / bw, -np.inf)

        if ratio.size == 0 or not np.isfinite(np.max(ratio)):
            log.debug("[extended/switch-only] traffic matrix is empty (no inter-node comm); returning (0,0,0)")
            return float(hop_time), 0.0, float(hop_time), traffic

        flat_idx = int(np.nanargmax(ratio))
        i_star, j_star = divmod(flat_idx, ratio.shape[1])
        ext_max = float(ratio[i_star, j_star]) if np.isfinite(ratio[i_star, j_star]) else 0.0
        src_coords = extid2coords(int(i_star))
        dst_coords = extid2coords(int(j_star))
        overall_time = float(hop_time) + ext_max

    else:
        bw = build_extended_bandwidth_matrix(h)
        traffic, hop_time = build_extended_traffic_matrix(tm, h)
        with np.errstate(divide='ignore', invalid='ignore'):
            ratio = np.where(bw > 0.0, traffic / bw, -np.inf)
        ext_max = 0.0
        if ratio.size > 0:
            flat_idx = int(np.nanargmax(ratio))
            i, j = divmod(flat_idx, ratio.shape[1])
            ext_max = float(ratio[i, j]) if np.isfinite(ratio[i, j]) else 0.0
            ext_size, _, extid2coords, anchor = _build_extended_indexer(h)
            src_coords = extid2coords(i)
            dst_coords = extid2coords(j)
            log.info("[extended] max_link_time:")
            log.info("  i->j: %s -> %s time_s: %.6g", i, j, float(ext_max))
            log.info("  src_coords: %s  dst_coords: %s", src_coords, dst_coords)
            log.info("  bytes: %.0f bw: %.0f", float(traffic[i, j]), float(bw[i, j]))
            log.info("  hop_time_s: %.6g total_s: %.6g", float(hop_time), float(hop_time) + ext_max)
        else:
            log.error("[extended] empty matrices")
        overall_time = hop_time + ext_max

    return float(hop_time), float(ext_max), float(overall_time), traffic
