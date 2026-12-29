from __future__ import annotations

from typing import Iterable
from typing import Optional
from typing import Tuple
import json
from functools import lru_cache
import numpy as np
import os


class TrafficMatrix:
    __slots__ = ("N", "counts")

    def __init__(self, N: int = 256):
        self.N = N
        self.counts = np.zeros((N, N), dtype=np.uint64, order="C")

    def add(self, src: int, dst: int, value: int) -> None:
        self.counts[src, dst] += np.uint64(value)

    def add_many(self, srcs, dsts, values) -> None:
        s = np.asarray(list(srcs), dtype=np.uint32)
        d = np.asarray(list(dsts), dtype=np.uint32)
        v = np.asarray(list(values), dtype=np.uint64)
        idx = s * np.uint32(self.N) + d
        flat = self.counts.ravel()
        np.add.at(flat, idx.astype(np.intp, copy=False), v)

    def out_bytes(self, node: int) -> int:
        return int(self.counts[node, :].sum(dtype=np.uint64))

    def in_bytes(self, node: int) -> int:
        return int(self.counts[:, node].sum(dtype=np.uint64))

    def totals(self) -> Tuple[int, np.ndarray, np.ndarray]:
        row_sum = self.counts.sum(axis=1, dtype=np.uint64)
        col_sum = self.counts.sum(axis=0, dtype=np.uint64)
        total = int(row_sum.sum(dtype=np.uint64))
        return total, row_sum.astype(np.uint64, copy=False), col_sum.astype(np.uint64, copy=False)

    def topk_pairs(self, k: int = 10) -> list[tuple[int, int, int]]:
        flat = self.counts.ravel()
        if k >= flat.size:
            k = flat.size
        idx = np.argpartition(flat, -k)[-k:]
        idx = idx[np.argsort(flat[idx])[::-1]]
        N = self.N
        result = []
        for t in idx:
            val = int(flat[t])
            if val == 0:
                break
            s, d = divmod(int(t), N)
            result.append((s, d, val))
        return result

    def reset(self) -> None:
        self.counts.fill(0)

    def save(self, path: str) -> None:
        np.save(path, self.counts, allow_pickle=False)

    @classmethod
    def load(cls, path: str) -> "TrafficMatrix":
        arr = np.load(path, allow_pickle=False)
        tm = cls(N=arr.shape[0])
        if arr.shape != (tm.N, tm.N) or arr.dtype != np.uint64:
            raise ValueError("unexpected file format: need an (N, N) uint64 array")
        tm.counts[:] = arr
        return tm

    def save_heatmap(
        self,
        path: str,
        cmap: str = "viridis",
        normalize: bool = False,
        log_scale: bool = False,
        vmin: Optional[float] = None,
        vmax: Optional[float] = None,
        figsize: Tuple[float, float] = (6.0, 5.0),
        dpi: int = 300,
    ) -> None:

        try:
            import matplotlib.pyplot as plt
            from matplotlib.colors import LogNorm
        except Exception as e:
            raise ImportError(
                "matplotlib is needed to export the heat map: pip install matplotlib"
            ) from e

        data = self.counts.astype(np.float64, copy=True)

        if normalize and not log_scale:
            max_val = float(data.max())
            if max_val > 0.0:
                data /= max_val

        norm = None
        if log_scale:
            positive = data[data > 0.0]
            if positive.size > 0:
                auto_vmin = float(positive.min()) if vmin is None else float(vmin)
                auto_vmax = float(positive.max()) if vmax is None else float(vmax)
                if auto_vmax <= auto_vmin:
                    auto_vmax = auto_vmin * 10.0
                if auto_vmin <= 0.0:
                    auto_vmin = min(1.0, auto_vmax / 10.0)
                norm = LogNorm(vmin=auto_vmin, vmax=auto_vmax)
            else:
                norm = None

        fig = plt.figure(figsize=figsize, dpi=dpi)
        ax = fig.add_subplot(111)

        im = ax.imshow(
            data,
            cmap=cmap,
            origin="lower",
            interpolation="nearest",
            norm=norm,
            vmin=None if log_scale else vmin,
            vmax=None if log_scale else vmax,
        )

        # Colorbar
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Traffic (bytes)", fontsize=16)
        cbar.ax.tick_params(labelsize=16)
        cbar.ax.yaxis.get_offset_text().set_fontsize(16)

        ax.set_xlabel("Destination", fontsize=16)
        ax.set_ylabel("Source", fontsize=16)
        ax.set_title(f"Traffic Matrix Heatmap (N={self.N})", fontsize=16)

        ax.tick_params(axis="both", which="major", labelsize=16)

        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)

    def export_json(self, path: str) -> None:
        N = int(self.N)

        offdiag = ~np.eye(N, dtype=bool)
        positive = self.counts > 0
        mask = offdiag & positive
        src_idx, dst_idx = np.nonzero(mask)
        values = self.counts[src_idx, dst_idx].astype(np.uint64, copy=False)

        entries = [
            {
                "src": int(s),
                "dst": int(d),
                "data_traffic_bytes": int(v),
            }
            for s, d, v in zip(src_idx.tolist(), dst_idx.tolist(), values.tolist())
        ]

        data: list[dict] = []
        last_ts = -1
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                if isinstance(loaded, list):
                    data = loaded
                    if data:
                        last_ts = int(data[-1].get("time_stamp", -1))
            except Exception:
                data = []
                last_ts = -1

        new_ts = last_ts + 1
        record = {
            "time_stamp": new_ts,
            "entries": entries,
        }

        data.append(record)

        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)

        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    @staticmethod
    @lru_cache(maxsize=128)
    def _compute_parallelism_groups(
        N: int, tp: int, ep: int, sp: int, cp: int, dp: int, pp: int
    ) -> dict[str, list[list[int]]]:
        dims = [tp, ep, sp, cp, dp, pp]
        names = ["tp", "ep", "sp", "cp", "dp", "pp"]

        total = 1
        for x in dims:
            total *= x
        if total != N:
            raise ValueError(f"the product of the parallel dimensions, {total}, is not the matrix size {N}")

        prefix = [1] * (len(dims) + 1)   # prefix[i] = prod(dims[:i])
        for i in range(1, len(dims) + 1):
            prefix[i] = prefix[i - 1] * dims[i - 1]
        suffix = [1] * (len(dims) + 1)   # suffix[i] = prod(dims[i:])
        for i in range(len(dims) - 1, -1, -1):
            suffix[i] = suffix[i + 1] * dims[i]

        result: dict[str, list[list[int]]] = {}

        for level, (gsize, name) in enumerate(zip(dims, names)):
            if gsize <= 0:
                raise ValueError(f"{name} must be a positive integer")
            stride = prefix[level]
            outer_blocks = suffix[level + 1]
            if N % gsize != 0:
                raise ValueError(f"N must be divisible by {name} (N={N}, {name}={gsize})")

            groups: list[list[int]] = []
            for off in range(stride):                           # 0..stride-1
                for ob in range(outer_blocks):                 # 0..outer_blocks-1
                    start = ob * (gsize * stride) + off
                    group = [start + k * stride for k in range(gsize)]
                    groups.append(group)

            result[f"{name}_groups"] = groups

        return result

    def group_by_parallelism(
        self, tp: int = 8, ep: int = 1, sp: int = 8, cp: int = 1, dp: int = 2, pp: int = 2
    ) -> dict[str, list[list[int]]]:
        return self._compute_parallelism_groups(self.N, tp, ep, sp, cp, dp, pp)

    def visualize_parallelism_groups(
        self,
        tp: int = 8, ep: int = 1, sp: int = 8, cp: int = 1, dp: int = 2, pp: int = 2,
        save_path: str = "parallelism_groups.png"
    ) -> None:
        try:
            import matplotlib.pyplot as plt
            import numpy as np
        except ImportError as e:
            raise ImportError("matplotlib is needed: pip install matplotlib") from e

        groups = self.group_by_parallelism(tp, ep, sp, cp, dp, pp)
        dims = [("tp", tp), ("ep", ep), ("sp", sp), ("cp", cp), ("dp", dp), ("pp", pp)]
        dim_sizes = [tp, ep, sp, cp, dp, pp]
        stride = [1]
        for x in dim_sizes[:-1]:
            stride.append(stride[-1] * x)

        fig, axes = plt.subplots(2, 3, figsize=(16, 8))
        axes = axes.flatten()

        for i, ((name, size), ax) in enumerate(zip(dims, axes)):
            g = groups[f"{name}_groups"]
            node_colors = np.zeros(self.N, dtype=int)
            for gid, arr in enumerate(g):
                for n in arr:
                    node_colors[n] = gid % 20
            ax.bar(range(self.N), [1] * self.N, color=plt.cm.tab20(node_colors))
            ax.set_title(f"{name.upper()}  size={size}, groups={len(g)}, stride={stride[i]}")
            ax.set_xlabel("Node ID")
            ax.set_yticks([])
            ax.set_xlim(-0.5, self.N - 0.5)

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig)

    def add_intra_group_traffic(
        self,
        which: str,
        bytes_per_pair: int,
        *,
        tp: int = 8, ep: int = 1, sp: int = 8, cp: int = 1, dp: int = 2, pp: int = 2,
        include_self: bool = False,
    ) -> None:
        which = which.lower()
        if which not in {"tp", "ep", "sp", "cp", "dp", "pp"}:
            raise ValueError("which must be tp, ep, sp, cp, dp or pp")

        groups = self.group_by_parallelism(tp=tp, ep=ep, sp=sp, cp=cp, dp=dp, pp=pp)
        key = f"{which}_groups"
        if key not in groups:
            raise ValueError(f"no such group: {key}")

        inc = np.uint64(bytes_per_pair)

        for g in groups[key]:
            m = len(g)
            if m == 0:
                continue
            idx = np.ix_(g, g)
            self.counts[idx] += inc
            if not include_self:
                self.counts[g, g] -= inc

    def add_intra_group_traffic_bulk(
        self,
        plan: dict[str, int],
        *,
        tp: int = 8, ep: int = 1, sp: int = 8, cp: int = 1, dp: int = 2, pp: int = 2,
        include_self: bool = False,
    ) -> None:
        for which, bytes_per_pair in plan.items():
            self.add_intra_group_traffic(
                which,
                bytes_per_pair,
                tp=tp, ep=ep, sp=sp, cp=cp, dp=dp, pp=pp,
                include_self=include_self,
            )

    def add_intra_group_traffic_pair(
        self,
        which: str,
        bytes_per_pair: int,
        *,
        src: int,
        dst: int,
        tp: int = 8, ep: int = 1, sp: int = 8, cp: int = 1, dp: int = 2, pp: int = 2,
    ) -> None:
        which = which.lower()
        if which not in {"tp", "ep", "sp", "cp", "dp", "pp"}:
            raise ValueError("which must be tp, ep, sp, cp, dp or pp")

        dim_size_map = {"tp": tp, "ep": ep, "sp": sp, "cp": cp, "dp": dp, "pp": pp}
        gsize = int(dim_size_map[which])
        assert 0 <= int(src) < gsize, f"src out of range: 0 <= src < {gsize} (src={src})"
        assert 0 <= int(dst) < gsize, f"dst out of range: 0 <= dst < {gsize} (dst={dst})"

        groups = self.group_by_parallelism(tp=tp, ep=ep, sp=sp, cp=cp, dp=dp, pp=pp)
        key = f"{which}_groups"
        if key not in groups:
            raise ValueError(f"no such group: {key}")

        s_list: list[int] = []
        d_list: list[int] = []
        for g in groups[key]:
            s_list.append(g[src])
            d_list.append(g[dst])

        if not s_list:
            return
        v_list = [int(bytes_per_pair)] * len(s_list)
        self.add_many(s_list, d_list, v_list)

    def add_intra_group_traffic_pair_bulk(
        self,
        which: str,
        triples: Iterable[Iterable[int]],
        *,
        tp: int = 8, ep: int = 1, sp: int = 8, cp: int = 1, dp: int = 2, pp: int = 2,
    ) -> None:
        # tm.add_intra_group_traffic_pair_bulk("dp",
        # [[1024, 0, 1], [1024, 1, 0]],
        # tp=8, ep=1, sp=8, cp=1, dp=2, pp=2,
        # )

        which = which.lower()
        if which not in {"tp", "ep", "sp", "cp", "dp", "pp"}:
            raise ValueError("which must be tp, ep, sp, cp, dp or pp")

        dim_size_map = {"tp": tp, "ep": ep, "sp": sp, "cp": cp, "dp": dp, "pp": pp}
        gsize = int(dim_size_map[which])

        norm: list[tuple[int, int, int]] = []
        for t in triples:
            if not (isinstance(t, (list, tuple)) and len(t) == 3):
                raise ValueError("every entry must be [bytes, src, dst]")
            b, s, d = int(t[0]), int(t[1]), int(t[2])
            assert 0 <= s < gsize and 0 <= d < gsize, f"src/dst out of range (group size {gsize}): {t}"
            norm.append((b, s, d))

        groups = self.group_by_parallelism(tp=tp, ep=ep, sp=sp, cp=cp, dp=dp, pp=pp)
        key = f"{which}_groups"
        if key not in groups:
            raise ValueError(f"no such group: {key}")

        srcs: list[int] = []
        dsts: list[int] = []
        vals: list[int] = []
        for g in groups[key]:
            for (b, s, d) in norm:
                srcs.append(g[s])
                dsts.append(g[d])
                vals.append(b)

        if srcs:
            self.add_many(srcs, dsts, vals)

    def add_intra_group_traffic_pair_at_group(
        self,
        which: str,
        bytes_per_pair: int,
        *,
        group_index: int,
        src: int,
        dst: int,
        tp: int = 8, ep: int = 1, sp: int = 8, cp: int = 1, dp: int = 2, pp: int = 2,
    ) -> None:
        which = which.lower()
        if which not in {"tp", "ep", "sp", "cp", "dp", "pp"}:
            raise ValueError("which must be tp, ep, sp, cp, dp or pp")

        dim_size_map = {"tp": tp, "ep": ep, "sp": sp, "cp": cp, "dp": dp, "pp": pp}
        gsize = int(dim_size_map[which])
        assert 0 <= int(src) < gsize, f"src out of range: 0 <= src < {gsize} (src={src})"
        assert 0 <= int(dst) < gsize, f"dst out of range: 0 <= dst < {gsize} (dst={dst})"

        groups = self.group_by_parallelism(tp=tp, ep=ep, sp=sp, cp=cp, dp=dp, pp=pp)
        key = f"{which}_groups"
        if key not in groups:
            raise ValueError(f"no such group: {key}")
        glist = groups[key]

        if not (0 <= int(group_index) < len(glist)):
            raise IndexError(
                f"group_index out of range: 0 <= group_index < {len(glist)} (group_index={group_index})"
            )

        g = glist[int(group_index)]
        s = g[int(src)]
        d = g[int(dst)]
        self.add(int(s), int(d), int(bytes_per_pair))

    def add_intra_group_traffic_pair_at_group_bulk(
        self,
        which: str,
        triples: Iterable[Iterable[int]],
        *,
        group_index: int,
        tp: int = 8, ep: int = 1, sp: int = 8, cp: int = 1, dp: int = 2, pp: int = 2,
    ) -> None:
        which = which.lower()
        if which not in {"tp", "ep", "sp", "cp", "dp", "pp"}:
            raise ValueError("which must be tp, ep, sp, cp, dp or pp")

        dim_size_map = {"tp": tp, "ep": ep, "sp": sp, "cp": cp, "dp": dp, "pp": pp}
        gsize = int(dim_size_map[which])

        norm: list[tuple[int, int, int]] = []
        for t in triples:
            if not (isinstance(t, (list, tuple)) and len(t) == 3):
                raise ValueError("every entry must be [bytes, src, dst]")
            b, s, d = int(t[0]), int(t[1]), int(t[2])
            assert 0 <= s < gsize and 0 <= d < gsize, f"src/dst out of range (group size {gsize}): {t}"
            norm.append((b, s, d))

        groups = self.group_by_parallelism(tp=tp, ep=ep, sp=sp, cp=cp, dp=dp, pp=pp)
        key = f"{which}_groups"
        if key not in groups:
            raise ValueError(f"no such group: {key}")
        glist = groups[key]

        if not (0 <= int(group_index) < len(glist)):
            raise IndexError(
                f"group_index out of range: 0 <= group_index < {len(glist)} (group_index={group_index})"
            )

        g = glist[int(group_index)]
        srcs: list[int] = []
        dsts: list[int] = []
        vals: list[int] = []
        for (b, s, d) in norm:
            srcs.append(g[s])
            dsts.append(g[d])
            vals.append(b)

        if srcs:
            self.add_many(srcs, dsts, vals)

    def intragroup_traffic_stats(
        self,
        *,
        tp: int = 8, ep: int = 1, sp: int = 8, cp: int = 1, dp: int = 2, pp: int = 2,
        include_self: bool = False,
    ) -> dict[str, dict[str, int | float]]:
        groups = self.group_by_parallelism(tp=tp, ep=ep, sp=sp, cp=cp, dp=dp, pp=pp)
        dims = [("tp", tp), ("ep", ep), ("sp", sp), ("cp", cp), ("dp", dp), ("pp", pp)]

        dim_sizes = [tp, ep, sp, cp, dp, pp]
        strides = []
        s = 1
        for i in range(len(dim_sizes)):
            strides.append(s)
            s *= dim_sizes[i]

        out: dict[str, dict[str, int | float]] = {}
        N = self.N
        for i, (name, size) in enumerate(dims):
            key = f"{name}_groups"
            glist = groups[key]
            if not glist:
                out[name] = {
                    "group_size": size, "num_groups": 0, "stride": strides[i],
                    "total_intragroup": 0, "avg_per_group": 0.0, "avg_per_node_out": 0.0,
                }
                continue

            total = np.uint64(0)
            for g in glist:
                sub = self.counts[np.ix_(g, g)]
                subtotal = sub.sum(dtype=np.uint64)
                if not include_self:
                    subtotal -= np.diag(sub).sum(dtype=np.uint64)
                total += np.uint64(subtotal)

            num_groups = len(glist)
            avg_per_group = float(total) / float(num_groups) if num_groups > 0 else 0.0
            avg_per_node = float(total) / float(N) if N > 0 else 0.0

            out[name] = {
                "group_size": size,
                "num_groups": num_groups,
                "stride": strides[i],
                "total_intragroup": int(total),
                "avg_per_group": avg_per_group,
                "avg_per_node_out": avg_per_node,
            }
        return out

    def _saturating_add_arrays(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        assert a.dtype == np.uint64 and b.dtype == np.uint64 and a.shape == b.shape
        res = a + b
        overflow = res < a
        if np.any(overflow):
            res = res.copy()
            res[overflow] = np.uint64(0xFFFFFFFFFFFFFFFF)
        return res

    def __add__(self, other: "TrafficMatrix") -> "TrafficMatrix":
        if not isinstance(other, TrafficMatrix) or other.N != self.N:
            raise ValueError("only TrafficMatrix objects of the same size can be added")
        out = TrafficMatrix(self.N)
        out.counts = self._saturating_add_arrays(self.counts, other.counts)
        return out

    def __iadd__(self, other: "TrafficMatrix"):
        if not isinstance(other, TrafficMatrix) or other.N != self.N:
            raise ValueError("only TrafficMatrix objects of the same size can be added")
        self.counts[:] = self._saturating_add_arrays(self.counts, other.counts)
        return self

    def add_matrix(self, other: "TrafficMatrix", *, saturating: bool = True, in_place: bool = True) -> "TrafficMatrix":
        if not isinstance(other, TrafficMatrix) or other.N != self.N:
            raise ValueError("only TrafficMatrix objects of the same size can be added")
        if saturating:
            if in_place:
                self.counts[:] = self._saturating_add_arrays(self.counts, other.counts)
                return self
            else:
                out = TrafficMatrix(self.N)
                out.counts = self._saturating_add_arrays(self.counts, other.counts)
                return out
        else:
            if in_place:
                self.counts += other.counts
                return self
            else:
                out = TrafficMatrix(self.N)
                out.counts = (self.counts + other.counts).astype(np.uint64, copy=True)
                return out
