"""Central neutral-program contracts, independent of traversal and emission."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class SourceRef:
    """A statement occurrence within one planned-IR snapshot, not a lowering ID."""

    path: Tuple[str, ...]
    span: Any = field(default=None, compare=False, repr=False)

    @property
    def node_id(self) -> str:
        return "stmt:" + "/".join(self.path)


@dataclass(frozen=True)
class StatementNode:
    """Structure and unevaluated facts; interpretation belongs to the visitor."""

    kind: str
    source: SourceRef
    statement: Any = field(compare=False, repr=False)
    attributes: Tuple[Tuple[str, Any], ...] = field(default=(), compare=False)
    children: Tuple[Tuple[str, "StatementNode"], ...] = ()

    def child(self, role: str) -> "StatementNode":
        for name, node in self.children:
            if name == role:
                return node
        raise KeyError("%s has no %s child" % (self.source.node_id, role))

    def attribute(self, name: str, default: Any = None) -> Any:
        return dict(self.attributes).get(name, default)


def _tvm():
    # Keep TileLang optional until a symbolic trip count needs simplification.
    from tilelang import tvm
    return tvm


@dataclass
class Tensor:
    name: str
    shape: Tuple[int, ...]
    dtype: str
    squeeze: Tuple[int, ...] = ()   # source dims of extent 1 dropped from the declaration
    source: str = ""                # global buffer this declaration views
    view: Optional[Tuple[Any, ...]] = None  # ("box", per-dim specs) | ("flat",): a re-declaration of source bytes


@dataclass
class Buf:
    name: str
    storage: str                    # smem | register
    shape: Tuple[int, ...]          # logical shape (stage dimension removed, unit dims dropped)
    dtype: str
    slots: Optional[int] = None     # ring depth
    carried: bool = False
    base: str = ""                  # source buffer (SSA versions and stage splits keep it)


@dataclass
class Slice:
    tensor: str
    items: Tuple[Any, ...]          # ("tile", axis) | ("pick", (axes...)) | ("full",)


@dataclass
class Op:
    kind: str                       # load | store | move | gemm | elementwise | reduce
    name: str
    actor: Optional[str] = None
    src: Any = None                 # buffer name or Slice
    dst: Any = None
    engine: Optional[str] = None
    inputs: Tuple[str, ...] = ()
    output: Optional[str] = None
    ops: Tuple[Tuple[str, float, str], ...] = ()
    compute_dtype: str = "fp32"
    axis: int = 0
    reducer: str = "sum"
    accumulate: bool = False        # reads its own output (gemm without clear, reduce without clear)
    transpose_b: bool = False
    row_inputs: Tuple[str, ...] = ()  # inputs holding one value per output row
    mapped_inputs: Tuple[str, ...] = ()  # inputs read through an affine map (shape differs from the output)
    ring: Optional[Tuple[str, int]] = None  # ("read"|"write", slot offset c) of a ring access inside a loop
    window: int = 0
    barrier: Optional[Tuple[str, int]] = None  # ("arrive"|"sync", named barrier id) between roles


class CtaTrips:
    """A trip count that depends on the CTA index (causal or variable-length loops)."""

    def __init__(self, expr: Any) -> None:
        self.expr = expr

    def __add__(self, other: int) -> "CtaTrips":
        return CtaTrips(_tvm().arith.Analyzer().simplify(self.expr + other))

    def __eq__(self, other: Any) -> bool:
        return isinstance(other, CtaTrips) and str(self.expr) == str(other.expr)

    def __hash__(self) -> int:
        return hash(str(self.expr))

    def __str__(self) -> str:
        return str(self.expr)

    __repr__ = __str__


@dataclass
class LoopN:
    name: str
    trips: Any                      # int, or CtaTrips
    stages: Optional[int]
    body: List[Any] = field(default_factory=list)
    prologue: List[Any] = field(default_factory=list)
    epilogue: List[Any] = field(default_factory=list)
    issue_order: Dict[str, List[str]] = field(default_factory=dict)  # role -> op names in program order
    hints: List[Tuple[str, str, int]] = field(default_factory=list)  # (arrive op, gated op, distance)
    meta: Dict[str, Dict[str, Any]] = field(default_factory=dict)    # role -> loop start, barrier events before it


@dataclass
class Program:
    grid: "OrderedDict[str, int]"
    threads: int
    tensors: Dict[str, Tensor]
    buffers: Dict[str, Buf]
    items: List[Any]
    actors: Tuple[str, ...]
    warp_specialized: bool
    notes: List[str] = field(default_factory=list)
    bindings: Tuple[Tuple[str, int], ...] = ()
    work_groups: Tuple[Tuple[str, Tuple[Tuple[str, int], ...]], ...] = ()   # group -> per-loop trips
    work_order: Tuple[Tuple[str, int], ...] = ()                           # runs of CTAs in launch order
