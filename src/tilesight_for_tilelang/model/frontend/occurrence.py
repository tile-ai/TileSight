"""Internal structural positions and compact expression references for TIRX.

TVM's native preorder deduplicates objects, while its Python statement visitor
visits each execution position.  This adapter uses the latter's registered typed
hooks, including recursion performed in native code.  Object hashes are only
lookup buckets: same_as is always the authority, and no pointer is serialized.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from functools import wraps
from typing import Any, Callable, Iterator


class ObjectIdentity:
    def __init__(self) -> None:
        self.nodes: list[Any] = []
        self.buckets: dict[int, list[int]] = {}

    def find(self, node: Any) -> int | None:
        for index in self.buckets.get(hash(node), ()):
            if self.nodes[index].same_as(node):
                return index
        return None

    def intern(self, node: Any) -> int:
        index = self.find(node)
        if index is None:
            index = len(self.nodes)
            self.nodes.append(node)
            self.buckets.setdefault(hash(node), []).append(index)
        return index


def typed_visitor(cls: type, hook: Callable[..., Any]) -> type:
    """Wrap all FFI-registered typed hooks in one version adaptation point."""
    from tvm import tirx

    base = tirx.functor.PyStmtExprVisitor
    methods = base._tvm_metadata["methods"]
    for name in methods:
        if not (name.startswith("visit_") and name.endswith("_")):
            continue
        original = getattr(cls, name)

        def wrap(method: Callable[..., Any]) -> Callable[..., Any]:
            @wraps(method)
            def visit(self: Any, node: Any) -> Any:
                return hook(self, node, lambda: method(self, node))
            return visit

        setattr(cls, name, wrap(original))
    return tirx.functor.visitor(cls)


@dataclass(frozen=True)
class IndexedNode:
    path: str
    node: Any
    is_statement: bool


class StatementCursor:
    """Parent-local statement positions, independent of expression visitation."""
    def __init__(self) -> None:
        self.stack: list[str] = []
        self.child_counts: list[int] = []

    @contextmanager
    def enter(self) -> Iterator[str]:
        if self.stack:
            index = self.child_counts[-1]
            self.child_counts[-1] += 1
            path = f"{self.stack[-1]}.stmt[{index}]"
        else:
            path = "body"
        self.stack.append(path)
        self.child_counts.append(0)
        try:
            yield path
        finally:
            self.stack.pop()
            self.child_counts.pop()


class OccurrenceIndex:
    def __init__(self, body: Any) -> None:
        from tvm import tirx

        self.objects = ObjectIdentity()
        self.records: list[IndexedNode] = []
        self.statements: dict[str, Any] = {}
        self.expression_paths: dict[int, str] = {}
        # Ordered direct references, including repeated operand slots. Shared
        # expression subgraphs are traversed once, never expanded into trees.
        self.references: dict[str, list[str]] = {}
        cursor = StatementCursor()
        parents: list[str] = []

        def hook(visitor: Any, node: Any, recurse: Callable[[], Any]) -> None:
            if isinstance(node, tirx.Stmt):
                with cursor.enter() as path:
                    self.statements[path] = node
                    self.records.append(IndexedNode(path, node, True))
                    self.references[path] = []
                    parents.append(path)
                    try:
                        recurse()
                    finally:
                        parents.pop()
                return
            object_id = self.objects.intern(node)
            path = self.expression_paths.get(object_id)
            existing = path is not None
            if path is None:
                path = f"expression[{len(self.expression_paths)}]"
                self.expression_paths[object_id] = path
                self.records.append(IndexedNode(path, node, False))
                self.references[path] = []
            if parents:
                self.references[parents[-1]].append(path)
            if not existing:
                parents.append(path)
                try:
                    recurse()
                finally:
                    parents.pop()

        class IndexVisitor(tirx.functor.PyStmtExprVisitor):
            pass

        typed_visitor(IndexVisitor, hook)().visit_stmt(body)

    def require_bounded_expression_uses(self, limit: int = 10000) -> None:
        """Bound the existing interpreter's expansion, without adding value CSE.

        Count potential uses on the compact DAG with saturation. This is a
        structural resource bound, not an estimate of dynamic loop executions.
        """
        sizes: dict[str, int] = {}

        def size(path: str) -> int:
            if path not in sizes:
                total = 1
                for child in self.references[path]:
                    total += size(child)
                    if total > limit:
                        total = limit + 1
                        break
                sizes[path] = total
            return sizes[path]

        for path in self.statements:
            if size(path) > limit:
                raise ValueError(
                    f"Semantic expression expansion unsupported at {path}: "
                    f"more than {limit} expression uses in one statement"
                )

    def statement(self, path: str, node: Any) -> str:
        indexed = self.statements.get(path)
        if indexed is None or not indexed.same_as(node):
            raise ValueError(f"TIR statement occurrence mismatch at {path}")
        return f"occ:{path}"

    def expression_path(self, node: Any) -> str | None:
        object_id = self.objects.find(node)
        return self.expression_paths.get(object_id) if object_id is not None else None
