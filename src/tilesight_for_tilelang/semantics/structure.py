"""Extract statement structure without evaluating conditions, indices or calls."""

from typing import Any, Tuple

from .contracts import SourceRef, StatementNode


WS_SCOPE_ATTRIBUTE = 'kWarpSpecializationScope'

# P0 can traverse these bodies without interpreting their operation effects.
# Only async_scope defers publication of affected scalar completion values.
P0_SCOPE_ATTRIBUTES = {'reduce_scope': 'reduction_context',
                       'async_scope': 'deferred_completion'}


def extract_structure(statement: Any, path: Tuple[str, ...] = ("root",)) -> StatementNode:
    """Keep every structural child, including inactive branches and block init.

    Node IDs identify occurrences, so a shared TIR object at two positions has
    two IDs. Unknown statements are retained for explicit visitor refusal.
    TileLang objects stay opaque here; importing this module needs no compiler.
    """
    name = type(statement).__name__
    children = []
    fields = ()
    if name == "SeqStmt":
        kind = "sequence"
        children = [("item:%d" % i, child) for i, child in enumerate(statement.seq)]
    elif name in ("SBlockRealize", "BlockRealize"):
        kind, fields = "block_realize", ("predicate", "iter_values")
        children = [("block", statement.block)]
    elif name in ("SBlock", "Block"):
        kind, fields = "block", ("name_hint", "iter_vars", "alloc_buffers", "match_buffers",
                                 "reads", "writes", "annotations")
        if getattr(statement, "init", None) is not None:
            children.append(("init", statement.init))
        children.append(("body", statement.body))
    elif name == "For":
        kind, fields = "loop", ("loop_var", "min", "extent", "kind", "thread_binding", "annotations")
        children = [("body", statement.body)]
    elif name == "IfThenElse":
        kind, fields = "branch", ("condition",)
        children = [("then", statement.then_case)]
        if statement.else_case is not None:
            children.append(("else", statement.else_case))
    elif name == "AttrStmt":
        kind, fields = "attribute", ("attr_key", "node", "value")
        children = [("body", statement.body)]
    elif name in ("LetStmt", "Bind"):
        kind, fields = "binding", ("var", "value")
    elif name in ("AllocBuffer", "DeclBuffer"):
        kind, fields = "declaration", ("buffer",)
    elif name == "AssertStmt":
        kind, fields = "assertion", ("condition", "message")
    elif name == "Evaluate":
        kind, fields = "evaluate", ("value",)
    elif name == "BufferStore":
        kind, fields = "store", ("buffer", "indices", "value", "predicate")
    else:
        kind = "unsupported"
    if not children and getattr(statement, "body", None) is not None:
        children = [("body", statement.body)]
    attributes = tuple((key, getattr(statement, key)) for key in fields if hasattr(statement, key))
    return StatementNode(
        kind, SourceRef(path, getattr(statement, "span", None)), statement, attributes,
        tuple((role, extract_structure(child, path + (role,))) for role, child in children),
    )
