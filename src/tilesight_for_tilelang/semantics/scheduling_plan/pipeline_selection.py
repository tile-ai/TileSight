"""Select real loops from the P1 tree without changing its source ownership."""


def select_loop_scopes(root):
    """Explicit Pipeline owns its subtree; otherwise select leaf temporal Serial.

    Deferred source trees are opaque to selection. They also prevent treating
    an enclosing Serial as a leaf: a hidden temporal child cannot be ruled out.
    Element domains never count as temporal children and are never selected.
    """
    contains_boundary = {}

    def inventory(node):
        children = [inventory(child) for _, child in node.children]
        if node.kind == 'excluded':
            contains_boundary[node.node_id] = False
        else:
            contains_boundary[node.node_id] = (
                node.kind in ('serial_loop', 'pipeline_loop', 'deferred_region', 'ws_scope') or any(children))
        return contains_boundary[node.node_id]

    inventory(root)
    selected = []

    def visit(node):
        if node.kind in ('excluded', 'deferred_region', 'ws_scope'):
            return
        if node.kind == 'pipeline_loop':
            selected.append((node, 'explicit_pipelined'))
            return
        if node.kind == 'serial_loop' and not any(
                contains_boundary[child.node_id] for _, child in node.children):
            from tilelang import tvm
            original = node.original
            if (original.loop is not None and original.loop.execution == 'temporal'
                    and original.syntax is not None
                    and original.syntax.attribute('kind') == tvm.tirx.ForKind.SERIAL):
                selected.append((node, 'innermost_serial'))
                return
        for _, child in node.children:
            visit(child)

    visit(root)
    return tuple(selected)
