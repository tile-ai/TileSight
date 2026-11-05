"""One syntax-level scope contract for structure and definition inventory.

No value evaluation, work measurement or target policy belongs here. Dynamic
physical-domain checks remain with the structural domain owner.
"""

from .structure import P0_SCOPE_ATTRIBUTES, WS_SCOPE_ATTRIBUTE
from .dispatch import SWIZZLE_ATTRIBUTE


def scope_issue(node):
    if node.kind == 'block_realize' and node.attribute('iter_values'):
        return 'block_iterator_binding_not_interpreted'
    if node.kind == 'block':
        if (node.attribute('iter_vars') or node.attribute('match_buffers')
                or any(role == 'init' for role, _ in node.children)):
            return 'block_execution_binding_not_interpreted'
        if any(str(key) not in ('layout_map', 'barrier_init') for key in node.attribute('annotations')):
            return 'block_annotation_not_interpreted'
    if node.kind == 'attribute':
        key = node.attribute('attr_key')
        if key not in (*P0_SCOPE_ATTRIBUTES, WS_SCOPE_ATTRIBUTE, SWIZZLE_ATTRIBUTE,
                       'thread_extent', 'tl.assume', 'warp_specialize'):
            return 'attribute_not_interpreted:' + key
    if node.kind not in ('sequence', 'binding', 'loop', 'branch', 'block_realize',
                         'block', 'declaration', 'attribute', 'store', 'evaluate',
                         'condition_evaluation'):
        return 'structure_not_interpreted:' + node.kind
    return None


def defers_scope_exit(node):
    return bool(scope_issue(node)) or (node.kind == 'attribute' and node.attribute('attr_key') == 'async_scope')
