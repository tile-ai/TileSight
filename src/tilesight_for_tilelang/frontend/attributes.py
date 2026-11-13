"""Attribute-value purposes shared by syntax normalization and extraction."""


def attribute_value_role(attr_key):
    # This value configures code generation; its tuple and nested expressions
    # are source metadata, not instructions evaluated by the kernel. Keep the
    # default executable until another attribute's contract is established.
    # In particular, thread_extent must remain available to context analysis.
    return 'metadata' if str(attr_key) in ('threadblock_swizzle_pattern', 'reduce_scope') else 'execution'
