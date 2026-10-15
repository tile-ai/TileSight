"""Planned-snapshot occurrence provenance; never used for model decisions."""

from .contracts import LoopN, Op


def source_union(*groups):
    """Deduplicate by occurrence ID, retaining traversal order and first span."""
    result, seen = [], set()
    for group in groups:
        for source in group:
            if source.node_id not in seen:
                seen.add(source.node_id)
                result.append(source)
    return tuple(result)


def semantic_nodes(items):
    for item in items:
        yield item
        if isinstance(item, LoopN):
            yield from semantic_nodes(item.prologue + item.body + item.epilogue)


def stamp_outputs(outputs, source):
    """Stamp only newly produced objects, without overwriting child provenance."""
    for output in outputs:
        item = output[1] if isinstance(output, tuple) and len(output) == 2 else output
        if isinstance(item, (Op, LoopN)) and not item.sources:
            item.sources = (source,)
