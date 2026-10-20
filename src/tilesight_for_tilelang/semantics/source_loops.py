"""Original loop metadata shared by collection frontends."""

from .contracts import CompilerPipelineSchedule, SourceLoop


def source_loop(tree, start, extent, execution="temporal", selector=None):
    annotations = tuple((str(key), value)
        for key, value in tree.attribute("annotations", {}).items()
        if str(key).startswith("software_pipeline_") or str(key) == "tl_pipelined_num_stages")
    schedule = None
    if annotations:
        body = tree.child("body")
        statements = tuple(child.source for _, child in body.children) if body.kind == "sequence" else (body.source,)
        schedule = CompilerPipelineSchedule(statements, annotations)
    return SourceLoop(tree.source, tree.attribute("loop_var"), start, extent, execution, selector, schedule)
