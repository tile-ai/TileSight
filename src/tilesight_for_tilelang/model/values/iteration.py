"""Resolve one loop's bounds in context, using the shared value interpreter."""
from tilesight_for_tilelang.contracts import content_digest


class ContextualLoopBounds:
    """Original extent roots survive quantity normalization; maxima are not counts."""

    def __init__(self, source):
        semantic = source.bundle.semantic
        self.loops = {loop.region_id: loop for loop in semantic.loops}
        self.axes = {axis.id: axis for axis in semantic.axes}
        self.records = {}
        context = getattr(source, "quantity_context", None)
        root = next(r for r in semantic.regions if r.id == semantic.root_region_id)
        if context is not None:
            from tilesight_for_tilelang.model.codec import encode_analysis_plan_bundle

            if context.model_digest != content_digest(encode_analysis_plan_bundle(source.bundle)):
                raise ValueError("contextual_loop_quantity_context_stale")
            for record in context.resolutions:
                key = (record.fact_id, record.field)
                if key in self.records:
                    raise ValueError("contextual_loop_duplicate_quantity_resolution")
                self.records[key] = record
        elif root.source.details.get("workload_value_schema") == "1":
            raise ValueError("contextual_loop_quantity_context_missing")
        self.quantity_context_digest = None if context is None else content_digest(context.payload())
        self.roots = {}
        expression_ids = {e.id for e in semantic.expressions}
        for region_id, loop in self.loops.items():
            axis = self.axes.get(loop.axis_id)
            if axis is None or axis.kind not in {"serial", "unrolled"}:
                continue
            record = self.records.get((axis.id, "extent"))
            original_root = loop.trip_count_expr_id or axis.source.details.get("extent_expr_id")
            if context is not None and original_root and record is None:
                raise ValueError(f"contextual_loop_extent_record_missing:{axis.id}")
            if record is not None and (
                record.selected_value != axis.extent or record.region_id != loop.region_id
                or original_root is not None and record.expression_id != original_root
            ):
                raise ValueError(f"contextual_loop_extent_record_mismatch:{axis.id}")
            root_id = (record.expression_id if record is not None else
                       original_root)
            if record is not None and record.selection_policy != "exact" and not root_id:
                raise ValueError(f"contextual_loop_original_extent_missing:{axis.id}")
            if root_id is not None and root_id not in expression_ids:
                raise ValueError(f"contextual_loop_expression_missing:{root_id}")
            self.roots[region_id] = root_id
        self.contextual = any(self.roots.values()) or any(loop.exit_control_ids for loop in semantic.loops)

    @property
    def expression_roots(self):
        return tuple(dict.fromkeys(root for root in self.roots.values() if root))

    def resolve(self, region, query):
        axis = self.axes[region.loop_axis_id]
        loop = self.loops.get(region.id)
        start = axis.source.details.get("axis_min")
        if type(start) is not int:
            raise ValueError(f"contextual_loop_origin_unresolved:{axis.id}")
        root = self.roots.get(region.id)
        if loop is None:
            root = axis.source.details.get("extent_expr_id")
        count = query.evaluate(root, region.id).exact if root else axis.extent
        if type(count) is not int or count < 0:
            raise ValueError(f"contextual_loop_count_unresolved:{axis.id}")
        return (loop.id if loop else region.id), start, count, root
