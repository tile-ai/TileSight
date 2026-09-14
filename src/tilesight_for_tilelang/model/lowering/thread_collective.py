"""Resolve collective participants separately from outer execution domains."""

from tilesight_for_tilelang.model.semantics.literals import literal_runtime_value


def thread_reduction_axes(operation, facts):
    """Return lexical thread-axis IDs for the supported single-result contract.

    Intrinsic arguments are num_values, values..., predicate, results..., axes...
    Single-result arg4 is the first participant axis, never the local result size.
    Only identity references (including Bind aliases) are accepted, not arbitrary
    expressions which merely depend on a thread axis.
    """
    payload = operation.primitive_payload
    if payload is None:
        raise ValueError("thread reduction has no intrinsic payload")
    args = {a.name: a for a in payload.arguments}
    if "arg0" not in args or literal_runtime_value(args["arg0"].literal) != 1:
        raise ValueError("only single-result thread reductions are supported")
    if "arg2" not in args or literal_runtime_value(args["arg2"].literal) != 1:
        raise ValueError("thread reduction requires a known all-active predicate")
    positional = sorted(
        (int(name[3:]), arg) for name, arg in args.items()
        if name.startswith("arg") and name[3:].isdigit()
    )
    if [i for i, _ in positional] != list(range(len(positional))) or len(positional) < 5:
        raise ValueError("invalid thread reduction argument layout")
    index = facts.value_index
    ancestors = set()
    regions = {r.id: r for r in facts.semantic.regions}
    region_id = operation.region_id
    while region_id in regions:
        region = regions[region_id]
        if region.loop_axis_id is not None:
            ancestors.add(region.loop_axis_id)
        region_id = region.parent_id
    result = []
    for _, argument in positional[4:]:
        if not argument.value_expr_ids and literal_runtime_value(argument.literal) == 0:
            # Simplify substitutes extent-one thread coordinates with zero.
            # A constant coordinate has one value and consumes no varying axis;
            # independent execution axes must still be counted by the caller.
            continue
        if len(argument.value_expr_ids) != 1:
            raise ValueError("participant must reference one lexical thread axis")
        expression_id = argument.value_expr_ids[0]
        seen = set()
        while expression_id not in seen:
            seen.add(expression_id)
            expression = index.expressions[expression_id]
            if expression.definition_id is None:
                break
            expression_id, = index.children(expression_id)
        else:
            raise ValueError("cyclic thread-axis definition")
        axis_id = dict(expression.source.details).get("bound_axis_fact_id")
        axis = facts.axes.get(axis_id)
        if (
            not expression.opcode.startswith("var:")
            or axis is None or axis_id not in ancestors
            or not (axis.binding_tag or "").startswith("threadIdx.")
            or axis_id in result
        ):
            raise ValueError("participant is not a distinct in-scope thread-axis identity")
        result.append(axis_id)
    return tuple(result)
