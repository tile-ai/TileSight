"""Source-derived input specifications and explicit runtime compiler options."""


def validate_compile_options(options):
    if not isinstance(options, dict) or set(options) - {"pass_configs", "compile_flags"}:
        raise ValueError("only pass_configs and compile_flags are supported")
    if "pass_configs" in options and (not isinstance(options["pass_configs"], dict) or
                                      any(not isinstance(k, str) for k in options["pass_configs"])):
        raise ValueError("pass_configs must be a string-keyed object")
    if "compile_flags" in options and (not isinstance(options["compile_flags"], list) or
                                       any(not isinstance(v, str) for v in options["compile_flags"])):
        raise ValueError("compile_flags must be an ordered string list")
    return options


def input_specs(prim, bindings):
    from tilesight_for_tilelang.model.work.source import resolve_source_dimension
    # Avoid claiming explicit kwargs are the entire effective configuration when
    # a PrimFunc itself carries additional compiler options.
    for key in ("tilelang_pass_configs", "tilelang_compile_flags"):
        if prim.attrs is not None and key in prim.attrs and prim.attrs[key]:
            raise ValueError("driver requires separately resolved PrimFunc compile attributes: " + key)
    result = []
    for index, parameter in enumerate(prim.params):
        if parameter not in prim.buffer_map:
            raise ValueError("driver supports buffer parameters; scalar ABI requires another driver")
        buffer = prim.buffer_map[parameter]
        shape = [resolve_source_dimension(str(dim), bindings) for dim in buffer.shape]
        if any(type(dim) is not int or dim <= 0 for dim in shape):
            raise ValueError("buffer shape is not resolved by explicit source parameters: " + str(buffer.name))
        result.append({"parameter_index": index, "name": str(buffer.name), "shape": shape, "dtype": str(buffer.dtype)})
    return result
