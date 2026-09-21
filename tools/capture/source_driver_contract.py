"""Source-derived input specifications and explicit runtime compiler options."""


def validate_compile_options(options):
    if not isinstance(options, dict) or set(options) - {"pass_configs", "compile_flags", "target", "target_host"}:
        raise ValueError("only target, target_host, pass_configs and compile_flags are supported")
    for key in ("target", "target_host"):
        if key in options and not isinstance(options[key], (str, dict)):
            raise ValueError(key + " must be an explicit target object")
    if "pass_configs" in options and (not isinstance(options["pass_configs"], dict) or
                                      any(not isinstance(k, str) for k in options["pass_configs"])):
        raise ValueError("pass_configs must be a string-keyed object")
    if "compile_flags" in options and (not isinstance(options["compile_flags"], list) or
                                       any(not isinstance(v, str) for v in options["compile_flags"])):
        raise ValueError("compile_flags must be an ordered string list")
    return options


def input_specs(prim, bindings):
    from tilesight_for_tilelang.model.work.source import resolve_source_dimension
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


def compile_captured_source(prim, manifest, **runtime_options):
    """Apply already-merged options once, without TileLang re-appending IR flags."""
    import tilelang
    from tilesight_tilelang_runtime.source_identity import compiled_driver_options
    options = compiled_driver_options(manifest)
    # These metadata attributes have been resolved into the checked manifest.
    # Preserve all other source structure/attributes and the original capture.
    compile_prim = prim
    for key in ("tilelang_pass_configs", "tilelang_compile_flags"):
        if compile_prim.attrs is not None and key in compile_prim.attrs:
            compile_prim = compile_prim.without_attr(key)
    kwargs = dict(options)
    kwargs["pass_configs"] = dict(kwargs["pass_configs"])
    if kwargs["compile_flags"]:
        # JITKernel appends compile_flags to this PassContext key internally.
        kwargs["pass_configs"].pop("tl.device_compile_flags", None)
    for key in ("target", "target_host"):
        kwargs[key] = tilelang.tvm.target.Target(kwargs[key])
    compiled = tilelang.compile(compile_prim, **runtime_options, **kwargs)
    actual_config = {str(k): v for k, v in (compiled.pass_configs or {}).items()}
    if compiled.compile_flags:
        actual_config["tl.device_compile_flags"] = list(actual_config.get("tl.device_compile_flags", [])) + list(compiled.compile_flags)
    if actual_config != options["pass_configs"]:
        raise ValueError("actual compiled PassContext differs from captured configuration")
    return compiled
