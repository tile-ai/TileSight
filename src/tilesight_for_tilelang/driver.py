"""Run one kernel request on the GPU for an NCU capture.

    python -m tilesight_for_tilelang.driver --entry ENTRY.json --receipt RECEIPT.json --warmup 5

``ENTRY.json`` holds the ``KernelRequest`` fields plus optional ``compile_flags``.
The kernel is compiled by TileLang with the request's target and pass configs,
called ``--warmup`` times, and then once more between ``cudaProfilerStart`` and
``cudaProfilerStop`` (capture with ``profile_from_start=off``). Buffers use runtime
recipes, or legacy binding contents/zero defaults, restored after warmup. The receipt records the device and the SHA-256 of
the compiled CUDA source, which the joint analysis compares with the model's.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

from .entry import KernelRequest, resolve
from .runtime_identity import input_policy, bindings_digest


def validate_content(value, size):
    """Same flat-values/fill convention as input bindings; no silent truncation."""
    import math
    if isinstance(value, dict) and set(value) == {'fill'}:
        values = [value['fill']]
    elif isinstance(value, (list, tuple)) and len(value) == size:
        values = value
    else:
        raise ValueError('buffer contents require exact flat values or a fill record')
    if any(type(v) not in (int, float, bool) or not math.isfinite(v) for v in values):
        raise ValueError('buffer contents must be finite numeric values')
    return value


def contiguous_layout(shape, strides, offset):
    """Explicit contiguous strides are equivalent to omitted strides."""
    if offset != 0:
        return False
    expected, step = [], 1
    for extent in reversed(shape):
        expected.insert(0, step)
        step *= extent
    return not strides or list(strides) == expected


def scalar_argument(name, dtype, bindings):
    """Marshal an explicitly bound scalar according to the original kernel ABI."""
    import math
    value = bindings.get(name)
    if dtype.startswith(('int', 'uint')) and type(value) is int:
        return value
    if dtype in ('float32', 'float64') and type(value) in (int, float) and math.isfinite(value):
        result = float(value)
        if dtype == 'float32' and abs(result) > 3.4028234663852886e38:
            raise ValueError('float32 scalar out of range: ' + name)
        return result
    raise ValueError('driver requires a bound finite scalar matching ' + dtype + ': ' + name)


def _bound_integer(expr: Any, bindings: Dict[str, Any]) -> Optional[int]:
    """Evaluate launch-input layout expressions from declared scalar bindings only."""
    if type(expr) is int:
        return expr
    from tilelang import tvm
    t = tvm.tirx
    replacements = {}
    def visit(node):
        if isinstance(node, t.Var) and str(node.dtype).startswith(('int', 'uint')):
            value = bindings.get(str(node.name))
            if type(value) is int:
                replacements[node] = t.IntImm(node.dtype, value)
    t.stmt_functor.post_order_visit(expr, visit)
    value = tvm.arith.Analyzer().simplify(t.stmt_functor.substitute(expr, replacements))
    return int(value) if isinstance(value, t.IntImm) else None


def _shape(buffer: Any, bindings: Dict[str, Any]) -> List[int]:
    shape = [_bound_integer(extent, bindings) for extent in buffer.shape]
    if any(n is None or n < 0 for n in shape):
        raise ValueError("buffer %s requires nonnegative bound extents" % buffer.name)
    return shape


def main(argv: Any = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--entry", required=True)
    parser.add_argument("--receipt", required=True)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--admission-status")
    args = parser.parse_args(argv)
    import tilelang
    import torch
    from tilelang import tvm
    from .runtime.admission import initialize_cuda
    initialize_cuda(torch, args.admission_status)

    with open(args.entry, encoding="utf-8") as stream:
        entry = json.load(stream)
    request = KernelRequest(**entry)
    resolved = resolve(request)
    compile_flags = list(resolved.compile_flags) if resolved.compile_flags is not None else None
    prim_func = resolved.prim_func
    from .runtime.provenance import execution_input
    from .capture import compiler_identity
    execution = execution_input(replace(request, pass_configs=dict(resolved.pass_configs),
        compile_flags=resolved.compile_flags), prim_func, compiler_identity())
    target = tvm.target.Target({"kind": "cuda", "arch": request.target_arch})
    kernel = tilelang.compile(prim_func, out_idx=[], target=target, pass_configs=dict(resolved.pass_configs),
                              compile_flags=compile_flags)
    source = kernel.get_kernel_source()
    # Preserve exact compiler output even when later allocation or launch fails.
    # Compare the actual runtime source, never a normalized or overwritten copy.
    source_path = Path(args.receipt).with_suffix('.kernel.cu')
    source_path.parent.mkdir(parents=True, exist_ok=True)
    source_path.write_text(source, encoding='utf-8', newline='')
    bindings = dict(request.bindings)
    from .runtime.inputs import buffer_recipe, reset_buffer
    recipes = dict(request.runtime_inputs)
    tensors, buffer_inputs = [], []
    used_contents = set()
    used_recipes = set()
    initialization = []
    for param in prim_func.params:
        buffer = prim_func.buffer_map.get(param)
        if buffer is None:
            name = str(param.name)
            tensors.append(scalar_argument(name, str(param.dtype), bindings))
            used_contents.add(name)
            continue
        shape = _shape(buffer, bindings)
        strides = [_bound_integer(x, bindings) for x in buffer.strides]
        if not contiguous_layout(shape, strides, _bound_integer(buffer.elem_offset, bindings)):
            raise ValueError('driver requires contiguous zero-offset input buffers')
        dtype = getattr(torch, str(buffer.dtype))
        tensor = torch.zeros(shape, dtype=dtype, device='cuda')
        content = bindings.get(buffer.name)
        if content is not None:
            validate_content(content, tensor.numel())
            used_contents.add(buffer.name)
        recipe, recipe_names = buffer_recipe(recipes, str(buffer.name), str(param.name),
                                             shape, str(buffer.dtype), content)
        used_recipes.update(recipe_names)
        tensors.append(tensor)
        buffer_inputs.append((tensor, recipe, content))
        initialization.append(dict(buffer=str(buffer.name), shape=shape, dtype=str(buffer.dtype),
            recipe=recipe, source='runtime_recipe' if recipe is not None else
            ('binding' if content is not None else 'zero_default')))
    if set(recipes) - used_recipes:
        raise ValueError('runtime recipes do not name original kernel buffers: ' +
                         ', '.join(sorted(set(recipes) - used_recipes)))
    unused = {name for name, value in bindings.items() if type(value) is not int} - used_contents
    if unused:
        raise ValueError('input contents do not name original kernel buffers: ' + ', '.join(sorted(unused)))

    def reset_inputs():
        for tensor, recipe, content in buffer_inputs:
            reset_buffer(tensor, recipe, content)

    reset_inputs()
    # Small samples are audit evidence, not a full-content hash. Read before
    # warmup so they do not perturb the measured kernel's cache preparation.
    for record, (tensor, _, _) in zip(initialization, buffer_inputs):
        flat = tensor.flatten()
        def sample(values):
            # Preserve int64 indices exactly; fp8 needs conversion for tolist.
            if str(values.dtype).startswith('torch.float8'):
                values = values.float()
            return values.cpu().tolist()
        record['first_values'] = sample(flat[:4])
        record['last_values'] = sample(flat[-4:])
    for _ in range(args.warmup):
        kernel(*tensors)
    torch.cuda.synchronize()
    reset_inputs()
    torch.cuda.synchronize()
    properties = torch.cuda.get_device_properties(0)
    uuid = str(properties.uuid)
    uuid = uuid if uuid.startswith("GPU-") else "GPU-" + uuid
    clocks = subprocess.run(["nvidia-smi", "--id=" + uuid, "--query-gpu=clocks.sm,clocks.mem,driver_version",
                             "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
    receipt = {
        "device_uuid": uuid, "device_name": properties.name, "sm_count": properties.multi_processor_count,
        "nvidia_smi_clocks_sm_mem_driver": clocks, "tilelang_version": tilelang.__version__,
        "execution_input": execution,
        "kernel_source_path": str(source_path.resolve()),
        "kernel_source_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "pass_configs": {k: v for k, v in resolved.pass_configs}, "compile_flags": compile_flags,
        "target_arch": request.target_arch, "bindings_digest": bindings_digest(bindings),
        "input_policy": input_policy(request),
        "input_initialization": initialization,
        "inputs": [{"shape": list(t.shape), "dtype": str(t.dtype).replace("torch.", "")}
                   if isinstance(t, torch.Tensor) else {"scalar": t} for t in tensors],
        "input_values": input_policy(request) if recipes else "declared_bindings_or_zeros",
        "warmup": args.warmup, "target_calls": 1,
    }
    with open(args.receipt, "w", encoding="utf-8") as stream:
        json.dump(receipt, stream, indent=1)
    torch.cuda.cudart().cudaProfilerStart()
    kernel(*tensors)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
