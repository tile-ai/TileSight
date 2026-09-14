"""Source dimension binding and explicitly attested runtime-only conditions."""

from copy import deepcopy
from types import SimpleNamespace as NS

import pytest

from tools.capture.source_driver_contract import input_specs, validate_compile_options
from tilesight_tilelang_runtime.source_identity import verify_driver_runtime


def prim(shape):
    return NS(attrs={}, params=("q",), buffer_map={"q": NS(name="Q", shape=shape, dtype="float16")})


def test_symbolic_and_static_buffer_specs_use_explicit_values():
    assert input_specs(prim((1, "seq_len_q", 16, 64)), {"seq_len_q": 8192}) == [
        {"parameter_index": 0, "name": "Q", "shape": [1, 8192, 16, 64], "dtype": "float16"}]
    assert input_specs(prim((8192, 8192)), {})[0]["shape"] == [8192, 8192]
    assert input_specs(prim(("n + 1",)), {"n": 7})[0]["shape"] == [8]


@pytest.mark.parametrize("shape,bindings", [(("n",), {}), ((0,), {}), ((-1,), {})])
def test_unresolved_or_invalid_shape_fails_before_compile(shape, bindings):
    with pytest.raises(ValueError, match="shape"):
        input_specs(prim(shape), bindings)


def test_scalar_abi_and_unresolved_compiler_attributes_are_explicit():
    value = prim((16,))
    value.params = ("n", "q")
    with pytest.raises(ValueError, match="scalar ABI"):
        input_specs(value, {"n": 16})
    value = prim((16,))
    value.attrs["tilelang_compile_flags"] = ["-O3"]
    with pytest.raises(ValueError, match="compile attributes"):
        input_specs(value, {})


def test_compile_options_are_explicit_and_keep_flag_order():
    value = {"pass_configs": {"tl.enable_fast_math": True}, "compile_flags": ["-O3", "--use_fast_math"]}
    assert validate_compile_options(value) is value
    assert validate_compile_options({}) == {}
    for bad in ({"out_idx": []}, {"compile_flags": "-O3"}, {"pass_configs": []}):
        with pytest.raises(ValueError):
            validate_compile_options(bad)


def test_attested_driver_inputs_and_options_are_compared():
    expected = {"inputs": input_specs(prim((8192,)), {}), "compile_options": {}, "compile_options_sha256": "abc"}
    receipt = {"runtime_inputs": deepcopy(expected["inputs"]), "runtime_compile_options": {}, "compile_options_artifact": {"sha256": "abc"}}
    verify_driver_runtime(expected, receipt)
    for key, value in (("runtime_inputs", []), ("runtime_compile_options", {"compile_flags": ["-O0"]}),
                       ("compile_options_artifact", {"sha256": "different"})):
        changed = {**receipt, key: value}
        with pytest.raises(ValueError, match="differ"):
            verify_driver_runtime(expected, changed)
