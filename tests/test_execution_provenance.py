from dataclasses import replace
from types import SimpleNamespace as NS

from tilesight_for_tilelang import KernelRequest
from tilesight_for_tilelang.runtime.provenance import execution_input, compilation_association


def pair(tmp_path):
    source = tmp_path/'kernel.py'
    source.write_text('def factory(): pass')
    req = KernelRequest(str(source), 'factory', {'n': 16}, device_kernel='main_kernel', bindings={'k': 50})
    prim = NS(script=lambda **kw: 'original IR before lowering')
    compiler = {'tilelang_version': 'test', 'tilelang_fingerprint': 'compiler'}
    proof = execution_input(req, prim, compiler)
    return req, prim, compiler, dict(execution_input=proof, kernel_source_sha256='model')


def test_codegen_difference_does_not_block_matching_input(tmp_path):
    req, prim, compiler, left = pair(tmp_path)
    right = dict(execution_input=execution_input(req, prim, compiler), kernel_source_sha256='runtime')
    problems, diagnostics = compilation_association(left, right)
    assert not problems
    assert diagnostics[0]['code'] == 'generated_cuda_differs'
    assert diagnostics[0]['runtime_sha256'] == 'runtime'


def test_same_cuda_cannot_hide_different_inputs_or_compiler(tmp_path):
    req, prim, compiler, left = pair(tmp_path)
    for changed in [replace(req, bindings={'k': 51}), replace(req, factory_args={'n':32}),
                    replace(req, compile_flags=('-O0',)), replace(req, device_kernel='other')]:
        right = dict(execution_input=execution_input(changed, prim, compiler), kernel_source_sha256='model')
        assert compilation_association(left, right)[0]
    right = dict(execution_input=execution_input(req, prim, dict(compiler, tilelang_version='other')),
                 kernel_source_sha256='model')
    assert compilation_association(left, right)[0]
    prim.script = lambda **kw: 'changed IR'
    right['execution_input'] = execution_input(req, prim, compiler)
    assert compilation_association(left, right)[0]


def test_old_receipts_do_not_gain_unverified_association(tmp_path):
    *_, left = pair(tmp_path)
    assert compilation_association(left, {'kernel_source_sha256':'different'})[0]
    assert not compilation_association(left, {'kernel_source_sha256':'model'})[0]
    left['execution_input']['facts']['bindings'] = {'k': 99}
    assert compilation_association(left, {'kernel_source_sha256':'model'})[0] == ['execution input provenance invalid']


def test_unserializable_input_does_not_block_model(tmp_path):
    req, prim, compiler, _ = pair(tmp_path)
    assert execution_input(replace(req, bindings={'native':object()}), prim, compiler)['status'] == 'unavailable'
