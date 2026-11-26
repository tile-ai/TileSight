from types import SimpleNamespace as NS

import pytest

from tools.tileops_cases.core import bindings


class Param:
    def __init__(self,name):
        self.name=name


def test_scalar_parameter_index_survives_lowered_parameter_rename():
    handles=[Param('Q'),Param('K'),Param('V')]
    scalar=Param('seqlen_kv')
    prim=NS(params=(*handles,scalar),buffer_map={p:NS(name=p.name,shape=()) for p in handles})
    case={'input_values':{'real_seqlen_kv':{
        'kind':'scalar','parameter_index':3,'dtype':'int32','value':8192}}}
    assert bindings(case,prim)=={'real_seqlen_kv':8192,'seqlen_kv':8192}


def test_scalar_parameter_index_must_name_a_scalar_parameter():
    parameter=Param('Q')
    prim=NS(params=(parameter,),buffer_map={parameter:NS(shape=())})
    case={'input_values':{'length':{'kind':'scalar','parameter_index':0,'value':8}}}
    with pytest.raises(ValueError,match='buffer parameter'):
        bindings(case,prim)


def test_float_scalar_keeps_value_and_abi_name():
    parameter = Param('alpha_pre')
    prim = NS(params=(parameter,), buffer_map={})
    case = {'input_values': {'alpha': {
        'kind': 'scalar', 'parameter_index': 0, 'dtype': 'float32', 'value': 0.1}}}
    assert bindings(case, prim) == {'alpha_pre': 0.1}
