from types import SimpleNamespace as S
from tilesight_for_tilelang.frontend.contracts import Module, Expression, Definition, ExecutionContext, Node, Operation, Operand
from tilesight_for_tilelang.frontend.work.control_policy import work_cost_omissions, CONDITION_POLICY
import pytest


def omitted(module):
 return set(work_cost_omissions(module))


def fixture(ws=True):
 m=Module('test'); m.contexts['c']=ExecutionContext('c',None,'root',{}, {},({'axis_id':'k'},),(),(),ws_scope=ws)
 m.expressions={
  'k':Expression('k','Var','int32',(),None,symbol_ref='k'),
  'one':Expression('one','IntImm','int32',(),None),
  'add':Expression('add','Add','int32',(('a','k'),('b','one')),None),
  'pred':Expression('pred','LT','bool',(('a','add'),('b','one')),None)}
 for ref in m.expressions:m.expression_contexts[ref]='c'
 for ref,opcode,dtype in [('add','Add','int32'),('pred','LT','bool')]:
  m.operations[ref]=Operation(ref,ref,'branch',dict(kind='compute',opcode=opcode,completion='immediate',effects=()),
   [],({'result_id':ref,'dtype':dtype},),execution_context_ref='c')
 m.nodes['branch']=Node('branch','branch',None,expr_refs={'predicate':'pred'}, attributes={'ws':dict(marker_origin='thread_partition_barrier_coupling')})
 return m


@pytest.mark.parametrize('ws', [True, False])
def test_condition_slice_is_common_and_any_numeric_use_vetoes(ws):
 m=fixture(ws);assert omitted(m)=={'add','pred'}
 m.definitions['out']=Definition('out','output','store','c',rhs_ref='add')
 assert 'add' not in omitted(m)


def test_runtime_predicate_cost_does_not_require_solving_tensor_contents():
 m=fixture();m.expressions['k']=Expression('k','BufferLoad','int32',(),None,storage_ref='input')
 assert omitted(m)=={'add','pred'}


@pytest.mark.parametrize('opcode',['tirx.if_then_else','tir.if_then_else'])
def test_lazy_protocol_selection_preserves_control_demand(opcode):
 m=fixture()
 # Locators retain lazy selections instead of lifting them to S0 branches.
 # This affects traversal, not the purity of their value-use classification.
 m.expressions['choice']=Expression('choice','Call','int32',
  (('arg:0','pred'),('arg:1','one'),('arg:2','add')),None)
 m.expression_contexts['choice']='c'
 m.operations['choice']=Operation('choice','choice','branch',
  dict(kind='compute',opcode=opcode,completion='immediate',effects=()),[],
  ({'result_id':'choice','dtype':'int32'},),execution_context_ref='c')
 m.operations['address']=Operation('address','address','branch',
  dict(kind='synchronization',opcode='wait',completion='immediate',effects=()),
  [Operand('address/arg:0','address','choice','int32')],(),execution_context_ref='c')
 assert omitted(m)=={'add','pred','choice'}
 m.definitions['out']=Definition('out','output','store','c',rhs_ref='choice')
 assert 'add' not in omitted(m)
 assert 'choice' not in omitted(m)


def test_copy_content_escape_vetoes_protocol_cost():
 m=fixture();m.storages['local']=dict(scope='local.var',dtype='int32',shape=(1,))
 m.definitions['write']=Definition('write','local','store','c',rhs_ref='add')
 m.operations['copy']=Operation('copy','copy','branch',dict(kind='memory',opcode='tl.copy',
  completion='synchronous',effects=((0,'read'),(1,'write')),transfer=True),
  [Operand('copy/arg:0','resource','one','handle',definition_refs=('write',))],(),execution_context_ref='c')
 assert 'add' not in omitted(m)


@pytest.mark.parametrize('physical_election',[True,False])
def test_guarded_coordinate_definition_distinguishes_election_from_runtime_data(physical_election):
 m=fixture()
 m.nodes['branch'].expr_refs={}
 m.expressions['guard']=Expression('guard','Call' if physical_election else 'BufferLoad','bool',
  (('mask','one'),) if physical_election else (),None,storage_ref=None if physical_election else 'input')
 m.expression_contexts['guard']='c'
 if physical_election:
  m.operations['guard']=Operation('guard','guard','branch',
   dict(kind='control',opcode='elect',completion='immediate',effects=(),thread_election={'kind':'one_leader'}),
   [],({'result_id':'guard','dtype':'bool'},),execution_context_ref='c')
 m.definitions['value']=Definition('value','selected','bind','c',rhs_ref='add')
 m.definitions['merge']=Definition('merge','selected','guarded_merge','c',
  alternatives=((((('guard',True),)),'value'),))
 m.contexts['c'].lexical_env['selected']='merge'
 m.expressions['selected']=Expression('selected','Var','int32',(),None,symbol_ref='selected')
 m.expression_contexts['selected']='c'
 m.operations['address']=Operation('address','address','branch',
  dict(kind='synchronization',opcode='wait',completion='immediate',effects=()),
  [Operand('address/arg:0','address','selected','int32')],(),execution_context_ref='c')
 # Unlike pure condition costs, protocol-only omission still needs provenance.
 assert ('add' in omitted(m))==physical_election
 m.definitions['out']=Definition('out','output','store','c',rhs_ref='selected')
 assert 'add' not in omitted(m)


def test_cyclic_private_counter_uses_definition_ids_without_evaluation():
 m=fixture();m.storages['local']=dict(scope='local.var',dtype='int32',shape=(1,))
 m.expressions['k']=Expression('k','BufferLoad','int32',(),None,storage_ref='local')
 m.operations['load']=Operation('load','load','branch',dict(kind='memory',opcode='buffer_load',completion='synchronous',effects=()),
  [Operand('address','address','k','int32',definition_refs=('header',))],({'result_id':'k','dtype':'int32'},),execution_context_ref='c')
 m.definitions['header']=Definition('header','local','loop_header','c',input_refs=('init','next'))
 m.definitions['init']=Definition('init','local','store','c',rhs_ref='one')
 m.definitions['next']=Definition('next','local','store','c',rhs_ref='add')
 assert omitted(m)=={'add','pred'}
 m.definitions['out']=Definition('out','output','store','c',rhs_ref='k')
 assert 'add' not in omitted(m)

def test_coordinate_bounds_are_condition_only_without_actor_classification():
 m=fixture();m.nodes['branch'].attributes={'predicate_attribution':dict(value_axis_ids=('k',),complete=True)}
 assert omitted(m)=={'add','pred'}


def test_data_address_use_vetoes_even_an_established_actor_selector():
 m=fixture()
 m.operations['address']=Operation('address','address','branch',
  dict(kind='address',opcode='address',completion='immediate',effects=()),
  [Operand('address/arg:0','address','add','int32')],(),execution_context_ref='c')
 assert 'add' not in omitted(m)


def test_memory_index_cost_is_not_omitted_by_protocol_use():
 m=fixture()
 m.expressions['read']=Expression('read','BufferLoad','float32',(('index:0','add'),),None,storage_ref='data')
 assert 'add' not in omitted(m)


@pytest.mark.parametrize('ws', [True, False])
def test_barrier_slot_index_remains_ws_protocol_bookkeeping(ws):
 m=fixture(ws);m.nodes['branch'].expr_refs={}
 m.storages['barrier']=dict(scope='shared.barrier',dtype='uint64',shape=(2,))
 m.expressions['barrier_read']=Expression('barrier_read','BufferLoad','uint64',(('index:0','add'),),None,storage_ref='barrier')
 assert omitted(m)==({'add'} if ws else set())


def test_unknown_use_vetoes_protocol_cost_without_a_requirement():
 m=fixture()
 m.expressions['opaque']=Expression('opaque','Call','int32',(('arg:0','add'),),None)
 assert 'add' not in omitted(m)
 assert not m.findings

@pytest.mark.parametrize('scope,extent,mutable,expected',[
 ('shared.dyn',1,False,True),('global',1,False,False),
 ('shared.dyn',4,False,False),('shared.dyn',1,True,False)])
def test_shared_slot_requires_explicit_singleton_tile_barrier_binding(scope,extent,mutable,expected):
 from tilesight_for_tilelang.frontend.work.control_policy import protocol_slot_indices
 m=fixture();m.expressions['one'].raw=1
 if mutable:m.expressions['k']=Expression('k','BufferLoad','int32',(),None,storage_ref='counter')
 m.storages.update(data=dict(scope=scope,dtype='float32',shape=(2,32)),
                   barrier=dict(scope='shared.barrier',dtype='uint64',shape=(2,)))
 m.expressions.update(
  locator=Expression('locator','BufferLoad','float32',(('index:0','add'),('index:1','one')),None,storage_ref='data'),
  barrier=Expression('barrier','BufferLoad','uint64',(('index:0','add'),),None,storage_ref='barrier'),
  extent=Expression('extent','IntImm','int32',(),extent),
  region=Expression('region','Call','handle',(('arg:0','locator'),('arg:1','one'),('arg:2','extent'),('arg:3','one')),None))
 m.operations['region']=Operation('region','region','branch',dict(kind='address',opcode='tl.tileop.region',completion='immediate',effects=()),[],({'result_id':'region','dtype':'handle'},),execution_context_ref='c')
 m.operations['copy']=Operation('copy','copy','branch',dict(kind='memory',opcode='tl.tileop.copy',tile_family='copy',completion='asynchronous',effects=()),[
  Operand('copy/arg:0','address','region','handle'),Operand('copy/annotation/barrier','resource','barrier','uint64')],(),execution_context_ref='c')
 assert ('add' in protocol_slot_indices(m))==expected

def test_proven_protocol_guard_is_eligible_without_a_coordinate_bypass():
 m=fixture()
 m.expressions['pred']=Expression('pred','EQ','bool',(('a','add'),('b','k')),None)
 m.operations['pred'].semantics['opcode']='EQ'
 m.storages['barrier']=dict(scope='shared.barrier',dtype='uint64',shape=(2,))
 m.expressions['barrier']=Expression('barrier','BufferLoad','uint64',(('index:0','k'),),None,storage_ref='barrier')
 m.nodes['branch'].attributes={
  'ws_branch_policy':dict(policy='preserve_protocol'),
  'predicate_attribution':dict(complete=True,value_axis_ids=('k',))}
 assert omitted(m)=={'add','pred'}
 m.nodes['branch'].attributes['predicate_attribution']['data_refs']=('runtime',)
 assert omitted(m)=={'add','pred'}
 m.nodes['branch'].attributes['predicate_attribution']['data_refs']=()
 m.definitions['out']=Definition('out','output','store','c',rhs_ref='pred')
 assert not omitted(m)


def test_condition_omission_keeps_source_conditions_and_uses_explicit_policy():
 m=fixture();m.nodes['branch'].attributes={}
 before=dict(m.nodes['branch'].expr_refs)
 assert work_cost_omissions(m)=={'add':CONDITION_POLICY,'pred':CONDITION_POLICY}
 assert m.nodes['branch'].expr_refs==before
 assert not m.findings


@pytest.mark.parametrize('ws', [True, False])
def test_condition_read_and_its_address_remain_priced(ws):
 m=fixture(ws)
 m.expressions['read']=Expression('read','BufferLoad','int32',(('index:0','add'),),None,storage_ref='data')
 m.expression_contexts['read']='c'
 m.expressions['pred']=Expression('pred','LT','bool',(('a','read'),('b','one')),None)
 m.operations['read']=Operation('read','read','branch',
  dict(kind='memory',opcode='buffer_load',completion='synchronous',effects=(('self','read'),)),
  [],({'result_id':'read','dtype':'int32'},),execution_context_ref='c')
 assert omitted(m)=={'pred'}


def test_floating_point_condition_input_is_actual_data_compute():
 m=fixture()
 m.expressions['add'].dtype='float32'
 m.operations['add'].result_specs=({'result_id':'add','dtype':'float32'},)
 assert omitted(m)=={'pred'}


def test_while_predicate_uses_same_cost_ownership():
 m=fixture();m.nodes['branch'].kind='while'
 m.nodes['branch'].expr_refs={'condition':'pred'}
 assert omitted(m)=={'add','pred'}


def test_data_select_does_not_turn_its_condition_into_a_payload():
 m=fixture();m.nodes['branch'].expr_refs={}
 m.expressions['choice']=Expression('choice','Select','int32',
  (('condition','pred'),('true_value','one'),('false_value','k')),None)
 m.expression_contexts['choice']='c'
 m.operations['choice']=Operation('choice','choice','branch',
  dict(kind='compute',opcode='Select',completion='immediate',effects=()),[],
  ({'result_id':'choice','dtype':'int32'},),execution_context_ref='c')
 m.definitions['out']=Definition('out','output','store','c',rhs_ref='choice')
 assert omitted(m)=={'add','pred'}


def test_summary_exposes_cost_policy_without_detailed_module_dump():
 from tilesight_for_tilelang.frontend.pipeline import report
 m=fixture()
 for op in m.operations.values():
  op.work=dict(disposition='dependency_only',policy_dispositions=[dict(policy_ref=CONDITION_POLICY)])
 result=report(m,details=False)
 assert result['module'] is None
 assert result['summary']['work_cost_policies']=={CONDITION_POLICY:2}
