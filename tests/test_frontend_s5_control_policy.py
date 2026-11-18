from types import SimpleNamespace as S
from tilesight_for_tilelang.frontend.contracts import Module, Expression, Definition, ExecutionContext, Node, Operation, Operand
from tilesight_for_tilelang.frontend.work.control_policy import bookkeeping_operations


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
 m.nodes['branch']=Node('branch','branch',None,expr_refs={'predicate':'pred'})
 return m


def test_control_slice_ws_only_and_any_numeric_use_vetoes():
 m=fixture();assert bookkeeping_operations(m)=={'add','pred'}
 assert not bookkeeping_operations(fixture(False))
 m.definitions['out']=Definition('out','output','store','c',rhs_ref='add')
 assert 'add' not in bookkeeping_operations(m)


def test_runtime_tensor_predicate_is_not_bookkeeping():
 m=fixture();m.expressions['k']=Expression('k','BufferLoad','int32',(),None,storage_ref='input')
 assert not bookkeeping_operations(m)


def test_copy_content_escape_vetoes_control_cost_but_not_pointer_arithmetic():
 m=fixture();m.storages['local']=dict(scope='local.var',dtype='int32',shape=(1,))
 m.definitions['write']=Definition('write','local','store','c',rhs_ref='add')
 m.operations['copy']=Operation('copy','copy','branch',dict(kind='memory',opcode='tl.copy',
  completion='synchronous',effects=((0,'read'),(1,'write')),transfer=True),
  [Operand('copy/arg:0','resource','one','handle',definition_refs=('write',))],(),execution_context_ref='c')
 assert 'add' not in bookkeeping_operations(m)


def test_cyclic_private_counter_uses_definition_ids_without_evaluation():
 m=fixture();m.storages['local']=dict(scope='local.var',dtype='int32',shape=(1,))
 m.expressions['k']=Expression('k','BufferLoad','int32',(),None,storage_ref='local')
 m.operations['load']=Operation('load','load','branch',dict(kind='memory',opcode='buffer_load',completion='synchronous',effects=()),
  [Operand('address','address','k','int32',definition_refs=('header',))],({'result_id':'k','dtype':'int32'},),execution_context_ref='c')
 m.definitions['header']=Definition('header','local','loop_header','c',input_refs=('init','next'))
 m.definitions['init']=Definition('init','local','store','c',rhs_ref='one')
 m.definitions['next']=Definition('next','local','store','c',rhs_ref='add')
 assert bookkeeping_operations(m)=={'add','pred'}
 m.definitions['out']=Definition('out','output','store','c',rhs_ref='k')
 assert 'add' not in bookkeeping_operations(m)
