"""P1 operation-local joint count plans; no workload or timing evaluation."""
from types import SimpleNamespace

import pytest
from conftest import needs_tilelang
from tilesight_for_tilelang.semantics.contracts import LoopDomain, ScopedExpr, SourceRef
from tilesight_for_tilelang.semantics.scheduling_plan.multiplicities import (
    analyze_domains, analyze_operation, representative_count)


def native():
    from tilelang import tvm
    return tvm.tirx


def domain(var, count, start=0, name=None, execution='temporal'):
    t = native()
    source = SourceRef((name or var.name,))
    def wrap(value):
        if type(value) is int:
            value = t.IntImm('int32', value)
        return ScopedExpr(value, value, source, status='constant' if isinstance(value,t.IntImm) else 'symbolic')
    return LoopDomain(source, var, wrap(start), wrap(count), execution)


@needs_tilelang

def test_triangle_mean_preserves_nonuniformity_and_original_domains():
    t=native(); k,j=t.Var('k','int32'),t.Var('j','int32')
    outer,inner=domain(k,32),domain(j,k+1)
    result=analyze_domains(outer,(inner,))
    assert result.status=='resolved' and result.mean_occurrences==(33,2)
    assert result.minimum_occurrences==1 and result.maximum_occurrences==32
    assert result.total_occurrences==528 and result.nonuniform
    assert result.domains[0] is inner
    assert result.loop_extents[0].maximum_extent==32
    assert representative_count(result.loop_extents[0])==16
    assert result.cost_binding.startswith('not_run')


@needs_tilelang

def test_joint_nested_sum_is_not_product_of_independent_means():
    t=native(); k,j,i=(t.Var(n,'int32') for n in ('k','j','i'))
    outer=domain(k,4)
    result=analyze_domains(outer,(domain(j,k+1),domain(i,j+1)))
    # Per-round counts are 1, 3, 6, 10.
    assert result.mean_occurrences==(5,1)
    assert result.total_occurrences==20
    assert (result.minimum_occurrences,result.maximum_occurrences)==(1,10)
    assert [x.maximum_extent for x in result.loop_extents]==[4,4]


@needs_tilelang

def test_a_inner_b_of_j_c_keep_operation_local_work_domains():
    t=native(); k,j=t.Var('k','int32'),t.Var('j','int32')
    outer,inner=domain(k,4),domain(j,k+1)
    pipeline=SimpleNamespace(loop=outer)
    a=SimpleNamespace(context=SimpleNamespace(axes=(outer,)))
    b=SimpleNamespace(context=SimpleNamespace(axes=(outer,inner)))
    ra,rb=analyze_operation(a,pipeline),analyze_operation(b,pipeline)
    assert ra.mean_occurrences==(1,1) and ra.domains==()
    assert rb.mean_occurrences==(5,2) and rb.domains==(inner,)
    # B(j)'s summation variable remains symbolic; no arbitrary j=0 replacement.
    assert rb.domains[0].variable.same_as(j)
    assert rb.domains[0].extent.value.same_as(inner.extent.value)


@needs_tilelang

def test_constant_deep_counts_do_not_multiply_pipeline_count():
    t=native(); k,j,i=(t.Var(n,'int32') for n in ('k','j','i'))
    r=analyze_domains(domain(k,8192),(domain(j,32),domain(i,j+1)))
    assert r.mean_occurrences==(528,1) and r.total_occurrences==8192*528
    assert r.evaluations<200 and not r.nonuniform


@needs_tilelang
def test_constant_inner_count_does_not_require_pipeline_trip_binding():
    t=native(); k,j,n=(t.Var(x,'int32') for x in ('k','j','n'))
    r=analyze_domains(domain(k,n),(domain(j,64),))
    assert r.status=='resolved' and r.mean_occurrences==(64,1)
    assert r.minimum_occurrences==r.maximum_occurrences==64
    assert r.total_occurrences is None and not r.nonuniform

    dependent=analyze_domains(domain(k,n),(domain(j,k+1),))
    assert dependent.status=='unresolved'
    assert dependent.reason=='contextual_binding_required'
    assert dependent.mean_occurrences is None


@needs_tilelang

def test_segment_domain_averages_only_original_coordinate_interval():
    t=native(); k,j=t.Var('k','int32'),t.Var('j','int32')
    r=analyze_domains(domain(k,8),(domain(j,k+1),),minimum=4,extent=4)
    assert r.mean_occurrences==(13,2)
    assert (r.minimum_occurrences,r.maximum_occurrences)==(5,8)


@needs_tilelang

def test_guarded_alternatives_are_not_unconditionally_summed():
    t=native(); k,j=t.Var('k','int32'),t.Var('j','int32')
    outer=domain(k,4); inner=domain(j,4)
    r=analyze_domains(outer,(inner,),guards=(j<k,))
    assert r.mean_occurrences==(3,2) and r.total_occurrences==6
    flags=t.decl_buffer((1,),'int32')
    unresolved=analyze_domains(outer,(inner,),guards=(flags[0]>0,))
    assert unresolved.status=='unresolved' and unresolved.reason=='structural_guard_unresolved'
    assert unresolved.mean_occurrences is None


@needs_tilelang

def test_unknown_header_and_budget_never_publish_partial_mean():
    t=native(); k,j,x=(t.Var(n,'int32') for n in ('k','j','x'))
    r=analyze_domains(domain(k,4),(domain(j,x),))
    assert r.status=='unresolved' and r.mean_occurrences is None
    r=analyze_domains(domain(k,1000),(domain(j,k+1),),evaluation_limit=5)
    assert r.reason=='finite_domain_evaluation_limit' and not r.loop_extents
    assert r.mean_occurrences is None


@needs_tilelang

def test_zero_domain_and_nonzero_minimum():
    t=native(); k,j=t.Var('k','int32'),t.Var('j','int32')
    empty=analyze_domains(domain(k,0),(domain(j,k+1),))
    assert empty.status=='empty' and empty.mean_occurrences==(0,1)
    r=analyze_domains(domain(k,3,start=2),(domain(j,k,start=5),))
    assert r.mean_occurrences==(3,1) and r.minimum_occurrences==2
    z=analyze_domains(domain(k,3),(domain(j,0),))
    assert z.mean_occurrences==(0,1)
    assert representative_count(z.loop_extents[0])==0


@needs_tilelang

def test_same_named_coordinates_are_not_interchangeable():
    t=native(); k,other=t.Var('k','int32'),t.Var('k','int32')
    outer=domain(k,4)
    node=SimpleNamespace(context=SimpleNamespace(axes=(domain(other,4),)))
    r=analyze_operation(node,SimpleNamespace(loop=outer))
    assert r.reason=='pipeline_domain_not_in_operation_context'
