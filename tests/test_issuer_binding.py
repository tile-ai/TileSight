"""Structural issuer facts, independent of expressions, scheduling and costs."""
from dataclasses import replace
import json

import pytest

from conftest import needs_tilelang, example_request
from tilesight_for_tilelang.semantics.contracts import (
    BranchFact, ContextNode, ContextSnapshot, ExpressionSnapshot, ScopedExpr, SourceRef,
)
from tilesight_for_tilelang.semantics.issuers import bind_issuers, issuer_report


def node(path=(), *, children=(), predicates=(), branch=None, kind='evaluate', status='interpreted'):
    source = SourceRef(('root',) + tuple(str(i) for i in path))
    context = ContextSnapshot(source, ExpressionSnapshot((), ()), predicates=predicates)
    return ContextNode(kind, source, path, context, children, branch=branch, status=status)


def predicate(value=None):
    return ScopedExpr('condition', value, SourceRef(('condition',)), status='symbolic')


def test_default_identity_and_body_bearing_binding_are_bound_without_compiler():
    body = node((0,), kind='evaluate')
    root = node(children=(('body', body),), kind='binding')
    result = bind_issuers(root)
    assert len(result.scopes) == 1
    assert len(result.bindings) == 2
    assert {b.issuer_ref for b in result.bindings} == {'issuer:cta'}
    assert all(b.status == 'bound' for b in result.bindings)
    assert json.loads(json.dumps(issuer_report(result))) == issuer_report(result)


@pytest.mark.parametrize('classification', ['uniform', 'participant_partition', 'unresolved'])
def test_known_and_unknown_branch_domains_and_parent_restore(classification):
    cond = predicate(object() if classification != 'unresolved' else None)
    first = node((0, 0), predicates=(cond,))
    second = node((0, 1), predicates=(cond,))
    branch = node((0,), children=(('then', first), ('else', second)),
                  kind='branch', branch=BranchFact(cond, classification))
    last = node((1,))
    result = bind_issuers(node(children=(('item', branch), ('item', last)), kind='sequence'))
    bindings = {b.occurrence: b for b in result.bindings}
    assert bindings[(1,)].issuer_ref == 'issuer:cta' and bindings[(1,)].status == 'bound'
    if classification == 'uniform':
        assert len(result.scopes) == 1 and bindings[(0, 0)].status == 'bound'
    else:
        assert len(result.scopes) == 3
        assert result.scopes[1].parent_ref == result.scopes[2].parent_ref == 'issuer:cta'
        assert bindings[(0, 0)].issuer_ref != bindings[(0, 1)].issuer_ref
        assert bindings[(0, 0)].status == ('conditional' if classification == 'unresolved' else 'bound')


def test_non_if_activation_is_conditional_and_unknown_context_has_no_issuer():
    cond = predicate(object())
    child = node((0,), predicates=(cond,))
    result = bind_issuers(node(children=(('body', child),), kind='block_realize'))
    assert result.bindings[-1].status == 'conditional'
    unknown = replace(child, status='unknown_context', children=(('body', node((0, 0))),))
    result = bind_issuers(node(children=(('body', unknown),)))
    assert all(b.issuer_ref is None and b.status == 'unresolved_context' for b in result.bindings[1:])


def test_inactive_nodes_keep_identity_but_do_not_create_roles():
    cond = predicate(object())
    child = node((0,), predicates=(cond,), status='inactive')
    result = bind_issuers(node(children=(('then', child),), kind='branch',
                               branch=BranchFact(cond, 'participant_partition')))
    assert len(result.scopes) == 1
    assert result.bindings[-1].status == 'inactive'


@pytest.mark.parametrize('classification', ['uniform', 'participant_partition'])
def test_conditional_ancestor_survives_classified_descendants_and_sibling_restores(classification):
    outer, inner = predicate(), predicate(object())
    leaf = node((0, 0, 0), predicates=(outer, inner))
    nested = node((0, 0), predicates=(outer,), children=(('then', leaf),), kind='branch',
                  branch=BranchFact(inner, classification))
    branch = node((0,), children=(('then', nested),), kind='branch', branch=BranchFact(outer, 'unresolved'))
    result = bind_issuers(node(children=(('item', branch), ('item', node((1,)))), kind='sequence'))
    bindings = {b.occurrence: b for b in result.bindings}
    assert bindings[(0, 0, 0)].status == 'conditional'
    assert bindings[(1,)].status == 'bound' and bindings[(1,)].issuer_ref == 'issuer:cta'


def test_repeated_same_thread_predicate_fragments_do_not_merge_identities():
    condition = predicate(object())
    def branch(path):
        return node(path, children=(('then', node(path + (0,), predicates=(condition,))),),
                    kind='branch', branch=BranchFact(condition, 'participant_partition'))
    result = bind_issuers(node(children=(('item', branch((0,))), ('item', branch((1,)))), kind='sequence'))
    subsets = result.scopes[1:]
    assert len(subsets) == 2 and subsets[0].scope_id != subsets[1].scope_id
    assert all(scope.parent_ref == 'issuer:cta' for scope in subsets)


@needs_tilelang
@pytest.mark.parametrize('tag', ['threadIdx.x', 'threadIdx.y', 'threadIdx.z'])
def test_nested_thread_subsets_keep_parent_domains_and_uniform_loop_context(tag):
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.structure_pass import analyze_structure, structure_report
    t = tvm.tirx
    tx, k = t.Var('tx', 'int32'), t.Var('k', 'int32')
    axis = t.IterVar(tvm.ir.Range(0, 384), tx, t.IterVar.ThreadIndex, tag)
    source = t.AttrStmt(axis, 'thread_extent', 384, t.SeqStmt([
        t.IfThenElse(tx >= 256, t.SeqStmt([
            t.Evaluate(7), t.IfThenElse(tx < 288, t.For(k, 0, 4, t.ForKind.SERIAL, t.Evaluate(k)), None),
            t.Evaluate(8)]), t.Evaluate(9)), t.Evaluate(10)]))
    result = analyze_structure(source)
    report = structure_report(result)
    scopes = result.issuers.scopes
    assert len(scopes) >= 4
    nested = [s for s in scopes if s.parent_ref not in (None, 'issuer:cta')]
    assert nested and all(s.kind == 'thread_subset' for s in nested)
    assert result.issuers.bindings[-1].issuer_ref == 'issuer:cta'
    assert report['schema_version'] == 5
    assert not result.issues


@needs_tilelang
@pytest.mark.parametrize('example', ['gemm', 'gqa', 'gelu', 'sum'])
def test_primary_examples_public_structure_has_resolvable_issuer_references(example):
    from tilesight_for_tilelang.api import profile_request
    from tilesight_for_tilelang.report import render_structure_markdown
    payload = profile_request(example_request(example), stop_after='structure').payload()
    artifact = payload['structure']
    assert payload['status'] == 'complete'
    def walk(n):
        yield n
        for child in n['children']:
            yield from walk(child['node'])
    nodes = list(walk(artifact['normalized_tree']))
    refs = {n['context_ref'] for n in nodes}
    scopes = artifact['issuers']['scopes']
    identities = {s['scope_id'] for s in scopes}
    bindings = artifact['issuers']['bindings']
    assert len(bindings) == len(nodes) == len({b['context_ref'] for b in bindings})
    assert all(s['context_ref'] in refs and (s['parent_ref'] is None or s['parent_ref'] in identities) for s in scopes)
    assert all(b['context_ref'] in refs and b['issuer_ref'] in identities for b in bindings)
    assert all(n['issuer_status'] != 'not_analyzed' for n in nodes)
    if example in ('gemm', 'gqa'):
        assert any(s['kind'] == 'thread_subset' for s in scopes)
    assert '## Issuer scopes' in render_structure_markdown(payload)
    assert payload['passes']['analysis']['execution_status'] == 'not_run'
