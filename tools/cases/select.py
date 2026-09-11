"""Select explicit >=8K fixtures; selection is not model routing."""
import argparse
import hashlib
import json
import math
from copy import deepcopy
from collections import defaultdict
from pathlib import Path


def size_evidence(row):
    p = {k.lower(): v for k, v in row['parameters'].items()}
    name = row['nodeid'].lower()
    if p.get('tune') or p.get('autotune'):
        return None
    if row.get('fixed_input_recipe'):
        value = math.prod(row['fixed_input_recipe']['input_shape'])
        return {'metric': 'official_test_literal_input_elements', 'value': value,
                'source_line': row['fixed_input_recipe']['source_line']} if value >= 8192 else None
    if isinstance(p.get('kernel_class'), str) and type(p.get('n_total')) is int:
        return {'metric': 'declared_supplement_input_elements', 'value': p['n_total']} if p['n_total'] >= 8192 else None
    if 'test_gemv_' in name:
        axes = [p[k] for k in ('m', 'n', 'k') if type(p.get(k)) is int]
        return {'metric': 'minimum_nonunit_matrix_axes', 'value': min(axes)} if len(axes) == 2 and min(axes) >= 8192 else None
    if 'test_grouped_gemm' in name and type(p.get('batch_sum')) is int:
        axes = [p.get(k, 0) for k in ('batch_sum', 'n', 'k')]
        return {'metric': 'minimum_total_rows_n_k', 'value': min(axes)} if min(axes) >= 8192 else None
    if 'test_fft' in name and type(p.get('n')) is int:
        return {'metric': 'fft_length', 'value': p['n']} if p['n'] >= 8192 else None
    if any(x in name for x in ('recurrence.py', 'test_engram_decode', 'test_ssd_decode', 'test_mhc_')):
        if type(p.get('batch')) is int and p['batch'] >= 8192:
            return {'metric': 'independent_decode_or_token_rows', 'value': p['batch']}
    if 'gemm' in name or 'test_bmm' in name:
        if all(type(p.get(k)) is int and p[k] >= 8192 for k in ('m', 'n', 'k')):
            return {'metric': 'minimum_m_n_k', 'value': min(p[k] for k in ('m', 'n', 'k'))}
        return None
    if '/attention/' in name:
        values = [p[k] for k in ('seq_len', 'seq_len_kv', 'seqlen_kv', 's_kv', 'c_seq_len')
                  if type(p.get(k)) is int]
        values += [max(p[k]) for k in ('kv_lens', 'seqlens_k') if isinstance(p.get(k), list) and p[k]]
        return {'metric': 'kv_sequence_length', 'value': max(values)} if values and max(values) >= 8192 else None
    if any(x in name for x in ('reduce', 'argmax', 'argmin', 'norm', 'softmax', 'logsumexp', 'cumulative')):
        spatial = p.get('spatial')
        if isinstance(spatial, list) and spatial and all(type(v) is int and v > 0 for v in spatial):
            count = math.prod(spatial)
            if 'batch_norm' in name:
                count *= p.get('n', 1)
            elif 'group_norm' in name and type(p.get('c')) is int and type(p.get('g')) is int:
                count *= p['c'] // p['g']
            if count >= 8192:
                return {'metric': 'normalization_reduced_elements', 'value': count}
        shape = p.get('shape')
        if isinstance(shape, list) and all(type(v) is int for v in shape):
            dims = p.get('dims', p.get('dim', -1))
            dims = list(range(len(shape))) if dims is None else ([dims] if type(dims) is int else dims)
            if isinstance(dims, list) and all(type(d) is int and -len(shape) <= d < len(shape) for d in dims):
                value = math.prod(shape[d] for d in dims)
                return {'metric': 'reduced_elements', 'value': value} if value >= 8192 else None
        if type(p.get('m')) is int and type(p.get('n')) is int and p['n'] >= 8192:
            return {'metric': 'row_width', 'value': p['n']}
        return None
    for key in ('seq_len', 'seq_len_kv'):
        if type(p.get(key)) is int and p[key] >= 8192:
            return {'metric': key, 'value': p[key]}
    if 'test_fused_gated' in name and all(type(p.get(k)) is int for k in ('m', 'n')):
        return {'metric': 'input_elements', 'value': p['m'] * p['n']} if p['m'] * p['n'] >= 8192 else None
    if type(p.get('num_tokens')) is int and p['num_tokens'] >= 8192:
        return {'metric': 'token_count', 'value': p['num_tokens']}
    if all(type(p.get(k)) is int for k in ('num_chunks', 'chunk_len')) and p['num_chunks'] * p['chunk_len'] >= 8192:
        return {'metric': 'total_chunked_sequence_length', 'value': p['num_chunks'] * p['chunk_len']}
    for key in ('n_total', 'numel', 'num_elements'):
        if type(p.get(key)) is int and p[key] >= 8192:
            return {'metric': key, 'value': p[key]}
    for key in ('input_shape', 'a_shape', 'x_shape', 'shape'):
        value = p.get(key)
        if isinstance(value, list) and value and all(type(v) is int and v > 0 for v in value):
            count = math.prod(value)
            if count >= 8192:
                return {'metric': key + '_elements', 'value': count}
    if any(x in name for x in ('convolution', 'test_pool')):
        keys = ['n', 'c_in'] + [k for k in ('l', 'h', 'w', 'd', 'l_in', 'h_in', 'w_in', 'd_in') if k in p]
        if len(keys) >= 3 and all(type(p.get(k)) is int for k in keys):
            count = math.prod(p[k] for k in keys)
            if count >= 8192:
                return {'metric': 'input_elements', 'value': count, 'fields': keys}
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--collection', type=Path, required=True)
    parser.add_argument('--reconciliation', type=Path)
    parser.add_argument('--collection-wide', action='store_true',
                        help='Consider all collected test entries without a historical kernel whitelist')
    parser.add_argument('--tileops-revision')
    parser.add_argument('--input-values', type=Path,
                        help='Revision-bound explicit model input values keyed by canonical test id')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--expand-parameters', action='store_true',
                        help='Explicit large-size bindings for existing scalar-parameter fixtures; never alter model logic')
    parser.add_argument('--deduplicate-kernels', action='store_true',
                        help='Avoid repeated tests of one previously observed kernel; preserve alternative recipes')
    parser.add_argument('--kernel-inventory', type=Path)
    parser.add_argument('--retain-cases', type=Path,
                        help='Keep already scheduled cases and their IDs when extending the inventory')
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--fixed-recipes', type=Path,
                        help='Explicit source-backed sizes for official tests with local literal shapes')
    parser.add_argument('--supplement-collection', type=Path,
                        help='Collected tools/fixtures tests; kernel_class is a coverage hint, never a model route')
    args = parser.parse_args()
    if args.collection_wide:
        if not args.tileops_revision or args.reconciliation or args.deduplicate_kernels:
            parser.error('collection-wide requires --tileops-revision, without reconciliation or historical kernel deduplication')
    elif not args.reconciliation:
        parser.error('--reconciliation is required unless --collection-wide is selected')
    collection = json.loads(args.collection.read_text(encoding='utf-8'))
    if args.collection_wide and (collection.get('tileops_revision') != args.tileops_revision or
                                not collection.get('tileops_test_sources_sha256')):
        raise ValueError('collection does not prove the requested TileOps revision and test source set')
    if collection['collection_errors']:
        raise ValueError('official fixture collection failed')
    supplemental_prefixes = set()
    if args.supplement_collection:
        supplement = json.loads(args.supplement_collection.read_text(encoding='utf-8'))
        if supplement['collection_errors']:
            raise ValueError('supplemental fixture collection failed')
        if args.collection_wide and any(supplement.get(key) != collection.get(key) for key in
                                       ('tileops_revision', 'tileops_test_sources_sha256')):
            raise ValueError('supplemental collection differs from official checkout')
        collection['tests'].extend(supplement['tests'])
        supplemental_prefixes = {r['nodeid'].split('[')[0] for r in supplement['tests']}
    rec = ({'tileops_revision': args.tileops_revision, 'rows': [],
            'representative_test_ids': [r['nodeid'] for r in collection['tests']]}
           if args.collection_wide else json.loads(args.reconciliation.read_text(encoding='utf-8')))
    input_values = {}
    if args.input_values:
        document = json.loads(args.input_values.read_text(encoding='utf-8'))
        if document['tileops_revision'] != rec['tileops_revision']:
            raise ValueError('input value recipes have a different TileOps revision')
        input_values = document['tests']
        if not isinstance(input_values, dict) or any(not isinstance(values, dict) for values in input_values.values()):
            raise ValueError('input value recipes must map test IDs to objects')
        if set(input_values) - {r['nodeid'] for r in collection['tests']}:
            raise ValueError('input value recipes refer to uncollected tests')
    recipes = {}
    if args.fixed_recipes:
        fixed = json.loads(args.fixed_recipes.read_text(encoding='utf-8'))
        if fixed['tileops_revision'] != rec['tileops_revision']:
            raise ValueError('fixed fixture sizes refer to a different source revision')
        recipes = fixed['recipes']
    known = {x.split('[')[0] for x in rec['representative_test_ids']}
    known.update(x.split('[')[0] for row in rec['rows'] for x in row.get('observed_test_ids', []))
    known.update(supplemental_prefixes)
    groups = defaultdict(list)
    for row in collection['tests']:
        prefix = row['nodeid'].split('[')[0]
        if prefix not in known:
            continue
        row = deepcopy(row)
        row['fixture_origin'] = 'tools_supplement' if prefix in supplemental_prefixes else 'official_tileops_test'
        if prefix in recipes:
            row['fixed_input_recipe'] = recipes[prefix]
        if args.expand_parameters:
            parameters = row['parameters']
            override = {}
            lower = {k.lower(): k for k in parameters}
            if 'test_gemv_' in prefix:
                override = {k: max(8192, parameters[k]) for k in ('m', 'n', 'k') if type(parameters.get(k)) is int}
            elif 'test_grouped_gemm' in prefix and 'batch_sum' in parameters:
                override = {k: max(8192, parameters[k]) for k in ('batch_sum', 'N', 'K') if type(parameters.get(k)) is int}
            elif 'test_fft' in prefix and type(parameters.get('n')) is int:
                override['n'] = max(8192, parameters['n'])
            elif any(x in prefix for x in ('recurrence.py', 'test_engram_decode', 'test_ssd_decode', 'test_mhc_')) and type(parameters.get('batch')) is int:
                override['batch'] = max(8192, parameters['batch'])
            elif 'gemm' in prefix.lower() or 'test_bmm' in prefix.lower():
                if all(k in lower and type(parameters[lower[k]]) is int for k in ('m', 'n', 'k')):
                    override = {lower[k]: max(8192, parameters[lower[k]]) for k in ('m', 'n', 'k')}
            elif '/attention/' in prefix:
                for k in ('seq_len', 'seq_len_kv', 'seqlen_kv', 's_kv', 'c_seq_len'):
                    if type(parameters.get(k)) is int:
                        override[k] = max(8192, parameters[k])
                if 'decode' not in prefix and type(parameters.get('seq_len_q')) is int and override:
                    override['seq_len_q'] = max(8192, parameters['seq_len_q'])
            elif any(x in prefix for x in ('reduce', 'argmax', 'argmin', 'norm', 'softmax', 'logsumexp', 'cumulative')):
                if type(parameters.get('m')) is int and type(parameters.get('n')) is int:
                    override['n'] = max(8192, parameters['n'])
                spatial = parameters.get('spatial')
                if isinstance(spatial, list) and spatial and all(type(v) is int and v > 0 for v in spatial):
                    multiplier = math.prod(spatial[:-1])
                    if 'batch_norm' in prefix:
                        multiplier *= parameters.get('N', parameters.get('n', 1))
                    elif 'group_norm' in prefix and type(parameters.get('c')) is int and type(parameters.get('g')) is int:
                        multiplier *= parameters['c'] // parameters['g']
                    override['spatial'] = spatial[:-1] + [max(spatial[-1], math.ceil(8192 / multiplier))]
            elif type(parameters.get('n_total')) is int:
                override['n_total'] = max(1 << 26, parameters['n_total'])
            elif type(parameters.get('seq_len')) is int:
                override['seq_len'] = max(8192, parameters['seq_len'])
            elif type(parameters.get('num_tokens')) is int:
                override['num_tokens'] = max(8192, parameters['num_tokens'])
            elif all(type(parameters.get(k)) is int for k in ('num_chunks', 'chunk_len')) and parameters['chunk_len'] > 0:
                override['num_chunks'] = max(parameters['num_chunks'], math.ceil(8192 / parameters['chunk_len']))
            override = {k: v for k, v in override.items() if parameters[k] != v}
            if override:
                row['original_parameters'] = deepcopy(parameters)
                row['parameter_overrides'] = override
                parameters.update(override)
        evidence = size_evidence(row)
        if evidence is None:
            continue
        variants = {k: v for k, v in row['parameters'].items()
                    if k in ('op_cls', 'op_name', 'reduce_type', 'reduction', 'rounding_mode', 'strategy', 'approximate', 'groups', 'kernel_size', 'return_indices', 'training', 'dtype', 'causal', 'is_causal')}
        groups[(prefix, json.dumps(variants, sort_keys=True))].append({**row, 'size_evidence': evidence})
    selected = []
    for group in groups.values():
        group.sort(key=lambda r: ('torch.float16' not in json.dumps(r['parameters']),
                                 r['size_evidence']['value'], r['nodeid']))
        row = group[0]
        if row['nodeid'] in input_values:
            row['model_input_values'] = input_values[row['nodeid']]
        identity = row['nodeid'] + (json.dumps(row['parameter_overrides'], sort_keys=True) if row.get('parameter_overrides') else '')
        if row.get('model_input_values'):
            identity += json.dumps(row['model_input_values'], sort_keys=True)
        row['case_id'] = hashlib.sha256(identity.encode()).hexdigest()[:16]
        row['expected_kernel_classes'] = [r['kernel_class'] for r in rec['rows']
                                         if row['nodeid'] in r.get('observed_test_ids', [])]
        if row['nodeid'].split('[')[0] in supplemental_prefixes:
            hint = row['parameters'].get('kernel_class')
            row['expected_kernel_classes'] = [hint] if hint else []
        if not row['expected_kernel_classes']:
            row['expected_kernel_classes'] = [r['kernel_class'] for r in rec['rows']
                if any(t.split('[')[0] == row['nodeid'].split('[')[0] for t in r.get('observed_test_ids', []))]
        selected.append(row)
    selected.sort(key=lambda r: r['nodeid'])
    alternatives = []
    if args.deduplicate_kernels:
        seen = set()
        retained = []
        ranked = sorted(selected, key=lambda r: (r['size_evidence']['value'] < (1 << 26) if r['size_evidence']['metric'] == 'n_total' else False,
                                                any(w in r['nodeid'] for w in ('conformance', 'edge', 'special_values', 'compile')),
                                                r['nodeid']))
        for row in ranked:
            expected = row['expected_kernel_classes']
            # Supplemental recipes are explicit coverage/parameter probes. For
            # example, scalar Lerp weight=0 and weight=.3 must remain separate
            # even though they instantiate the same Python Kernel class.
            if len(expected) == 1 and expected[0] in seen and row.get('fixture_origin') != 'tools_supplement':
                alternatives.append(row)
                continue
            retained.append(row)
            if len(expected) == 1:
                seen.add(expected[0])
        selected = sorted(retained, key=lambda r: r['nodeid'])
    if args.retain_cases:
        prior = json.loads(args.retain_cases.read_text(encoding='utf-8'))
        if prior['tileops_revision'] != rec['tileops_revision']:
            raise ValueError('cannot merge case recipes from a different TileOps revision')
        selected_by_id = {r['case_id']: r for r in selected}
        selected_by_id.update({r['case_id']: r for r in prior['cases']})
        selected = sorted(selected_by_id.values(), key=lambda r: r['nodeid'])
        alternatives = [r for r in alternatives if r['case_id'] not in selected_by_id]
    baseline = {}
    if args.baseline:
        baseline = {r['kernel_class']: r for r in json.loads(args.baseline.read_text(encoding='utf-8'))['payload']['rows']}
    covered = {r['nodeid'].split('[')[0] for r in selected}
    payload = {'schema': 'large-tileops-inventory/v1', 'collection_count': len(collection['tests']),
               'collection_errors': collection['collection_errors'], 'tileops_revision': rec['tileops_revision'],
               'selection': 'one official test body per known entry and operation variant; >=8192; explicit parameter overrides recorded' if args.expand_parameters else 'one official case per known test entry and operation variant; >=8192; no parameter mutation',
               'cases': selected, 'alternative_cases': alternatives, 'uncovered_test_entries': sorted(known - covered),
               'coverage_warning': 'Selected test entries are not equivalent to covered kernel classes; reconcile actual dispatch after execution.'}
    payload['selection_scope'] = 'all_collected_entries' if args.collection_wide else 'historical_observed_entries'
    if args.collection_wide:
        payload['tileops_test_sources_sha256'] = collection['tileops_test_sources_sha256']
    if args.collection_wide:
        payload['selection'] = 'one >=8192 case per collected test body and operation variant; any explicit parameter overrides recorded; no historical kernel whitelist'
    if args.kernel_inventory:
        catalog = json.loads(args.kernel_inventory.read_text(encoding='utf-8'))
        payload['kernel_inventory'] = [{
            'kernel_class': row['kernel_class'], 'op_classes': row['op_classes'],
            'source_file': row['source_file'], 'source_digest': row['source_digest'],
            'static_extern_candidate': row['static_extern_candidate'],
            'candidate_case_ids': [r['case_id'] for r in selected if row['kernel_class'] in r['expected_kernel_classes']],
            'alternative_case_ids': [r['case_id'] for r in alternatives if row['kernel_class'] in r['expected_kernel_classes']],
            'status': 'pending_actual_dispatch' if any(row['kernel_class'] in r['expected_kernel_classes'] for r in selected) else 'needs_large_fixture',
            'historical_source_only': {
                'status': baseline.get(row['kernel_class'], {}).get('disposition', 'no_representative_observation'),
                'test_id': baseline.get(row['kernel_class'], {}).get('test_id'),
                'scope': 'original_parameters_model_only_not_current_coverage',
            },
        } for row in catalog['kernels']]
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps({'selected': len(selected), 'uncovered_test_entries': len(known-covered)}))


if __name__ == '__main__':
    main()
