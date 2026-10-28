"""Report files for one profile: JSON, a self-contained HTML page, CSV tables and a Perfetto trace.

The JSON payload is the source of truth; HTML and CSV only render it. The
Perfetto trace is TileSight's own export of the one-CTA-per-SM analysis.
"""

from __future__ import annotations

import csv
import html
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from .api import Profile, SCHEMA
from .semantics.emission import annotate_trace
from .progress import interpretation_issues


def _issues(payload):
    progress = payload.get('analysis_progress') or {}
    return progress['issues'] if 'issues' in progress else interpretation_issues(progress)


def _publish(temporary: str, path: Path) -> None:
    umask = os.umask(0)
    os.umask(umask)
    os.chmod(temporary, 0o666 & ~umask)
    os.replace(temporary, path)


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=str(path.parent))
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(text)
        _publish(temporary, path)
    except BaseException:
        if os.path.exists(temporary):
            os.unlink(temporary)
        raise


def write_json(profile: Profile, path: Any) -> Path:
    target = Path(path)
    _atomic_write(target, json.dumps(profile.payload(), indent=1, sort_keys=True, default=str) + "\n")
    return target


def render_selection_markdown(payload):
    artifact = payload.get('selection') or {}
    lines = ['# Branch selection report', '', artifact.get('notice', ''), '']
    for title, value in (('Summary', artifact.get('summary')), ('Selections', artifact.get('selections')),
                         ('Thread participation findings', artifact.get('participation_issues')),
                         ('Context findings (including loop bounds)', artifact.get('context_issues')),
                         ('Original structure summary', artifact.get('original_structure_summary'))):
        lines += ['## ' + title, '', '```json', json.dumps(value, indent=2, ensure_ascii=False), '```', '']
    projected = {**payload, 'structure': artifact}
    lines += [render_structure_markdown(projected).replace('# Recursive structure report',
               '## Selected structure details', 1)]
    return '\n'.join(lines)


def render_structure_markdown(payload):
    """Render stage artifacts, never reinterpret source expressions."""
    artifact = payload.get('structure') or {}
    summary = artifact.get('summary') or {}
    lines = ['# Recursive structure report', '',
             'Scope: entry, capture and recursive structure only. Workload, dependencies and latency were not analyzed.',
             '', '| Stage | Execution | Coverage / reason |', '| --- | --- | --- |']
    for name, stage in payload.get('passes', {}).items():
        lines.append('| %s | %s | %s |' % (name, stage.get('execution_status'),
                     stage.get('coverage_status') or stage.get('reason') or '—'))
    lines += ['', '## Summary', '', '```json', json.dumps(summary, indent=2, ensure_ascii=False), '```']
    lines += ['', '## Issuer scopes', '',
              'Issuer IDs are structural identities, not independent hardware resources or completion-order constraints.',
              '', '```json', json.dumps((artifact.get('issuers') or {}).get('scopes', []),
                                       indent=2, ensure_ascii=False), '```']
    lines += ['', '## Operation and access inventory', '',
              'Unsolved source operands shared by independent workload and dependency consumers. '
              'Storage/view identities and symbolic coordinates do not imply verified overlap or effective traffic.',
              '', '```json', json.dumps(artifact.get('operation_sites', []), indent=2, ensure_ascii=False), '```']
    queries = artifact.get('expression_queries') or {}
    lines += ['', '## Position-aware expression queries', '',
              'Only structure headers and predicates are query roots. Runtime values and deferred state are retained, not executed.',
              'Definition IDs belong to this captured kernel; use IDs combine with context occurrences for interpretation.',
              '', '```json', json.dumps(queries, indent=2, ensure_ascii=False), '```']
    for key, title in (('raw_tree', 'Original structure'), ('normalized_tree', 'Contextual structure')):
        lines += ['', '## ' + title, '', '```text']
        def walk(node, level=0, role='root'):
            detail = node.get('context_status', '')
            attrs = node.get('attributes') or {}
            detail += ' ' + '; '.join(k + '=' + str(v).replace('\n', ' ')[:180]
                                     for k, v in attrs.items() if k in ('condition', 'extent', 'min', 'attr_key', 'value'))
            ranges = node.get('ranges') or []
            if ranges:
                detail += ' ranges=' + json.dumps(ranges, ensure_ascii=False)
            if node.get('context_ref'):
                detail += ' context=' + node['context_ref']
            if node.get('issuer_status'):
                detail += ' issuer=' + str(node.get('issuer_ref')) + ' (' + node['issuer_status'] + ')'
            if node.get('loop'):
                loop = node['loop']
                detail += ' loop=' + json.dumps({key: loop[key] for key in
                    ('axis_ref', 'variable', 'minimum', 'extent')}, ensure_ascii=False)
            if node.get('branch'):
                detail += ' branch=' + json.dumps(node['branch'], ensure_ascii=False)
            if node.get('participation'):
                detail += ' participation=' + json.dumps(node['participation'], ensure_ascii=False)
            if node.get('execution_condition'):
                detail += ' execution_condition=' + json.dumps(node['execution_condition'], ensure_ascii=False)
            if node.get('predicates'):
                detail += ' predicates=' + json.dumps(node['predicates'], ensure_ascii=False)
            if node.get('gaps'):
                detail += ' diagnostics=' + json.dumps(node['gaps'], ensure_ascii=False)
            lines.append('  ' * level + '%s: %s [%s] %s' % (role, node.get('kind'), node.get('source'), detail.strip()))
            for child in node.get('children', []):
                walk(child['node'], level + 1, child['role'])
        if artifact.get(key):
            walk(artifact[key])
        else:
            lines.append('Not available; see stage outcome.')
        lines.append('```')
    lines += ['', '## Input and stage diagnostics', '', '```json',
              json.dumps({'input_issues': artifact.get('input_issues', []),
                          'stage_problem': payload.get('refusal'),
                          'structure_issues': summary.get('issues', [])}, indent=2, ensure_ascii=False), '```', '']
    return '\n'.join(lines)


def render_workload_markdown(payload):
    """Render local work without summing conditions, loops or participants."""
    work = payload.get('workload') or {}
    lines = ['# Single-operation workload report', '',
             'Scope: per invocation. Counts below are fact entries, not execution counts.',
             'Aggregation, dependencies, Program, hardware pricing and latency were not analyzed.', '',
             '## Stage outcomes', '', '```json', json.dumps(payload.get('passes', {}), indent=2), '```',
             '', '## Local workload summary', '', '```json', json.dumps(work.get('summary'), indent=2), '```',
             '', '## Inherited context limitations', '', '```json',
             json.dumps(work.get('inherited_context', {}), indent=2), '```', '',
             '## Operation facts', '',
             'Declared bytes are not bounds-clipped effective accesses or physical traffic. '
             'Inactive/conditional candidates are not unconditional work.']
    if not work:
        lines += ['', 'Workload artifact unavailable; no zero-work result is implied.', '', '```json',
                  json.dumps(payload.get('refusal'), indent=2), '```']
    for i, op in enumerate(work.get('operations', [])):
        lines += ['', '### Operation %d' % i, '', '```json', json.dumps(op, indent=2), '```']
    lines += ['', '## Workload expression queries', '', '```json',
              json.dumps(work.get('queries', {}), indent=2), '```', '', '## Preserved structure artifact', '',
              'The same report.json contains structure trees, issuer scopes, input findings and query identities.',
              '```json', json.dumps((payload.get('structure') or {}).get('summary', {}), indent=2), '```', '']
    return '\n'.join(lines)


# --------------------------------------------------------------------------- CSV

_COMPILER_SCHEDULE_FIELDS = (
    "source_loop", "iterations", "statements", "async_stages", "completion_obligations",
    "coordinate_rule", "limitation",
)


def _schedule_value(value: Any, *, indent: Optional[int] = None) -> str:
    """Render the existing JSON value without interpreting scheduling evidence."""
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=indent)


def _csv(path: Path, header: Sequence[str], rows: Iterable[Sequence[Any]]) -> Path:
    with tempfile.NamedTemporaryFile("w", newline="", encoding="utf-8", dir=str(path.parent), delete=False,
                                     prefix=path.name + ".") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)
    _publish(stream.name, path)
    return path


def write_tables(payload: Dict[str, Any], directory: Path) -> List[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    out = [_csv(directory / "diagnoses.csv", ("kind", "status", "severity", "scope", "summary"),
                ((d["kind"], d["status"], d["severity"], d["scope"], d["summary"]) for d in payload.get("diagnoses", ())))]
    progress = payload.get("analysis_progress") or {}
    dispatch = (payload.get("program") or {}).get("cta_dispatch")
    if dispatch:
        out.append(_csv(directory / "cta_dispatch.csv", ("field", "value"),
                        ((key, _schedule_value(value)) for key, value in dispatch.items())))
    if progress.get("source_structure"):
        out.append(_csv(directory / "source_progress.csv", ("source", "kind", "collection_state", "attributes"),
                        ((n["source"], n["kind"], n["collection_state"], json.dumps(n["attributes"]))
                         for n in progress["source_structure"])))
    issues = _issues(payload)
    if issues:
        columns = ("stage", "source", "code", "message", "sources", "occurrence",
                   "evidence_path", "affected_outputs")
        out.append(_csv(directory / "analysis_gaps.csv", columns,
                        ([_schedule_value(gap[k]) if gap[k] is not None else "unspecified"
                          for k in columns] for gap in issues)))
    if payload.get('source_coverage'):
        out.append(_csv(directory / 'source_coverage.csv', ('field', 'value'),
                        ((key, _schedule_value(value)) for key, value in payload['source_coverage'].items())))
    if "ops" in payload:
        resources = sorted({r for op in payload["ops"] for r in op["service_s"]})
        out.append(_csv(directory / "ops.csv",
                        ["path", "kind", "count", "completion_latency_s", "ddr_read_bytes", "l2_read_request_bytes",
                         "adapter_operation", "source_nodes", "source_origin"]
                        + ["service_%s_s" % r for r in resources],
                        ([op["path"], op["kind"], op["count"], op["latency_s"], op["traffic"]["ddr_read_bytes"],
                          op["traffic"]["l2_read_request_bytes"], (op.get("source") or {}).get("adapter_operation"),
                          json.dumps((op.get("source") or {}).get("source_nodes", [])),
                          (op.get("source") or {}).get("origin")] + [op["service_s"].get(r, 0.0) for r in resources]
                         for op in payload["ops"])))
        out.append(_csv(directory / "loops.csv",
                        ("path", "trips", "total_s", "selected_ii_s", "resource_ii_s", "recurrence_ii_s", "credit_ii_s"),
                        ((loop["path"], loop["trips"], loop["total_s"]) + tuple(
                            (loop["ii"] or {}).get(k) for k in ("selected_ii_s", "resource_ii_s", "recurrence_ii_s",
                                                                "credit_ii_s"))
                         for loop in payload["loops"])))
    ordinary = (payload.get("emission") or {}).get("ordinary_data") or {}
    if ordinary:
        columns = ("kind", "source_product", "target_product", "source_site", "target_site",
                   "launch", "basis", "scope", "detail", "case", "relation_id", "case_domain",
                   "source_operand", "target_operand", "intersection",
                   "source_rounds", "target_rounds", "axis_equations", "events", "status")
        out.append(_csv(directory / "ordinary_dependencies.csv", columns,
            ([json.dumps(c[k]) if isinstance(c[k], (tuple, list, dict)) else c[k] for k in columns]
             for c in (
                 *({**row, "status": "consumed"} for row in ordinary.get("consumed", ())),
                 *({**row, "status": "empty"} for row in ordinary.get("empty_relations", ()))))))
        out.append(_csv(directory / "ordinary_gaps.csv", ("reason",),
                        ((g,) for g in ordinary.get("gaps", ()))))
    protocol = (payload.get("emission") or {}).get("protocol") or {}
    if protocol.get("effects"):
        columns = ("event_id", "effect_index", "source_node", "call", "treatment", "rule", "relations", "evidence")
        out.append(_csv(directory / "effects.csv", columns,
                        ([json.dumps(e[k]) if isinstance(e[k], (list, tuple)) else e[k] for k in columns]
                         for e in protocol["effects"])))
    if protocol.get("boundary_approximations"):
        out.append(_csv(directory / "boundary_assumptions.csv", ("actor", "policy", "limitation", "work_changes"),
                        ((p["actor"], p["policy"], p["limitation"], json.dumps(p["work_changes"], default=str))
                         for p in protocol["boundary_approximations"])))
    if protocol.get("compiler_pipeline_schedules"):
        out.append(_csv(directory / "compiler_pipeline_schedules.csv", _COMPILER_SCHEDULE_FIELDS,
                        ([_schedule_value(witness[field]) for field in _COMPILER_SCHEDULE_FIELDS]
                         for witness in protocol["compiler_pipeline_schedules"])))
    return out


# --------------------------------------------------------------------------- HTML

_CSS = """
:root{--bg:#fbfbfa;--fg:#1d1f21;--muted:#5f6368;--line:#e2e2df;--card:#fff;--warn:#b3541e;--ok:#2f7d4f;--info:#3b5b8c;--bar:#3b5b8c}
@media (prefers-color-scheme:dark){:root{--bg:#15171a;--fg:#e6e6e3;--muted:#a0a4a8;--line:#2c2f33;--card:#1c1f23;--warn:#e58a4e;--ok:#5fbf86;--info:#8fb0e0;--bar:#8fb0e0}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.5 system-ui,-apple-system,Segoe UI,sans-serif}
main{max-width:1100px;margin:0 auto;padding:24px 16px 48px}h1{font-size:22px;margin:0 0 4px}h2{font-size:16px;margin:28px 0 8px}
.muted{color:var(--muted)}.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px 14px;overflow-x:auto}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:10px;margin-top:14px}.kpi b{display:block;font-size:20px}
table{border-collapse:collapse;width:100%}th,td{text-align:left;padding:5px 8px;border-bottom:1px solid var(--line);vertical-align:top}
th{font-weight:600;color:var(--muted);font-size:12px}td.n{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.chip{display:inline-block;border-radius:10px;padding:0 8px;font-size:12px;border:1px solid currentColor;white-space:nowrap}
.detected.warning{color:var(--warn)}.detected.info{color:var(--info)}.not_detected{color:var(--ok)}.inconclusive,.not_evaluated{color:var(--muted)}
.bar{display:inline-block;height:8px;background:var(--bar);border-radius:2px;vertical-align:middle;margin-right:6px}
code{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12px}ul{margin:4px 0;padding-left:20px}
.evidence{margin:0;white-space:pre-wrap;overflow-wrap:anywhere}
"""


def _e(value: Any) -> str:
    return html.escape(str(value))


def _us(seconds: Optional[float]) -> str:
    return "n/a" if seconds is None else "%.2f µs" % (seconds * 1e6)


def _ns(seconds: Optional[float]) -> str:
    return "n/a" if seconds is None else "%.1f ns" % (seconds * 1e9)


def _bytes(value: Optional[float]) -> str:
    if value is None:
        return "n/a"
    for unit, scale in (("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
        if value >= scale:
            return "%.2f %s" % (value / scale, unit)
    return "%.0f B" % value


def _table(header: Sequence[str], rows: Iterable[Sequence[str]], numeric: Sequence[int] = ()) -> str:
    head = "".join("<th>%s</th>" % _e(h) for h in header)
    body = "".join("<tr>%s</tr>" % "".join('<td%s>%s</td>' % (' class="n"' if i in numeric else "", cell)
                                           for i, cell in enumerate(row)) for row in rows)
    return '<div class="card"><table><thead><tr>%s</tr></thead><tbody>%s</tbody></table></div>' % (head, body)


def _bars(values: Dict[str, float], n: int = 4) -> str:
    items = list(values.items())[:n]
    return "<br>".join('<span class="bar" style="width:%dpx"></span>%s %.0f%%' % (max(1, int(80 * min(u, 1.0))), _e(r), 100 * u)
                       for r, u in items)


def render_dependency_markdown(payload):
    dependency = payload.get('dependency') or {}
    lines = ['# Dependency-stage report', '',
             'Scope: source operations and dependency facts. No workload, scheduling or latency analysis.', '',
             'An empty relation list does not establish independence when relation analysis is not_run.', '']
    for title, value in (
        ('Stage execution', payload.get('passes', {})),
        ('Entry or stage failure', payload.get('refusal')),
        ('Dependency summary', dependency.get('summary')),
        ('Relation analysis', dependency.get('relation_analysis', {'execution_status': 'not_run', 'reason': 'upstream_not_completed'})),
        ('Operation endpoints and original accesses', dependency.get('endpoints', [])),
        ('WS structure references', dependency.get('ws_groups', [])),
        ('Thread partitions (not automatically WS)', dependency.get('thread_partitions', [])),
        ('Relations', dependency.get('relations', [])),
        ('Ordinary scopes, data candidates and retained synchronization', dependency.get('ordinary', {})),
        ('Local findings', dependency.get('issues', [])),
        ('Inherited context', dependency.get('inherited_context', {})),
        ('Structure summary', (payload.get('structure') or {}).get('summary', {})),
    ):
        lines += ['## ' + title, '', '```json', json.dumps(value, indent=2, ensure_ascii=False), '```', '']
    lines += ['Full original/contextual trees, issuer scopes and query records are retained in report.json.', '']
    return '\n'.join(lines)


def _stage_renderer(scope):
    return {'structure': render_structure_markdown, 'selection': render_selection_markdown, 'workload': render_workload_markdown,
            'dependency': render_dependency_markdown, 'execution-structure': render_execution_structure_markdown,
            'pipeline-analysis': render_pipeline_analysis_markdown,
            'region-layout': render_region_layout_markdown,
            'region-segments': render_region_segments_markdown,
            'region-composition': render_region_composition_markdown}[scope]


def render_region_composition_markdown(payload):
    artifact = payload.get('region_composition') or {}
    lines = ['# Region composition report', '',
             'P3-C assembles Sequence/Loop/group references to P2 and P3-B products. '
             'Source requirements, assumptions and backend serial projections remain distinct. '
             'Program emission and latency have not run.', '']
    for title, value in (
        ('A input contract', {k: (payload.get('region_layout') or {}).get(k) for k in ('schema', 'canonical_product', 'projection_role')}),
        ('Stage execution', payload.get('passes', {})), ('Entry or stage failure', payload.get('refusal')),
        ('Summary', artifact.get('summary')), ('Assembled structure', artifact.get('tree')),
        ('Segments', artifact.get('segments', {})), ('Endpoint placement', artifact.get('placements', {})),
        ('Constraint disposition', artifact.get('relations', [])), ('Loop reconstruction', artifact.get('loops', {})),
        ('Target requirements', artifact.get('target_requirements', [])),
        ('Full upstream report references', artifact.get('upstream_report_refs', [])),
        ('P3-B results', payload.get('region_segments')), ('Assembly diagnostics', artifact.get('assembly_diagnostics', [])),
        ('Assumptions', artifact.get('assumptions', [])), ('Local diagnostics', artifact.get('diagnostics', [])),
        ('P3 loop completion assumptions', artifact.get('loop_completion_assumptions', [])),
        ('Inherited context', artifact.get('inherited_context', {})),
    ):
        lines += ['## ' + title, '', '```json', json.dumps(value, indent=2, ensure_ascii=False), '```', '']
    return '\n'.join(lines)


def render_region_segments_markdown(payload):
    artifact = payload.get('region_segments') or {}
    lines = ['# Region segment analysis report', '',
             'P3-B local dependencies and operation references. No scheduling or timing.', '']
    for title, value in (('Stage execution', payload.get('passes', {})),
        ('A input contract', {k: (payload.get('region_layout') or {}).get(k) for k in ('schema', 'canonical_product', 'projection_role')}),
        ('Entry or stage failure', payload.get('refusal')), ('Summary', artifact.get('summary')),
        ('Segment table', artifact.get('segments', {})), ('Local evaluation table', artifact.get('evaluations', {})),
        ('Chain analysis', artifact.get('chains', {})), ('Operation endpoints', artifact.get('operations', [])),
        ('Event dependencies', artifact.get('dependencies', [])), ('Loop completion boundaries', artifact.get('boundaries', {})),
        ('Group fork and join', artifact.get('groups', {})), ('Protocol records', artifact.get('protocols', [])),
        ('Explicit synchronizations', artifact.get('synchronizations', [])),
        ('Collectives', artifact.get('collectives', [])), ('Scalar references', artifact.get('scalar_references', [])),
        ('Source findings', artifact.get('source_findings', [])), ('Completion frontiers', artifact.get('completion_frontiers', {})),
        ('Diagnostics', artifact.get('diagnostics', [])), ('Assumptions', artifact.get('assumptions', [])),
        ('External value provenance', artifact.get('external_value_references', [])),
        ('Inherited context', artifact.get('inherited_context', {}))):
        lines += ['## ' + title, '', '```json', json.dumps(value, indent=2, ensure_ascii=False), '```', '']
    return '\n'.join(lines)


def render_region_layout_markdown(payload):
    artifact = payload.get('region_layout') or {}
    if artifact.get('canonical_product') == 'reduction_chains':
        lines = ['# Region reduction report', '',
                 'P3-A preserves loop containment as reduction chains and reconstruction records. '
                 'Loop headers and participant contexts are retained. '
                 'B/C, Program emission and latency have not run.', '']
        for title, value in (
            ('Entry or stage failure', payload.get('refusal')),
            ('Stage execution', payload.get('passes')), ('Summary', artifact.get('summary')),
            ('Root chain', artifact.get('root_chain')), ('Reduction chains', artifact.get('chains')),
            ('Loop compression records', artifact.get('loops')),
            ('Explicit group composition', artifact.get('groups')),
            ('Region domains and grouping', artifact.get('contexts')),
            ('Source reconstruction', artifact.get('reductions')),
            ('Instance ownership', artifact.get('ownership')),
            ('Operation instance facts', artifact.get('instance_facts')),
            ('Local diagnostics', artifact.get('diagnostics')),
            ('Inherited findings', artifact.get('inherited_context'))):
            lines += ['## ' + title, '', '```json', json.dumps(value, indent=2, ensure_ascii=False), '```', '']
        return '\n'.join(lines)
    lines = ['# Region layout report', '',
             'P3-A preserves loop containment and partitions loop-free segments. '
             'Segment dependency analysis, Program emission and latency have not run.', '',
             '## Region hierarchy', '']
    def tree(node, depth=0, role='root'):
        if not node:
            return
        lines.append('  ' * depth + '- ' + role + ': ' + node['kind'] + ' `' + node['region_id'] + '`')
        for child in node.get('children', []):
            tree(child['node'], depth + 1, child['role'])
    tree(artifact.get('tree'))
    lines.append('')
    for title, value in (
        ('Stage execution', payload.get('passes', {})), ('Entry or stage failure', payload.get('refusal')),
        ('Summary', artifact.get('summary')), ('Segments', artifact.get('segments', [])),
        ('Region domains and grouping', artifact.get('tree')),
        ('P2 references', artifact.get('p2_references', [])), ('Instance ownership', artifact.get('ownership', [])),
        ('Local diagnostics', artifact.get('diagnostics', [])),
        ('Inherited findings', artifact.get('inherited_context', {})),
    ):
        lines += ['## ' + title, '', '```json', json.dumps(value, indent=2, ensure_ascii=False), '```', '']
    return '\n'.join(lines)


def render_pipeline_analysis_markdown(payload):
    artifact = payload.get('pipeline_analysis') or {}
    lines = ['# Pipeline analysis report', '',
             'P2 analyzes Pipeline-local relations. Execution completion does not imply complete relation coverage. '
             'WS conversion, P3 composition, Program emission and latency have not run.', '']
    sections = [('Stage execution', payload.get('passes', {})),
                ('Entry or stage failure', payload.get('refusal')),
                ('Summary', artifact.get('summary')),
                ('Assumptions', artifact.get('assumptions', [])),
                ('Conditional value decisions', artifact.get('conditional_values', [])),
                ('Deferred scopes', artifact.get('deferred_scopes', [])),
                ('Inherited context', artifact.get('inherited_context', {}))]
    sections.extend(('Pipeline ' + scope['scope_id'], scope) for scope in artifact.get('scopes', []))
    for title, value in sections:
        lines += ['## ' + title, '', '```json', json.dumps(value, indent=2, ensure_ascii=False), '```', '']
    lines += ['P1 source structure and P2 instance ownership are retained together in report.json.', '']
    return '\n'.join(lines)


def render_execution_structure_markdown(payload):
    artifact = payload.get('execution_structure') or {}
    lines = ['# Execution-structure report', '',
             'P1 structural normalization only. WS is identified, not converted. '
             'Workload, dependency analysis, scheduling and latency were not run.', '']
    def tree(node, depth=0):
        if not node:
            return
        lines.append('  ' * depth + '- ' + node['kind'] + ' `' + node['node_id'] + '`' +
                     (' — ' + node['reason'] if node.get('reason') else ''))
        for child in node.get('children', []):
            tree(child['node'], depth + 1)
    lines += ['## Target structure', '']
    tree(artifact.get('target_tree'))
    lines.append('')
    for title, value in (
        ('Stage execution', payload.get('passes', {})),
        ('Entry or stage failure', payload.get('refusal')),
        ('Summary', artifact.get('summary')),
        ('Local diagnostics', artifact.get('diagnostics', [])),
        ('Transformation assumptions', artifact.get('assumptions', [])),
        ('Conditional value decisions', artifact.get('conditional_values', [])),
        ('Instance policy', artifact.get('policy')),
        ('Pipeline scopes', artifact.get('pipeline_scopes', [])),
        ('Serial expansion plans', artifact.get('expansions', [])),
        ('Contiguous Pipeline segments', artifact.get('segments', [])),
        ('Parameter domains', artifact.get('parameter_domains', [])),
        ('Cyclic buffer regions', artifact.get('slot_regions', [])),
        ('Per-operation aggregation and nonuniformity', artifact.get('multiplicity_plans', [])),
        ('Target operation instances', artifact.get('instances', [])),
        ('Selected scenarios and excluded sources', dict(selections=artifact.get('selections', []), exclusions=artifact.get('excluded_sources', []))),
        ('WS structure references', artifact.get('ws_groups', [])),
        ('Operation ownership and execution domains', artifact.get('operations', [])),
        ('Inherited context', artifact.get('inherited_context', {})),
    ):
        lines += ['## ' + title, '', '```json', json.dumps(value, indent=2, ensure_ascii=False), '```', '']
    lines += ['Full retained subtrees and source mappings are available in report.json.', '']
    return '\n'.join(lines)


def render_html(payload: Dict[str, Any]) -> str:
    if payload.get('analysis_scope') in ('structure', 'selection', 'workload', 'dependency', 'execution-structure', 'pipeline-analysis', 'region-layout', 'region-segments', 'region-composition'):
        renderer = _stage_renderer(payload['analysis_scope'])
        return ('<!doctype html><html lang="en"><meta charset="utf-8">'
                '<title>Staged analysis report</title>'
                '<style>body{font:15px system-ui;margin:2rem}pre{white-space:pre-wrap;overflow-wrap:anywhere}</style>'
                '<body><pre>' + html.escape(renderer(payload)) + '</pre></body></html>')
    request = payload["request"]
    launch = payload.get("launch", {})
    title = "%s:%s" % (Path(request["file"]).name, request["function"])
    parts = ['<!doctype html><html lang="en"><head><meta charset="utf-8">'
             '<meta name="viewport" content="width=device-width,initial-scale=1">'
             "<title>TileSight profile</title><style>%s</style></head><body><main>" % _CSS,
             "<h1>%s</h1><div class=\"muted\">%s · target %s · %s</div>"
             % (_e(title), _e(launch.get("symbol", "")), _e(request["target_arch"]), _e(payload["status"]))]
    if payload["status"] != "complete" and not payload.get('estimate'):
        refusal = payload.get("refusal") or {}
        heading = "Incomplete analysis" if payload["status"] == "partial" else "Analysis unavailable"
        parts.append('<h2>%s</h2><div class="card"><b>%s</b><p>%s</p></div>'
                     % (_e(heading), _e(refusal.get("code", "")), _e(refusal.get("message", ""))))
    progress = payload.get("analysis_progress") or {}
    issues = _issues(payload)
    if issues:
        parts.append('<h2>Parsing and interpretation diagnostics</h2>')
        parts.append('<p>Recorded gaps and deferred interpretations, not kernel-validity verdicts. '
                     'Locations refer to the captured IR. Unspecified impact has not been assessed; '
                     'affected results are not certified by these records. '
                     'Only visited analysis is covered; repeated records may share a cause.</p>')
        parts.append(_table(('stage', 'IR source / occurrence', 'reason', 'affected outputs', 'evidence path'), (
            (_e(g['stage'] or 'unspecified'),
             _e(_schedule_value(g['sources']) if g['sources'] else 'unspecified') + '<br>' +
             _e(_schedule_value(g['occurrence']) if g['occurrence'] is not None else 'unspecified'),
             _e(g['code']) + '<br>' + _e(g['message']),
             _e(_schedule_value(g['affected_outputs']) if g['affected_outputs'] is not None else 'unspecified'),
             _e(g['evidence_path'])) for g in issues)))
    if progress.get("interruption"):
        gap = progress["interruption"]
        parts.append("<h2>Retained analysis progress</h2>")
        parts.append(('<p>No complete latency or execution timeline is available. '
                     'Raw structure is not interpreted work; unvisited nodes have unknown effects. '
                     'Retained target checkpoints are diagnostic-only.</p>') if not payload.get('estimate') else
                     '<p>A prior diagnostic checkpoint is retained below; the available estimate describes the represented Program.</p>')
        parts.append(_table(("stage", "source occurrence", "diagnostic"), [
            (_e(gap["stage"]), _e(gap.get("source") or "not localized"), _e(gap.get("code", "")))]))
        if progress.get("source_structure"):
            parts.append(_table(("source occurrence", "structure", "collection state"), (
                (_e(n["source"]), _e(n["kind"]), _e(n["collection_state"]))
                for n in progress["source_structure"])))
        if progress.get("collected") or progress.get("interpretations") or progress.get("target"):
            parts.append('<details><summary>Collected facts and interpretation checkpoints</summary>'
                         '<pre class="evidence"><code>%s</code></pre></details>' % _e(json.dumps({
                             k: progress.get(k, {}) for k in ("collected", "interpretations", "target")}, indent=2)))
    estimate = payload.get("estimate")
    coverage = payload.get('source_coverage') or {}
    if estimate and coverage.get('source_semantics_complete') is not True:
        parts.append('<h2>Qualified prediction</h2><div class="card">'
                     '%s<ul>%s</ul></div>' % (_e(_coverage_message(coverage)),
                     ''.join('<li>%s</li>' % _e(reason) for reason in coverage.get('limitations', ()))))
    if estimate:
        residency = payload.get("residency", {})
        resident = estimate["resident_ctas_per_sm"]
        bound = ", ".join(residency.get("binding", ()))
        if residency.get("ctas_per_sm") not in (None, resident):
            resident_text = "%d (NCU; TileSight %d, %s)" % (resident, residency["ctas_per_sm"], bound)
        else:
            resident_text = "%d (%s)" % (resident, bound)
        kpis = [("Estimated kernel time", _us(estimate["kernel_body_s"])),
                ("Resident CTAs per SM", resident_text),
                ("Grid × threads", "%s × %d" % (" × ".join(str(v) for v in launch.get("grid", {}).values()), launch.get("threads", 0))),
                ("Waves (one CTA per SM)", str(estimate["waves_single_cta"]))]
        observation = payload.get("observation")
        if observation:
            kpis.insert(1, ("Measured kernel time", _us(observation["kernel_time_s"])))
        parts.append('<div class="kpis">%s</div>' % "".join('<div class="card kpi"><span class="muted">%s</span><b>%s</b></div>'
                                                           % (_e(k), _e(v)) for k, v in kpis))
        if estimate["composition"] != "single_cta":
            parts.append('<p class="muted">%d resident CTAs per SM are composed with TileSight\'s per-SM resource bound; '
                         "if resident CTAs never overlapped different resources the time would be %s.</p>"
                         % (estimate["resident_ctas_per_sm"], _e(_us(estimate["upper_s"]))))
    observation = payload.get("observation")
    if observation:
        parts.append("<h2>Measurement</h2>")
        association = observation["association"]
        if association["status"] != "matched":
            parts.append('<div class="card">The observation does not match this kernel: %s. Nothing was adopted.</div>'
                         % _e("; ".join(association["problems"])))
        else:
            parts.append(_table(("step", "estimate"), ((_e(s["step"]), _us(s["kernel_body_s"])) for s in observation["steps"]),
                                numeric=(1,)))
            parts.append("<p></p>")

            def fmt(quantity: str, value: Any) -> str:
                if value is None:
                    return "n/a"
                if "(s)" in quantity:
                    return _us(value)
                if "bytes" in quantity:
                    return _bytes(value)
                return "%.4g" % value
            parts.append(_table(("quantity", "model", "measured", "model / measured"), (
                (_e(r["quantity"]), fmt(r["quantity"], r["model"]), fmt(r["quantity"], r["measured"]),
                 "n/a" if r["ratio"] is None else "%.2f" % r["ratio"]) for r in observation.get("comparison", ())),
                numeric=(1, 2, 3)))
    if payload.get("diagnoses"):
        parts.append("<h2>Diagnoses</h2>")
        parts.append(_table(("status", "kind", "scope", "finding"), (
            ('<span class="chip %s %s">%s</span>' % (_e(d["status"]), _e(d["severity"]), _e(d["status"].replace("_", " "))),
             _e(d["kind"]), _e(d["scope"]), _e(d["summary"])) for d in payload["diagnoses"])))
    if payload.get("loops"):
        parts.append("<h2>Loops</h2>")
        parts.append(_table(("loop", "trips", "time", "II selected", "resource", "recurrence", "credit", "busy per iteration"), (
            (_e(loop["path"]), _e(loop["trips"]), _us(loop["total_s"]),
             _ns((loop["ii"] or {}).get("selected_ii_s")), _ns((loop["ii"] or {}).get("resource_ii_s")),
             _ns((loop["ii"] or {}).get("recurrence_ii_s")), _ns((loop["ii"] or {}).get("credit_ii_s")),
             _bars({r: s / loop["ii"]["selected_ii_s"] for r, s in sorted(loop["service_per_iteration_s"].items(), key=lambda x: -x[1])})
             if loop["ii"] and loop["ii"].get("selected_ii_s") else "")
            for loop in payload["loops"]), numeric=(1, 2, 3, 4, 5, 6)))
    if payload.get("ops"):
        parts.append("<h2>Operations</h2>")
        parts.append(_table(("operation", "kind", "count", "latency", "service per execution", "DRAM read"), (
            ("<code>%s</code>" % _e(op["path"]), _e(op["kind"]), _e(op["count"]), _ns(op["latency_s"]),
             ", ".join("%s %s" % (_e(r), _ns(s)) for r, s in sorted(op["service_s"].items(), key=lambda x: -x[1])[:3]),
             _bytes(op["traffic"]["ddr_read_bytes"])) for op in payload["ops"]), numeric=(2, 3, 5)))
    if payload.get("traffic"):
        t = payload["traffic"]
        parts.append("<h2>Global traffic</h2>")
        parts.append(_table(("", "read", "write"), (
            ("payload", _bytes(t["payload_read_bytes"]), _bytes(t["payload_write_bytes"])),
            ("L1.5 requests", _bytes(t["l1_5_read_request_bytes"]), _bytes(t["l1_5_write_request_bytes"])),
            ("L2 requests", _bytes(t["l2_read_request_bytes"]), _bytes(t["l2_write_request_bytes"])),
            ("DRAM", _bytes(t["ddr_read_bytes"]), _bytes(t["ddr_write_bytes"]))), numeric=(1, 2)))
    if payload.get("emission"):
        parts.append("<h2>Source attribution</h2>")
        parts.append('<p class="muted">Statement identifiers refer to the captured planned IR. '
                     'Representation conversions retain their source operation; derived releases are lifetime constraints, '
                     'not additional source barrier calls.</p>')
        parts.append(_table(("operation", "adapter operation", "origin", "source statements"), (
            (_e(s["path"]), _e(s["adapter_operation"] or ""), _e(s["origin"]),
             "<br>".join(_e(node) for node in s["source_nodes"])) for s in payload["emission"]["sources"])))
        assumptions = [m for m in payload["emission"]["mechanisms"] if m["assumption"]]
        if assumptions:
            parts.append("<h2>Transfer mechanism assumptions</h2>")
            parts.append(_table(("operation", "engine", "basis"), (
                (_e(m["operation"]), _e(m["engine"]), _e(m["basis"])) for m in assumptions)))
    ordinary = (payload.get("emission") or {}).get("ordinary_data") or {}
    if ordinary:
        parts.append("<h2>Ordinary data dependencies</h2>")
        parts.append('<p class="muted">Consumed relationships are enforced by the actual '
                     'TileSight structured completion order. No extra scheduling edge or time is added.</p>')
        if ordinary.get("consumed"):
            parts.append(_table(("kind", "source done", "target start", "basis / scope", "order / case"), (
                (_e(c["kind"]), _e(c["source_site"]), _e(c["target_site"]),
                 _e((c["basis"], c["scope"])), _e((c["detail"], c["case"], c["relation_id"])))
                for c in ordinary["consumed"])))
            if not payload.get("loops"):
                parts.append("<p>No analyzable periodic pipeline: this example uses sequential tile operations.</p>")
        if ordinary.get("empty_relations"):
            parts.append("<p>Empty iteration domains are recorded separately and are not counted "
                         "as consumed dependency relationships.</p>")
        if ordinary.get("gaps"):
            parts.append(_table(("Uninterpreted ordinary-data fragment",),
                                ((_e(g),) for g in ordinary["gaps"])))
    protocol = (payload.get("emission") or {}).get("protocol") or {}
    if protocol.get("effects"):
        parts.append("<h2>Synchronization evidence</h2>")
        parts.append('<p class="muted">Occurrence-level evidence for the supported finite protocols. '
                     'Outside-model effects have no invented synchronization latency.</p>')
        parts.append(_table(("occurrence", "source statement", "call", "treatment", "checked rule"), (
            (_e("%s:%s" % (e["event_id"], e["effect_index"])), _e(e["source_node"]), _e(e["call"]),
             _e(e["treatment"]), _e(e["rule"])) for e in protocol["effects"])))
    if protocol.get("boundary_approximations"):
        parts.append("<h2>Boundary model assumptions</h2>")
        parts.append(_table(("actor", "policy", "limitation", "source/template work differences"), (
            (_e(p["actor"]), _e(p["policy"]), _e(p["limitation"]),
             "<code>%s</code>" % _e(json.dumps(p["work_changes"], default=str)))
            for p in protocol["boundary_approximations"])))
    if protocol.get("compiler_pipeline_schedules"):
        parts.append("<h2>Compiler pipeline schedule evidence</h2>")
        for witness in protocol["compiler_pipeline_schedules"]:
            parts.append("<h3>%s</h3>" % _e(witness["source_loop"]))
            parts.append(_table(("field", "recorded value"), (
                (_e(field), '<pre class="evidence"><code>%s</code></pre>'
                 % _e(_schedule_value(witness[field], indent=2)))
                for field in _COMPILER_SCHEDULE_FIELDS)))
    if payload.get("residency"):
        r = payload["residency"]
        parts.append("<h2>Residency</h2>")
        parts.append('<p class="muted">%d CTAs per SM from TileSight\'s declared-storage checks (at most '
                     "max_blocks_per_sm = %d); bound by %s.</p>"
                     % (r["ctas_per_sm"], r["max_blocks_per_sm"], _e(", ".join(r["binding"]))))
        storages = sorted(set(r["storage_per_cta_bytes"]) | set(r["capacity_per_sm_bytes"]))
        parts.append(_table(("storage", "declared per CTA", "capacity per SM"), (
            (_e(k), _bytes(r["storage_per_cta_bytes"].get(k)), _bytes(r["capacity_per_sm_bytes"].get(k)))
            for k in storages), numeric=(1, 2)))
    notes = list(payload.get("notes", ())) + list(payload.get("tilesight_notes", ()))
    if notes:
        parts.append("<h2>Notes</h2><div class=\"card\"><ul>%s</ul></div>" % "".join("<li>%s</li>" % _e(n) for n in notes))
    identity = payload.get("identity")
    if identity:
        rows = [("TileLang", "%s (%s…)" % (dict(identity["compiler"]).get("tilelang_version"),
                                           dict(identity["compiler"]).get("tilelang_fingerprint", "")[:12])),
                ("TileSight", identity.get("tilesight_revision") or "n/a"),
                ("Architecture", "%s, %s" % (identity["arch"], identity["arch_profile"])),
                ("Context", json.dumps(identity.get("context") or {})),
                ("Planned IR sha256", identity["planned_ir_sha256"]),
                ("Pass configs", json.dumps(identity["pass_configs"], default=str))]
        parts.append("<h2>Identity</h2>")
        parts.append(_table(("", ""), ((_e(k), "<code>%s</code>" % _e(v)) for k, v in rows)))
    parts.append("</main></body></html>")
    return "".join(parts)


def _coverage_message(coverage):
    state = ('Source semantics are not fully covered.' if coverage.get('source_semantics_complete') is False
             else 'Source semantic coverage has not been assessed.')
    return ('The estimate and timeline describe the represented Program. ' + state +
            ' This is not certified as a complete source-kernel prediction.')


def _trace_issues(trace, issues, *, metadata_key='adapter_analysis_issues'):
    """Append diagnostic markers on a separate process; never alter a schedule."""
    if not issues:
        return
    events = trace.setdefault('traceEvents', [])
    used = {event.get('pid') for event in events}
    pid = -1
    while pid in used:
        pid -= 1
    events.append({'ph': 'M', 'name': 'process_name', 'pid': pid,
                   'args': {'name': 'Parsing diagnostics (not execution)'}})
    events.extend({'ph': 'i', 's': 't', 'cat': 'analysis.diagnostic',
                   'name': issue['code'] or 'Recorded interpretation gap',
                   'pid': pid, 'tid': 1, 'ts': 0,
                   'args': {**issue, 'timestamp_basis': 'diagnostic marker, not kernel time'}}
                  for issue in issues)
    trace[metadata_key] = issues


def write_bundle(profile: Profile, directory: Any, *, perfetto: bool = True) -> Dict[str, Path]:
    """Reports and a schedule trace, or a clearly labeled diagnostic-only trace."""

    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    previous = target / "report.json"
    owns_previous = False
    if previous.is_file():
        try:
            previous_payload = json.loads(previous.read_text(encoding="utf-8"))
            owns_previous = isinstance(previous_payload, dict) and previous_payload.get("schema") == SCHEMA
        except (ValueError, OSError):
            pass
    payload = profile.payload()
    structure_only = payload.get('analysis_scope') in ('structure', 'selection', 'workload', 'dependency', 'execution-structure', 'pipeline-analysis', 'region-layout', 'region-segments', 'region-composition')
    out = {"json": write_json(profile, target / "report.json")}
    _atomic_write(target / "report.html", render_html(payload))
    out["html"] = target / "report.html"
    if structure_only:
        renderer = _stage_renderer(payload['analysis_scope'])
        _atomic_write(target / 'report.md', renderer(payload))
        out['markdown'] = target / 'report.md'
    for path in (() if structure_only else write_tables(payload, target / "tables")):
        out["table:" + path.stem] = path
    if not structure_only and perfetto and profile.result is not None:
        trace = profile.tilesight.sight.perfetto.perfetto_trace(profile.result)
        if profile.emitted is not None:
            annotate_trace(trace, profile.result, profile.emitted)
        if (payload.get("program") or {}).get("cta_dispatch"):
            trace["adapter_cta_dispatch"] = payload["program"]["cta_dispatch"]
        _trace_issues(trace, _issues(payload))
        trace['adapter_source_coverage'] = payload.get('source_coverage')
        coverage = payload.get('source_coverage') or {}
        if coverage.get('source_semantics_complete') is not True:
            _trace_issues(trace, [{'stage': 'analysis', 'code': 'Qualified prediction',
                'message': _coverage_message(coverage),
                **coverage}], metadata_key='adapter_prediction_qualifications')
        _atomic_write(target / "trace.perfetto.json", json.dumps(trace))
        out["perfetto"] = target / "trace.perfetto.json"
    elif not structure_only and perfetto and _issues(payload):
        progress = payload["analysis_progress"]
        trace = {
            "displayTimeUnit": "ns",
            "adapter_analysis_progress": progress,
            "diagnostic_only": True,
            **({"adapter_cta_dispatch": payload["program"]["cta_dispatch"]}
               if (payload.get("program") or {}).get("cta_dispatch") else {}),
            "traceEvents": [
                {"ph": "M", "name": "process_name", "pid": 1, "args": {"name": "Analysis diagnostics (not execution)"}},
                {"ph": "i", "s": "g", "cat": "analysis.diagnostic", "name": "No complete execution timeline",
                 "pid": 1, "tid": 1, "ts": 0,
                 "args": {**(progress.get("interruption") or {}), "timestamp_basis": "diagnostic marker, not kernel time"}},
            ],
        }
        _trace_issues(trace, _issues(payload))
        _atomic_write(target / "trace.perfetto.json", json.dumps(trace))
        out["perfetto"] = target / "trace.perfetto.json"
    if owns_previous:
        # These exact filenames belong to this bundle writer, not arbitrary
        # user files in the output directory. Never recurse or delete globs.
        owned = {target / "trace.perfetto.json", target / 'report.md'} | {
            target / "tables" / (name + ".csv") for name in (
                "diagnoses", "ops", "loops", "ordinary_dependencies", "ordinary_gaps",
                "effects", "boundary_assumptions", "compiler_pipeline_schedules",
                "source_progress", "analysis_gaps", "source_coverage", "cta_dispatch")}
        for obsolete in owned.difference(out.values()):
            if obsolete.is_file():
                obsolete.unlink()
    return out
