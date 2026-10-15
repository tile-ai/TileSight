"""Report projections preserve the complete JSON scheduling witness verbatim."""

import copy
import csv
import html
import json
from html.parser import HTMLParser

import pytest

from tilesight_for_tilelang.report import render_html, write_tables
from tilesight_for_tilelang.semantics.contracts import PipelineScheduleWitness, ProtocolResult
from tilesight_for_tilelang.semantics.protocols import protocol_payload


def payload_with_schedules():
    witnesses = (
        PipelineScheduleWitness(
            source_loop='stmt:<loop>&"one"', iterations=5,
            statements=((0, 'copy', 0, ('load_a', 'load_b')), (1, 'gemm', 2, ('mma',))),
            async_stages=(0,), relations=(('load_a', 'mma', 2), ('mma', 'load_a', 0),
                {'distance': -1, 'domain': [0, 0], 'target': None, 'edge': False,
                 'status': 'outside/no edge', 'nested': {'empty': []}}),
            coordinate_rule='physical_epoch = logical_iteration + compiler_stage',
            limitation='Necessary "completion" conditions only.\nNot a literal <source> trace.',
        ),
        PipelineScheduleWitness(
            source_loop='another_loop', iterations=1, statements=(), async_stages=(), relations=(),
            coordinate_rule='recorded rule, not inferred', limitation='Keep this second limitation.',
        ),
    )
    # Exercise the actual public JSON schema, not the dataclass or protocol internals.
    protocol = json.loads(json.dumps(protocol_payload(ProtocolResult(compiler_schedules=witnesses))))
    return {
        'request': {'file': 'generic.py', 'function': 'build', 'target_arch': 'sm_90a'},
        'status': 'complete', 'emission': {'sources': [], 'mechanisms': [], 'protocol': protocol},
    }


class EvidenceText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.values = []
        self.current = None

    def handle_starttag(self, tag, attrs):
        if tag == 'pre' and dict(attrs).get('class') == 'evidence':
            self.current = []

    def handle_data(self, data):
        if self.current is not None:
            self.current.append(data)

    def handle_endtag(self, tag):
        if tag == 'pre' and self.current is not None:
            self.values.append(''.join(self.current))
            self.current = None


@pytest.mark.parametrize('status', ['complete', 'refused'])
def test_compiler_schedule_html_preserves_every_json_field(status):
    payload = payload_with_schedules()
    payload['status'] = status
    before = copy.deepcopy(payload)
    rendered = render_html(payload)
    assert 'Compiler pipeline schedule evidence' in rendered
    expected_values = []
    for witness in payload['emission']['protocol']['compiler_pipeline_schedules']:
        for field, value in witness.items():
            assert html.escape(field) in rendered
            text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2)
            assert html.escape(text) in rendered
            expected_values.append(text)
    parsed = EvidenceText()
    parsed.feed(rendered)
    assert parsed.values == expected_values
    assert '<source>' not in rendered and '<loop>' not in rendered
    assert payload == before


def test_compiler_schedule_csv_round_trips_all_witness_fields(tmp_path):
    payload = payload_with_schedules()
    before = copy.deepcopy(payload)
    paths = write_tables(payload, tmp_path)
    path = next(path for path in paths if path.name == 'compiler_pipeline_schedules.csv')
    with path.open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    witnesses = payload['emission']['protocol']['compiler_pipeline_schedules']
    assert len(rows) == len(witnesses)
    for row, witness in zip(rows, witnesses):
        assert set(row) == set(witness)
        restored = {field: row[field] if isinstance(value, str) else json.loads(row[field])
                    for field, value in witness.items()}
        assert restored == witness
    assert payload == before


@pytest.mark.parametrize('protocol', [None, {}, {'compiler_pipeline_schedules': []}])
def test_no_compiler_schedule_does_not_invent_report_evidence(tmp_path, protocol):
    payload = payload_with_schedules()
    payload['emission']['protocol'] = protocol
    assert 'Compiler pipeline schedule evidence' not in render_html(payload)
    assert 'compiler_pipeline_schedules.csv' not in {path.name for path in write_tables(payload, tmp_path)}
