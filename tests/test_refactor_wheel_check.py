"""The wheel checker compares all current outputs and preserves frozen inputs."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from tools.refactor import check_wheel


FIXTURES = Path(__file__).resolve().parent / "fixtures" / "refactor"


@pytest.fixture(scope="module")
def rendered_reports(tmp_path_factory):
    root = tmp_path_factory.mktemp("wheel-report-check")
    payloads = check_wheel.frozen_payloads(FIXTURES)
    reference = check_wheel.render_reports(payloads, root / "reference")
    actual = check_wheel.render_reports(payloads, root / "actual")
    return actual, reference


def test_current_reports_match_full_reference(rendered_reports):
    actual, reference = rendered_reports
    count = check_wheel.compare_reports(actual, reference)
    assert len(actual) == 5
    assert count == sum(len(report["csv"]) for report in reference.values())
    assert count > 0


@pytest.mark.parametrize("field", ["payload", "view", "html", "csv"])
def test_forged_reference_digest_is_rejected(rendered_reports, field):
    actual, reference = rendered_reports
    forged = deepcopy(reference)
    name = next(iter(forged))
    if field == "csv":
        table = next(iter(forged[name]["csv"]))
        forged[name]["csv"][table] = "forged"
    else:
        forged[name][field] = "forged"
    with pytest.raises(AssertionError, match="wheel report differs from source reference"):
        check_wheel.compare_reports(actual, forged)


@pytest.mark.parametrize("side", ["wheel", "reference"])
@pytest.mark.parametrize("change", ["missing", "extra"])
def test_missing_or_extra_table_is_rejected(rendered_reports, side, change):
    actual, reference = deepcopy(rendered_reports)
    target = actual if side == "wheel" else reference
    tables = target[next(iter(target))]["csv"]
    if change == "missing":
        del tables[next(iter(tables))]
    else:
        tables["unexpected"] = "extra-table-hash"
    with pytest.raises(AssertionError, match="wheel CSV table set differs"):
        check_wheel.compare_reports(actual, reference)


def test_missing_report_is_rejected(rendered_reports):
    actual, reference = deepcopy(rendered_reports)
    del actual[next(iter(actual))]
    with pytest.raises(AssertionError, match="wheel report set differs"):
        check_wheel.compare_reports(actual, reference)


def test_frozen_input_digest_still_uses_historical_oracle(tmp_path):
    payloads = check_wheel.frozen_payloads(FIXTURES)
    for name in ("source-reports.json", "oracle.json"):
        (tmp_path / name).write_bytes((FIXTURES / name).read_bytes())
    assert check_wheel.frozen_payloads(tmp_path) == payloads
    payloads[next(iter(payloads))]["kernel_id"] = "changed-frozen-input"
    (tmp_path / "source-reports.json").write_text(json.dumps(payloads), encoding="utf-8")
    with pytest.raises(AssertionError, match="frozen input changed"):
        check_wheel.frozen_payloads(tmp_path)
