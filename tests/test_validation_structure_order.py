"""Semantic structure must be valid before resolution performs graph queries."""

from dataclasses import replace

import pytest

from tests.test_vnext_phase0_contracts import _valid_bundle
from tilesight_for_tilelang.model.validation import bundle as validation


@pytest.mark.parametrize("validator", (
    validation.validate_vnext_bundle, validation.validate_graph_completeness,
))
@pytest.mark.parametrize("invalid", ("missing_predicate", "missing_operand", "cycle"))
def test_invalid_expressions_are_diagnosed_before_resolution(monkeypatch, validator, invalid):
    bundle = _valid_bundle()
    if invalid == "missing_predicate":
        access = replace(bundle.semantic.accesses[0], predicate_expr_id="expr:missing")
        semantic = replace(bundle.semantic, accesses=(access, *bundle.semantic.accesses[1:]))
    else:
        expression = bundle.semantic.expressions[0]
        expression = replace(expression, operand_ids=(
            expression.id if invalid == "cycle" else "expr:missing",
        ))
        semantic = replace(bundle.semantic, expressions=(expression, *bundle.semantic.expressions[1:]))
    monkeypatch.setattr(validation, "_validate_resolution_references",
                        lambda *args: pytest.fail("invalid semantic graph reached resolution"))
    report = validator(replace(bundle, semantic=semantic))
    assert not report.valid
    expected = "VNEXT_EXPRESSION_GRAPH_CYCLE" if invalid == "cycle" else "VNEXT_DANGLING_SEMANTIC_REFERENCE"
    assert expected in {item.code for item in report.diagnostics}


@pytest.mark.parametrize("validator", (
    validation.validate_vnext_bundle, validation.validate_graph_completeness,
))
def test_valid_structure_does_not_hide_resolution_errors(monkeypatch, validator):
    error = ValueError("unexpected resolution defect")
    def reject(*args):
        raise error
    monkeypatch.setattr(validation, "_validate_resolution_references", reject)
    with pytest.raises(ValueError) as caught:
        validator(_valid_bundle())
    assert caught.value is error
