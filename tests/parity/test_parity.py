"""mapu must reproduce the frozen vegan results (no R needed)."""

import json
from pathlib import Path

import numpy as np
import pytest

from .cases import CASES, KNOWN_ISSUES, evaluate, namespace, reference

FIXTURE = Path(__file__).parents[1] / "fixtures" / "vegan_reference.json"
REFERENCE = json.loads(FIXTURE.read_text())["values"]


def _params():
    for case in CASES:
        marks = ()
        if case.known_issue:
            marks = pytest.mark.xfail(strict=True, reason=case.known_issue)
        yield pytest.param(case, id=case.id, marks=marks)


@pytest.fixture(scope="module")
def ns():
    return namespace()


@pytest.mark.parametrize("case", _params())
def test_matches_vegan(case, ns):
    expected = reference(REFERENCE[case.id])
    np.testing.assert_allclose(
        evaluate(case, ns), expected, rtol=case.rtol, atol=case.atol
    )


def test_registry_is_consistent():
    ids = [case.id for case in CASES]
    assert len(ids) == len(set(ids))
    assert set(ids) == set(REFERENCE), "run: python tools/parity.py freeze"
    assert set(KNOWN_ISSUES) <= set(ids)
