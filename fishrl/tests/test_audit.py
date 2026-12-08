"""The audit's checks pass on the code as it stands, and each seeded bug is caught by
the check meant for it. The full matrix is `python -m fishrl.audit`; this keeps a
small-budget version of it in the suite so a check that stops catching its bug fails
here."""
import pytest

from fishrl.audit.__main__ import new_findings
from fishrl.audit.checks import CHECKS
from fishrl.audit.seeded import SEEDED

BUDGET = {"returns": 12, "aliasing": 4, "expressibility": 3, "seat_swap": 2, "progress": 6}
_clean = {}


def clean(check: str) -> dict:
    if check not in _clean:
        _clean[check] = CHECKS[check](BUDGET[check], 0)
    return _clean[check]


@pytest.mark.parametrize("check", ["returns", "seat_swap", "progress"])
def test_check_is_clean(check):
    assert not clean(check)["findings"]


def test_aliasing_is_clean_within_the_library_view():
    # known library cards past the view's depth are a documented limit (DESIGN.md 6.1)
    assert {k for k in clean("aliasing")["findings"]} <= {
        "actor cannot see: order of known library cards",
        "critic cannot see: order of known library cards"}


def test_bots_moves_are_masked_in_no_window():
    # windows without a stop are a documented limit; a masked bot move is not
    assert not [k for k in clean("expressibility")["findings"] if not k.startswith("no stop")]


@pytest.mark.parametrize("bug", sorted(SEEDED))
def test_seeded_bug_is_caught(bug):
    spec = SEEDED[bug]
    check = spec["expect"]
    base = clean(check)
    with spec["cm"]():
        got = CHECKS[check](BUDGET[check], 0)
    assert new_findings(base, got), f"{check} did not catch {bug}"


def test_seeded_bug_leaves_the_code_as_it_was():
    for spec in SEEDED.values():
        with spec["cm"]():
            pass
    assert not CHECKS["returns"](4, 0)["findings"]
