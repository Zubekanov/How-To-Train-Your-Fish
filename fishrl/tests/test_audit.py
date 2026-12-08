"""The audit's checks pass on the code as it stands, and each seeded bug is caught by
the check meant for it. The full matrix is `python -m fishrl.audit`; this keeps a
small-budget version of it in the suite so a check that stops catching its bug fails
here. The checks that run the trainer for several iterations (resume, telemetry,
soak) take most of a minute each and are opt-in, like the suite's other train()
tests."""
import os

import pytest

from fishrl.audit.__main__ import CHECKS, new_findings
from fishrl.audit.seeded import SEEDED

BUDGET = {"returns": 12, "aliasing": 4, "expressibility": 3, "seat_swap": 2, "progress": 6,
          "config": 2, "resume": 16, "telemetry": 36, "soak": 48}
SLOW = ("resume", "telemetry", "soak")
slow = pytest.mark.skipif(not os.environ.get("FISHRL_SLOW_TESTS"),
                          reason="runs the trainer; set FISHRL_SLOW_TESTS=1 to run")
_clean = {}


def clean(check: str) -> dict:
    if check not in _clean:
        _clean[check] = CHECKS[check](BUDGET[check], 0)
    return _clean[check]


@pytest.mark.parametrize("check", ["returns", "seat_swap", "progress", "config",
                                   pytest.param("resume", marks=slow),
                                   pytest.param("soak", marks=slow)])
def test_check_is_clean(check):
    assert not clean(check)["findings"]


@slow
def test_report_rows_are_what_the_games_give():
    # the [league] line prints each member's moving-average win rate beside its
    # cumulative game count: reported, and the one thing the clean run reports
    assert {k for k in clean("telemetry")["findings"]} <= {
        "[league] line: the win rate beside (n) is not the rate over those n games"}


def test_aliasing_is_clean_within_the_library_view():
    # known library cards past the view's depth are a documented limit (DESIGN.md 6.1)
    assert {k for k in clean("aliasing")["findings"]} <= {
        "actor cannot see: order of known library cards",
        "critic cannot see: order of known library cards"}


def test_bots_moves_are_masked_in_no_window():
    # windows without a stop are a documented limit; a masked bot move is not
    assert not [k for k in clean("expressibility")["findings"] if not k.startswith("no stop")]


@pytest.mark.parametrize("bug", [
    pytest.param(b, marks=slow) if SEEDED[b]["expect"] in SLOW else b for b in sorted(SEEDED)])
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
