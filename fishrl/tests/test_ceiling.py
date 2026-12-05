"""The ceiling study's clairvoyant searcher (fishrl.eval.ceiling): small budgets only."""
import random
import sys

import numpy as np

from fishrl.eval import ceiling as C

sys.setrecursionlimit(50_000)


def _random_until(duel, rng, stop, limit=400):
    for _ in range(limit):
        if duel.done or stop(duel):
            return duel
        duel.step(int(rng.choice(np.flatnonzero(duel.mask()))))
    return duel


def test_a_clone_replays_the_future_exactly():
    rng = random.Random(1)
    duel = _random_until(C.Duel(11, "p1", "heuristic_1_3"), rng,
                         lambda d: d.decisions >= 12 and C._ready(d))
    assert not duel.done
    runs = [C._continue(C._clone(duel), "heuristic_1_4", horizon_turns=2) for _ in range(2)]
    assert runs[0] == runs[1]


def test_a_continuation_leaves_the_bots_unwrapped():
    before = [(m.take_priority, m.resolve_pending) for m in C._modules()]
    C._continue(C.Duel(12, "p2", "heuristic_1_4"), "heuristic_1_4")
    assert [(m.take_priority, m.resolve_pending) for m in C._modules()] == before


def test_a_compound_decision_expands_to_whole_completions():
    rng = random.Random(3)
    ctx = C._Ctx({"compound_cap": 48}, random.Random(0))
    for seed in range(20, 40):
        duel = _random_until(C.Duel(seed, "p2", "heuristic"), rng,
                             lambda d: d.builder is not None)
        if duel.builder is None:
            continue
        start = duel.decisions
        kids = C._expand(duel, ctx)
        assert kids
        assert all(c.decisions == start + 1 or c.done for _, c in kids)
        assert len({tuple(seq) for seq, _ in kids}) == len(kids)
        return
    raise AssertionError("no compound decision reached in twenty random games")


def test_a_small_budget_game_finishes_with_a_full_record():
    cfg = {"depth": 1, "portfolio": ["heuristic_1_3", "heuristic"], "horizon": 2,
           "budget": 40, "compound_cap": 8, "max_decisions": 4000}
    rec = C.play(5, "p2", "heuristic", cfg)
    assert "error" not in rec
    assert rec["rollouts"] <= cfg["budget"] + len(cfg["portfolio"])
    assert not rec["diverged"]
    assert rec["committed"] in cfg["portfolio"]
    assert "heuristic" in C.summarise([rec])


def test_the_search_runs_when_no_whole_game_heuristic_wins():
    cfg = {"depth": 1, "portfolio": ["heuristic"], "horizon": 2,
           "budget": 25, "compound_cap": 8, "max_decisions": 4000}
    for seed in range(30):
        rec = C.play(seed, "p1", "heuristic_1_4", cfg)
        assert "error" not in rec
        if rec["searched_decisions"]:
            assert rec["rollouts"] <= cfg["budget"] + 1
            return
    raise AssertionError("v1.0 beat v1.4 from the start on thirty seeds")


def test_a_perfect_score_keeps_a_real_lower_bound():
    lo, hi = C.wilson(40, 40)
    assert 0.91 < lo < 0.92 and hi == 1.0
    recs = [{"bot": "heuristic", "seed": s, "seat": seat, "won": True, "life_total": True,
             "first": seat == "p1", "committed": "heuristic", "searched_decisions": 0,
             "diverged": False, "budget_exhausted": False, "capped": 0, "rollout_errors": 0,
             "truncated": False, "seconds": 0.1} for s in range(20) for seat in ("p1", "p2")]
    assert "lower 95% bound 91.24%" in C.summarise(recs)
