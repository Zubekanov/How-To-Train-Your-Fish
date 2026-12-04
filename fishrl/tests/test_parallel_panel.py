"""The parallel out-of-band panel must be reproducible and well-formed.

parallel_panel splits each anchor's games into contiguous, seed-aligned chunks across worker
processes and seeds torch per chunk, so for a fixed checkpoint + worker count it returns the
SAME panel every time (hour-over-hour deltas then reflect the policy, not action-sampling
noise). This guards reproducibility, the seat-balanced frozen aggregation, and the metadata
passthrough. Process-spawning + game rollouts make it slow, so it is opt-in like the other
train()-style tests."""
import json
import os

import pytest

from fishrl.eval.metrics import seat_diag_rates
from fishrl.eval.parallel_panel import (BEST, BEST_META, HARVEST_ANCHORS, HEURISTIC_ANCHORS,
                                        REPLAY_SEED_STRIDE, SEED_HEURISTIC, _even_chunks,
                                        _maybe_save_best,
                                        best_score, find_harvest, parallel_panel,
                                        plan_topup)
from fishrl.train import checkpoint as ckpt
from fishrl.train.config import Config
from fishrl.train.train_loop import _arch_record, _model_state, build_models

slow = pytest.mark.skipif(
    not os.environ.get("FISHRL_SLOW_TESTS"),
    reason="spawns worker processes + runs rollouts; set FISHRL_SLOW_TESTS=1 to run")


def _write_ckpt(path: str, cfg: Config):
    m = build_models(cfg)
    frozen = build_models(cfg)
    ckpt.save_checkpoint(path, {
        "format": ckpt.FORMAT,
        "config": _arch_record(cfg),
        "done": 3, "frozen_it": 1, "elapsed": 12.0,
        "models": _model_state(m), "frozen": _model_state(frozen),
    })
    return m, frozen


def test_even_chunks_partition_and_parity():
    # Even counts (seat parity), contiguous cover, correct total -- across odd/even splits.
    for n, k in [(100, 6), (8, 3), (12, 4), (50, 7), (2, 4)]:
        ch = _even_chunks(n, k)
        assert sum(c for _, c in ch) == n
        assert [s for s, _ in ch] == [sum(c for _, c in ch[:i]) for i in range(len(ch))]
        assert all(c % 2 == 0 for _, c in ch)            # each chunk internally seat-balanced


def test_seat_diag_rates_sums_chunks_into_correct_rates():
    # Two worker chunks' counters sum, then convert to rates. Decided is the seat/
    # play-draw denominator; games is first_player's; choose_total is the choice's.
    chunks = [
        {"p1_wins": 3, "p2_wins": 7, "play_wins": 6, "draw_wins": 4,
         "choose_first": 1, "choose_total": 5, "fp_p1": 6, "decided": 10, "games": 12},
        {"p1_wins": 2, "p2_wins": 8, "play_wins": 5, "draw_wins": 5,
         "choose_first": 0, "choose_total": 5, "fp_p1": 6, "decided": 10, "games": 12},
    ]
    agg = {k: sum(c[k] for c in chunks) for k in chunks[0]}
    r = seat_diag_rates(agg)
    assert r["seat_p1_wr"] == 5 / 20 and r["seat_p2_wr"] == 15 / 20   # learned p2 skew
    assert r["seat_p1_wr"] + r["seat_p2_wr"] == 1.0                   # decided games split
    assert r["play_wr"] == 11 / 20 and r["draw_wr"] == 9 / 20
    assert r["choose_first_frac"] == 1 / 10                           # over choose_total
    assert r["first_player_p1_frac"] == 12 / 24                       # ~0.5 sanity (over games)
    assert r["decided"] == 20 and r["n_games"] == 24


def test_seat_diag_rates_tolerates_no_choice_decisions():
    # A window with no choose_play_order decisions must not divide by zero.
    r = seat_diag_rates({"p1_wins": 1, "p2_wins": 1, "play_wins": 1, "draw_wins": 1,
                         "choose_first": 0, "choose_total": 0, "fp_p1": 1,
                         "decided": 2, "games": 2})
    assert r["choose_first_frac"] != r["choose_first_frac"]           # NaN, not a crash


def _row(n=200, **wins) -> dict:
    """A panel row: fresh [wins, games] per anchor, plus a combined rate that harvested
    games have pulled elsewhere (the gate must not read it)."""
    return {"fresh": {k: [w, n] for k, w in wins.items()}, **{k: 0.99 for k in wins}}


def test_best_score_is_the_minimum_fresh_anchor():
    # The score is the LOWEST scripted-anchor wr (the hardest opponent) over the
    # panel's fresh games, with its name and game count; an anchor that played no
    # fresh game is skipped, not zeroed, and the combined rates are not read.
    assert best_score(_row(random=180, attacker=160, heuristic=100,
                           heuristic13=8)) == (0.04, "heuristic13", 200)
    r = _row(heuristic=100)
    r["fresh"]["heuristic13"] = [0, 0]
    assert best_score(r) == (0.5, "heuristic", 200)
    assert best_score({"heuristic": 0.9}) == (float("-inf"), "none", 0)


def test_maybe_save_best_keeps_the_highest_maximin(tmp_path):
    # best.pt rolls only when the MAXIMIN anchor wr improves by more than the noise of
    # the two panels; the saved payload is exactly the one evaluated (distinct
    # sentinels), and best.json records the score and the games behind it.
    d = str(tmp_path)
    bpt, bjson = os.path.join(d, BEST), os.path.join(d, BEST_META)

    assert _maybe_save_best(d, {"tag": "a"}, _row(heuristic=80, heuristic13=20)) is True
    meta = json.load(open(bjson))
    assert os.path.exists(bpt) and meta["best_score"] == 0.10 and meta["best_n"] == 200
    assert meta["best_low_anchor"] == "heuristic13"
    import torch
    assert torch.load(bpt, weights_only=False)["tag"] == "a"

    # a HIGHER v1.0 wr with a lower minimum is WORSE under the maximin -> ignored
    assert _maybe_save_best(d, {"tag": "b"}, _row(heuristic=120, heuristic13=10)) is False
    assert json.load(open(bjson))["best_score"] == 0.10
    assert torch.load(bpt, weights_only=False)["tag"] == "a"                 # unchanged

    # equal, or better by less than two standard errors of the difference (~0.07): noise
    assert _maybe_save_best(d, {"tag": "c"}, _row(heuristic=80, heuristic13=20)) is False
    assert _maybe_save_best(d, {"tag": "d"}, _row(heuristic=90, heuristic13=30)) is False
    assert _maybe_save_best(d, {"tag": "e"}, _row(heuristic=90, heuristic13=40)) is True
    assert json.load(open(bjson))["best_score"] == 0.20
    assert torch.load(bpt, weights_only=False)["tag"] == "e"


def test_the_stored_best_is_judged_on_its_replays(tmp_path):
    # The panel that won the place scored 0.30; replayed on fresh seeds the stored
    # best wins 0.20. The bar a new panel must clear is the pooled replays, which
    # sharpen with every panel, not the score that was selected for being high.
    import torch
    d = str(tmp_path)
    bpt, bjson = os.path.join(d, BEST), os.path.join(d, BEST_META)
    seen = []

    def replay(path, counts, shift):
        seen.append((path, dict(counts), shift))
        return {"it": 7, "fresh": {k: [n // 5, n] for k, n in counts.items()}}

    row = lambda wins: {**_row(heuristic=160, heuristic13=wins), "it": 7}   # noqa: E731
    assert _maybe_save_best(d, {"tag": "a"}, row(60), replay) is True
    assert seen == []                                    # nothing stored to replay yet
    assert _maybe_save_best(d, {"tag": "b"}, row(54), replay) is False
    counts = {"heuristic": 200, "heuristic13": 200}
    assert seen == [(bpt, counts, REPLAY_SEED_STRIDE)]
    meta = json.load(open(bjson))
    assert meta["best_score"] == 0.20 and meta["best_n"] == 200
    assert meta["remeasured"]["heuristic13"] == [40, 200]
    # 0.30 against 0.20 over the 400 pooled replay games: beyond two standard errors;
    # the second replay played its own seeds
    assert _maybe_save_best(d, {"tag": "c"}, row(60), replay) is True
    assert seen[1] == (bpt, counts, 2 * REPLAY_SEED_STRIDE)
    meta = json.load(open(bjson))
    assert meta["best_score"] == 0.30 and meta["remeasured"] == {} and meta["replays"] == 0
    assert torch.load(bpt, weights_only=False)["tag"] == "c"


def test_the_bar_is_the_mean_of_the_replays_own_scores(tmp_path):
    # The stored best wins 0.40 against one anchor and 0.20 against the other in one
    # replay, and the reverse in the next. Each replay scores 0.20 as a panel would;
    # the pooled rates (0.30 each) are a figure no single panel is measured by.
    d = str(tmp_path)
    bjson = os.path.join(d, BEST_META)
    turn = iter([(80, 40), (40, 80)])

    def replay(path, counts, shift):
        a, b = next(turn)
        return {"it": 7, "fresh": {"heuristic": [a, 200], "heuristic13": [b, 200]}}

    row = lambda wins: {**_row(heuristic=160, heuristic13=wins), "it": 7}   # noqa: E731
    assert _maybe_save_best(d, {"tag": "a"}, row(60), replay) is True
    assert _maybe_save_best(d, {"tag": "b"}, row(44), replay) is False
    assert _maybe_save_best(d, {"tag": "c"}, row(50), replay) is False
    meta = json.load(open(bjson))
    assert meta["best_score"] == 0.20 and meta["best_n"] == 400
    assert meta["replay_scores"] == [[0.20, 200], [0.20, 200]]
    assert meta["remeasured"] == {"heuristic": [120, 400], "heuristic13": [120, 400]}


def test_a_best_that_cannot_be_replayed_is_replaced(tmp_path):
    # best.pt gone or unplayable: nothing to hold the new panel against.
    import torch
    d = str(tmp_path)
    bpt = os.path.join(d, BEST)
    row = lambda it: {**_row(heuristic=160, heuristic13=60), "it": it}      # noqa: E731
    low = lambda it: {**_row(heuristic=160, heuristic13=20), "it": it}      # noqa: E731
    assert _maybe_save_best(d, {"tag": "a"}, row(7), lambda *a: None) is True
    assert _maybe_save_best(d, {"tag": "b"}, low(8), lambda *a: None) is True
    assert torch.load(bpt, weights_only=False)["tag"] == "b"
    os.remove(bpt)
    strong = lambda path, counts, shift: {"it": 8, "fresh": {k: [n, n] for k, n in counts.items()}}  # noqa: E731
    assert _maybe_save_best(d, {"tag": "d"}, low(10), strong) is True
    assert json.load(open(os.path.join(d, BEST_META)))["it"] == 10


def test_a_best_the_meta_does_not_describe_keeps_its_place_on_its_replay(tmp_path):
    # A panel killed between its two writes leaves best.json naming a checkpoint
    # best.pt is not. The file that is there is measured and stays until beaten.
    import torch
    d = str(tmp_path)
    bpt, bjson = os.path.join(d, BEST), os.path.join(d, BEST_META)
    row = lambda wins, it: {**_row(heuristic=160, heuristic13=wins), "it": it}   # noqa: E731
    assert _maybe_save_best(d, {"tag": "a"}, row(60, 7)) is True
    meta = json.load(open(bjson))
    with open(bjson, "w") as f:
        json.dump({**meta, "it": 9, "replays": 2}, f)

    def replay(path, counts, shift):
        return {"it": 7, "fresh": {k: [(3 * n) // 5, n] for k, n in counts.items()}}

    assert _maybe_save_best(d, {"tag": "b"}, row(40, 10), replay) is False
    meta = json.load(open(bjson))
    assert meta["it"] == 7 and meta["best_score"] == 0.60 and meta["best_n"] == 200
    assert meta["remeasured"]["heuristic13"] == [120, 200] and meta["replays"] == 3
    assert torch.load(bpt, weights_only=False)["tag"] == "a"
    assert _maybe_save_best(d, {"tag": "c"}, row(150, 11), replay) is True
    assert torch.load(bpt, weights_only=False)["tag"] == "c"


def test_maybe_save_best_reseeds_over_a_meta_without_game_counts(tmp_path):
    # A best.json from an earlier rule carries no game count to judge noise against:
    # the first panel re-seeds it.
    d = str(tmp_path)
    with open(os.path.join(d, BEST_META), "w") as f:
        json.dump({"heuristic": 0.60, "best_score": 0.42}, f)
    assert _maybe_save_best(d, {"tag": "n"}, _row(heuristic=70, heuristic13=8)) is True
    assert json.load(open(os.path.join(d, BEST_META)))["best_score"] == 0.04


TARGETS = {**{k: 100 for k in HEURISTIC_ANCHORS}, "attacker": 50, "random": 30}


def test_plan_topup_adds_harvest_on_top_of_a_full_panel():
    # Harvest ADDS samples; it never shrinks the top-up. The panel always plays the
    # full target, so the combined estimate is over (n_train + target) games -- that
    # is what tightens the win-rate curves. Attacker rounds UP to even (seat pairs).
    p = plan_topup(TARGETS, {"heuristic": [34, 40], "attacker": [5, 9], "random": [30, 31],
                             "heuristic12": [11, 126]})
    assert p["heuristic"] == (100, 34, 40)           # full 100 top-up + 40 harvested
    assert p["attacker"] == (50, 5, 9)               # target 50 already even
    assert p["random"] == (30, 30, 31)               # still topped up: pool starves it
    assert p["heuristic11"] == (100, 0, 0)           # nothing harvested -> full panel
    assert p["heuristic12"] == (100, 11, 126)        # over-target harvest is kept, not dropped
    assert p["heuristic14"] == (100, 0, 0)           # new anchor, nothing harvested yet


def test_plan_topup_attacker_rounds_odd_target_up_to_even():
    p = plan_topup({**TARGETS, "attacker": 41}, None)
    assert p["attacker"][0] == 42


def test_plan_topup_no_harvest_is_the_full_panel():
    p = plan_topup(TARGETS, None)
    assert {k: v[0] for k, v in p.items()} == TARGETS
    assert all(v[1] == 0 and v[2] == 0 for v in p.values())


def test_find_harvest_sums_every_unconsumed_window():
    # Evals run more often than reports, so a report can land while another eval is in
    # flight. All rows above the high-water mark are summed -- none are dropped.
    now = 1_000_000.0
    a = {"it": 40, "wall_time": now - 300, "wr_train": {"heuristic": [1, 2]}}
    b = {"it": 42, "wall_time": now - 60, "wr_train": {"heuristic": [3, 5], "random": [1, 1]}}
    wr, it, skipped = find_harvest({"reports": [a, b], "evals": []}, 7200, now)
    assert it == 42 and skipped is None               # new high-water mark
    assert wr["heuristic"] == [4, 7]                  # 1+3 wins of 2+5 games (both windows)
    assert wr["random"] == [1, 1]


def test_find_harvest_guards():
    now = 1_000_000.0
    fresh = {"it": 42, "wall_time": now - 60,
             "wr_train": {"heuristic": [1, 2], "heuristic11": [0, 0],
                          "attacker": [0, 1], "random": [1, 1]}}
    old = {"it": 30, "wall_time": now - 9_999, "wr_train": {"heuristic": [9, 9]}}

    # a stale row is kept out of the estimate but reported as skipped, so its games
    # stay in the accounting (produced = consumed + skipped + pending)
    wr, it, skipped = find_harvest({"reports": [old, fresh], "evals": []}, 7200, now)
    assert it == 42 and wr["heuristic"] == [1, 2]     # `old` excluded by max_age
    assert skipped == {"heuristic": [9, 9]}
    # no wr_train rows at all (pre-harvest trainer) -> no harvest
    assert find_harvest({"reports": [{"it": 1}], "evals": []}, 7200, now) == (None, None, None)
    # every row too old (stalled trainer) -> no harvest, but the mark covers the
    # skipped rows so they are recorded once and never re-skipped
    assert find_harvest({"reports": [old], "evals": []}, 7200, now) == (
        None, 30, {"heuristic": [9, 9]})
    # at/below the high-water mark -> no harvest (a window is never double-counted)
    stats = {"reports": [fresh], "evals": [{"it": 50, "harvest_from": 42}]}
    assert find_harvest(stats, 7200, now) == (None, None, None)
    # the mark only blocks what it covers: a LATER report is still harvested
    later = {"it": 43, "wall_time": now - 30, "wr_train": {"heuristic": [2, 3]}}
    stats = {"reports": [fresh, later], "evals": [{"it": 50, "harvest_from": 42}]}
    wr, it, skipped = find_harvest(stats, 7200, now)
    assert it == 43 and wr["heuristic"] == [2, 3] and skipped is None


def test_harvest_counting_convention():
    # Denominator counts EVERY game (draw/truncation winner=None included); wins are
    # strict decisions for the learner's seat -- the eval convention, so the panel can
    # pool these counts with its own top-up games.
    from fishrl.train.train_loop import _harvest_count
    entry = [0, 0]
    _harvest_count(entry, ["p1"], "p1")              # win
    _harvest_count(entry, ["p2"], "p1")              # loss
    _harvest_count(entry, [None], "p1")              # draw/truncation: game, not win
    _harvest_count(entry, ["p2"], "p2")              # win from the p2 seat
    assert entry == [2, 4]


def test_follow_lock_helpers(tmp_path):
    # wait_for_lock sees a held lock immediately; sleep_while_locked returns False
    # (stop following) once the holder lets go, and cuts the sleep short doing so.
    import time as _time

    from fishrl.eval.parallel_panel import sleep_while_locked, wait_for_lock
    from fishrl.train.locks import hold_lockfile, unlock

    p = str(tmp_path / "trainer.lock")
    assert wait_for_lock(p, timeout_s=0.3, poll_s=0.05) is False   # nobody home
    h = hold_lockfile(p)
    try:
        assert wait_for_lock(p, timeout_s=5, poll_s=0.05) is True
        assert sleep_while_locked(p, interval_s=0.2, poll_s=0.05) is True  # still live
    finally:
        unlock(h)
        h.close()
    t0 = _time.perf_counter()
    assert sleep_while_locked(p, interval_s=30, poll_s=0.05) is False      # released
    assert _time.perf_counter() - t0 < 5                                   # woke early


@slow
def test_parallel_panel_reproducible_and_wellformed(tmp_path):
    cfg = Config(seed=0)
    path = str(tmp_path / "latest.pt")
    _write_ckpt(path, cfg)

    N, MD = 8, 30
    a = parallel_panel(path, n_games=N, max_workers=3, max_decisions=MD)
    b = parallel_panel(path, n_games=N, max_workers=3, max_decisions=MD)

    for k in ("random", "attacker", "heuristic", "frozen"):
        assert 0.0 <= a[k] <= 1.0
        assert a[k] == pytest.approx(b[k], abs=1e-9), f"{k} not reproducible: {a[k]} != {b[k]}"
    assert a["it"] == 3 and a["frozen_it"] == 1 and a["n"] == N


@slow
def test_a_panel_replays_the_stored_best_on_other_seeds(tmp_path):
    """The stored best is the same checkpoint here. Its replay plays as many games per
    anchor as the panel but on its own seeds, so it is a second measurement and not a
    copy of the panel's, and equal strength does not roll best.pt."""
    cfg = Config(seed=0)
    path = str(tmp_path / "latest.pt")
    _write_ckpt(path, cfg)
    kw = dict(n_games=24, max_workers=3, max_decisions=60, save_best=True)
    assert parallel_panel(path, **kw)["new_best"] is True
    r = parallel_panel(path, **kw)
    assert r["new_best"] is False
    meta = json.load(open(str(tmp_path / BEST_META)))
    assert meta["replays"] == 1 and meta["it"] == r["it"]
    assert {k: wn[1] for k, wn in meta["remeasured"].items()} == \
        {k: wn[1] for k, wn in r["fresh"].items()}


def test_replay_games_share_no_seed_with_the_panel():
    from fishrl.eval.parallel_panel import _submit_anchors

    class Recorder:
        def __init__(self):
            self.seeds = set()

        def submit(self, fn, start, count, seed, *rest):
            self.seeds |= {(fn.__name__, rest, seed + start + i) for i in range(count)}

    counts = {k: 100 for k in HARVEST_ANCHORS}
    panel, first, second = Recorder(), Recorder(), Recorder()
    _submit_anchors(panel, counts, 12)
    _submit_anchors(first, counts, 12, REPLAY_SEED_STRIDE)
    _submit_anchors(second, counts, 12, 2 * REPLAY_SEED_STRIDE)
    assert len(panel.seeds) == len(first.seeds) == 100 * len(HARVEST_ANCHORS)
    assert not (panel.seeds & first.seeds or panel.seeds & second.seeds
                or first.seeds & second.seeds)


def test_every_engine_heuristic_is_a_panel_anchor_with_its_own_seeds():
    from fishrl.forgetful_fish.engine import _HEURISTIC_PROFILES
    assert set(HEURISTIC_ANCHORS.values()) == set(_HEURISTIC_PROFILES) == set(SEED_HEURISTIC)
    assert {"heuristic131", "heuristic132", "heuristic14"} <= set(HARVEST_ANCHORS)
    seeds = sorted(SEED_HEURISTIC.values())
    assert all(b - a >= 10_000 for a, b in zip(seeds, seeds[1:]))
