"""fishrl.eval.coverage: report rows must tile the iteration axis and account for
every game; harvested pool games must reconcile against eval consumption."""
from fishrl.eval.coverage import audit


def _row(it, iters, games, gd=None, **kw):
    r = {"it": it, "iters": iters, "games": games, **kw}
    if gd is not None:
        r["games_done"] = gd
    return r


def test_contiguous_windows_have_no_gaps_and_games_reconcile():
    rows = [_row(10, 10, 80, 80), _row(25, 15, 120, 200), _row(30, 5, 40, 240)]
    a = audit({"reports": rows, "evals": []})
    assert a["gaps"] == [] and a["gap_iters"] == 0 and a["overlaps"] == []
    assert a["covered_iters"] == 30 and a["first_it"] == 0 and a["last_it"] == 30
    assert a["games_done"] == a["games_summed"] == 240


def test_dropped_window_shows_as_gap_and_games_mismatch():
    # it 10..25 never reported (the old stop-without-flush behaviour)
    rows = [_row(10, 10, 80, 80), _row(30, 5, 40, 240)]
    a = audit({"reports": rows, "evals": []})
    assert a["gaps"] == [(10, 25)] and a["gap_iters"] == 15
    assert a["games_done"] == 240 and a["games_summed"] == 120


def test_sample_counts_sum_over_rows():
    rows = [_row(1, 1, 8, play_n=5, past_n=2), _row(2, 1, 8, play_n=7, past_n=None)]
    a = audit({"reports": rows, "evals": []})
    assert a["n"]["games"] == 16 and a["n"]["play_wr_train"] == 12 and a["n"]["past_wr"] == 2


def test_harvest_reconciles_produced_consumed_skipped_pending():
    rows = [_row(1, 1, 8, wr_train={"heuristic": [3, 10]}),
            _row(2, 1, 8, wr_train={"heuristic": [4, 20]}),
            _row(3, 1, 8, wr_train={"heuristic": [1, 5]})]
    evals = [{"it": 2, "harvest_from": 2,
              "anchor_n": {"heuristic": {"train": 20, "topup": 100}},
              "harvest_skipped": {"heuristic": [3, 10]}}]
    h = audit({"reports": rows, "evals": evals})["harvest"]["heuristic"]
    assert h == {"produced": 35, "consumed": 20, "skipped": 10, "pending": 5}
    assert h["produced"] == h["consumed"] + h["skipped"] + h["pending"]
