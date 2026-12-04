"""What a player still knows about library cards after the OTHER player handles them.

A scry of one card is public in where the card went, so the watcher keeps exact
knowledge of it. A private rearrangement of several slots (a reorder) leaves the
watcher knowing which of their known cards are in that run, not where: knowledge of
the run (LibrarySlot.run / loose_by). A run is given up the moment the rearranger
draws from it unseen, since the watcher cannot tell which card left.
"""
from __future__ import annotations

from fishrl.forgetful_fish import engine as E
from fishrl.forgetful_fish.cards import load_decklist
from fishrl.forgetful_fish.state import draw_card, shuffle_library


def _game():
    g = E.new_multiplayer_game(load_decklist(), p1_name="p1", p2_name="p2", seed=11)
    E.choose_play_order(g, g.pending.player, "first")
    while g.pending is not None and g.pending.type == "mulligan":
        E.mulligan_decision(g, g.pending.player, "keep")
    g.pending = None
    return g


def _source(g, pid="p2"):
    return g.players[pid].hand[0]


def _know(g, pid, n):
    for s in g.library[:n]:
        s.known_by[pid] = True
    return [s.instance_id for s in g.library[:n]]


def _slot(g, iid):
    return next(s for s in g.library if s.instance_id == iid)


def test_scry_one_kept_on_top_keeps_the_watchers_knowledge():
    g = _game()
    (top,) = _know(g, "p1", 1)
    assert E.start_scry(g, "p2", _source(g), 1, resolving_kind="ability")
    assert E.complete_scry(g, "p2", [top], [])
    assert g.library[0].instance_id == top
    assert g.library[0].known_by["p1"] and g.library[0].known_by["p2"]


def test_scry_one_to_the_bottom_is_followed_to_the_bottom():
    g = _game()
    (top,) = _know(g, "p1", 1)
    assert E.start_scry(g, "p2", _source(g), 1, resolving_kind="ability")
    assert E.complete_scry(g, "p2", [], [top])
    assert g.library[-1].instance_id == top
    assert g.library[-1].known_by["p1"]
    assert not g.library[0].known_by["p1"]


def test_reorder_turns_exact_knowledge_into_knowledge_of_the_run():
    g = _game()
    a, b, c = (s.instance_id for s in g.library[:3])
    _know(g, "p1", 2)                                   # p1 knows a and b, not c
    assert E.start_reorder(g, "p2", _source(g), 3, resolving_kind="ability")
    E.complete_reorder(g, "p2", [c, b, a])
    top = g.library[:3]
    assert [s.instance_id for s in top] == [c, b, a]
    assert not any(s.known_by["p1"] for s in top)       # no position is known
    assert {s.instance_id for s in top if s.loose_by.get("p1")} == {a, b}
    assert len({s.run["p1"] for s in top}) == 1         # one run of three slots
    assert all(s.known_by["p2"] and "p2" not in s.run for s in top)
    assert not g.library[3].run


def test_a_run_survives_the_watchers_own_draw_and_settles_at_one_slot():
    g = _game()
    a, b, c = (s.instance_id for s in g.library[:3])
    _know(g, "p1", 3)
    E.start_reorder(g, "p2", _source(g), 3, resolving_kind="ability")
    E.complete_reorder(g, "p2", [b, c, a])
    draw_card(g, "p1")                                  # p1 sees the card it draws
    assert {s.instance_id for s in g.library[:2] if s.loose_by.get("p1")} == {c, a}
    draw_card(g, "p1")
    last = g.library[0]                                 # one slot left: its place is exact
    assert last.instance_id == a and last.known_by["p1"]
    assert "p1" not in last.run and "p1" not in last.loose_by


def test_the_rearrangers_unseen_draw_ends_the_run():
    g = _game()
    _know(g, "p1", 3)
    ids = [s.instance_id for s in g.library[:3]]
    E.start_reorder(g, "p2", _source(g), 3, resolving_kind="ability")
    E.complete_reorder(g, "p2", ids)
    drawn = draw_card(g, "p2")
    assert "p1" not in g.objects[drawn].known_by        # p1 cannot tell which it was
    for s in g.library[:2]:
        assert not s.known_by["p1"] and "p1" not in s.run and "p1" not in s.loose_by


def test_looking_again_restores_exact_knowledge():
    g = _game()
    _know(g, "p1", 3)
    ids = [s.instance_id for s in g.library[:3]]
    E.start_reorder(g, "p2", _source(g), 3, resolving_kind="ability")
    E.complete_reorder(g, "p2", ids)
    E.start_reorder(g, "p1", _source(g, "p1"), 3, resolving_kind="ability")
    for s in g.library[:3]:
        assert s.known_by["p1"] and "p1" not in s.run and "p1" not in s.loose_by


def test_a_shuffle_clears_runs():
    g = _game()
    _know(g, "p1", 3)
    ids = [s.instance_id for s in g.library[:3]]
    E.start_reorder(g, "p2", _source(g), 3, resolving_kind="ability")
    E.complete_reorder(g, "p2", ids)
    shuffle_library(g)
    assert not any(s.run or s.loose_by or any(s.known_by.values()) for s in g.library)


def test_random_games_keep_run_bookkeeping_consistent():
    """Invariants at every decision of random games: a run has at least two slots, a
    slot is never both exactly and loosely known to a seat, and loose knowledge only
    lives inside a run."""
    import numpy as np
    from fishrl.env.aec_env import FishAEC
    runs_seen = 0
    for seed in range(20):
        env = FishAEC(max_decisions=800)
        env.reset(seed=seed)
        rng = np.random.default_rng(seed)
        while True:
            s = env.agent_selection
            if env.terminations[s] or env.truncations[s]:
                break
            for pid in ("p1", "p2"):
                sizes: dict = {}
                for slot in env.g.library:
                    rid = slot.run.get(pid)
                    if rid:
                        sizes[rid] = sizes.get(rid, 0) + 1
                    assert not (slot.known_by.get(pid) and slot.loose_by.get(pid))
                    assert rid or not slot.loose_by.get(pid)
                    assert not (rid and slot.known_by.get(pid))
                assert all(n >= 2 for n in sizes.values())
                runs_seen += len(sizes)
            env.step(int(rng.choice(np.flatnonzero(env.observe(s)["action_mask"]))))
    assert runs_seen > 0
