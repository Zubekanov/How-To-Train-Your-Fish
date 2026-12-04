"""Heuristic v1.4's action budget shares the other versions' format (they all
keep it in the same game attribute)."""
from fishrl.forgetful_fish import ai_v1_3, ai_v1_4
from fishrl.forgetful_fish.cards import load_decklist
from fishrl.forgetful_fish.state import new_game


def test_action_budget_matches_v1_3(monkeypatch):
    g = new_game(load_decklist(), seed=0)
    g.turn_number = 7
    g._ai_actions = [7, 3]                      # left by another version this turn
    monkeypatch.setattr(ai_v1_4.base, "_execute", lambda *a: None)
    ai_v1_4.take_priority(g, "p1")
    assert g._ai_actions == [7, 4]
    monkeypatch.setattr(ai_v1_3, "_execute", lambda *a: None)
    ai_v1_3.take_priority(g, "p1")
    assert g._ai_actions == [7, 5]
