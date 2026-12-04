"""The default stops include the two windows heuristic-game logs showed bots using
that the learner lacked: its own end step and the opponent's draw step."""
from fishrl.env.driver import STOPS_MODES


def test_default_stops_cover_own_end_and_opponent_draw():
    stops = STOPS_MODES["default"]
    assert "end" in stops["mine"]
    assert "draw" in stops["theirs"]
    assert set(stops["theirs"]) >= {"upkeep", "begin_combat", "declare_attackers",
                                    "declare_blockers", "end"}
    assert set(stops["mine"]) >= {"upkeep", "main1", "declare_attackers",
                                  "declare_blockers", "main2"}
