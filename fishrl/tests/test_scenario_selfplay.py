"""Config.scenario_selfplay_frac (2026-08-27): scenario games roll self-play —
both seats the current policy — with probability frac, instead of handing p2 to
one of the scenario's bots. The roll is the episode rng's FIRST draw and also picks
the bot, so the constructed board is seed-identical across modes and bots and the
trainer can recompute both from the game seed alone (selfplay_mode,
episode_profile)."""
from __future__ import annotations

import numpy as np
import pytest

from fishrl.spaces import action_space as A
from fishrl.train.scenarios import (ScenarioEnv, episode_profile, get_scenario,
                                    scenario_selfplay, selfplay_mode, set_scenario_selfplay)
from fishrl.train.scenarios.base import scripted_profile
from fishrl.train.scenarios.constructed import FishWar


class TwoBots(FishWar):
    engine_profiles = ("heuristic_1_3", "heuristic_1_4")


@pytest.fixture(autouse=True)
def _reset():
    yield
    set_scenario_selfplay(0.0)


def _board_key(g):
    return (tuple(s.instance_id for s in g.library),
            tuple(g.players["p1"].hand), tuple(g.players["p2"].hand),
            tuple(g.players["p1"].battlefield), tuple(g.players["p2"].battlefield),
            g.turn_number, g.current_step)


def test_roll_controls_engine_seat_and_board_is_mode_invariant():
    scn = FishWar(); scn.pool_n = 6
    set_scenario_selfplay(0.0)
    g_script = scn.sample(np.random.default_rng(7))
    assert g_script.players["p2"].is_ai and g_script.players["p2"].ai_profile in scn.engine_profiles
    assert not g_script.players["p1"].is_ai
    set_scenario_selfplay(1.0)
    g_self = scn.sample(np.random.default_rng(7))
    assert not g_self.players["p2"].is_ai, "self-play roll must skip make_engine_heuristic"
    # same seed -> byte-identical board either mode (the roll is a dedicated draw)
    assert _board_key(g_script) == _board_key(g_self)


def test_mode_recomputable_from_seed():
    scn = FishWar(); scn.pool_n = 6
    set_scenario_selfplay(0.5)
    hits = 0
    for seed in range(40):
        g = scn.sample(np.random.default_rng(seed))
        rolled_self = not g.players["p2"].is_ai
        assert rolled_self == selfplay_mode(seed), seed
        hits += rolled_self
    assert 5 < hits < 35                       # ~half at frac=0.5
    assert scenario_selfplay() == 0.5
    assert selfplay_mode(3, frac=0.0) is False and selfplay_mode(3, frac=1.0) is True


def test_scripted_profile_splits_the_scripted_share_evenly():
    bots = ("a", "b", "c")
    assert scripted_profile(0.0, 0.0, bots) == "a" and scripted_profile(0.999999, 0.0, bots) == "c"
    assert scripted_profile(0.39, 0.4, bots) is None           # below frac: self-play
    assert scripted_profile(0.4, 0.4, bots) == "a"             # the scripted share starts at frac
    assert scripted_profile(0.61, 0.4, bots) == "b" and scripted_profile(0.81, 0.4, bots) == "c"
    assert all(scripted_profile(r, 1.0, bots) is None for r in (0.0, 0.5, 0.999999))
    rolls = np.random.default_rng(0).random(30_000)
    got = [scripted_profile(float(r), 0.6, bots) for r in rolls]
    assert abs(got.count(None) / len(got) - 0.6) < 0.01
    for b in bots:                                             # 0.4 / 3 each
        assert abs(got.count(b) / len(got) - 0.4 / 3) < 0.01, b


def test_bot_is_drawn_per_episode_and_recomputable_from_seed():
    scn = TwoBots(); scn.pool_n = 6
    set_scenario_selfplay(0.5)
    faced = []
    for seed in range(80):
        g = scn.sample(np.random.default_rng(seed))
        bot = g.players["p2"].ai_profile if g.players["p2"].is_ai else None
        assert bot == episode_profile(seed, scn.engine_profiles), seed
        assert (bot is None) == selfplay_mode(seed), seed
        faced.append(bot)
    for b in scn.engine_profiles:
        assert faced.count(b) >= 8, (b, faced.count(b))        # ~20 each of 80


def test_board_does_not_depend_on_the_bot_list():
    two, one = TwoBots(), FishWar()
    assert len(one.engine_profiles) == 1
    two.pool_n = one.pool_n = 6
    for seed in range(6):
        assert (_board_key(two.sample(np.random.default_rng(seed)))
                == _board_key(one.sample(np.random.default_rng(seed)))), seed


def test_selfplay_scenario_surfaces_both_seats():
    scn = FishWar(); scn.pool_n = 6
    set_scenario_selfplay(1.0)
    env = ScenarioEnv(scn, max_decisions=400)
    env.reset(seed=11)
    rng = np.random.default_rng(0)
    seats = set()
    for agent in env.agent_iter(max_iter=600):
        if env.terminations[agent] or env.truncations[agent]:
            env.step(None); continue
        seats.add(agent)
        if seats == {"p1", "p2"}:
            break
        mask = env.observe(agent)["action_mask"]
        env.step(int(rng.choice(np.flatnonzero(mask))))
    assert seats == {"p1", "p2"}, "both seats must reach the policy under self-play"
    # script mode: p2 never surfaces (the engine auto-plays it)
    set_scenario_selfplay(0.0)
    env.reset(seed=11)
    seats = set()
    for i, agent in enumerate(env.agent_iter(max_iter=200)):
        if env.terminations[agent] or env.truncations[agent]:
            env.step(None); continue
        seats.add(agent)
        if i >= 60:
            break
        mask = env.observe(agent)["action_mask"]
        env.step(int(rng.choice(np.flatnonzero(mask))))
    assert seats == {"p1"}, "engine seat must keep p2 off the policy path"


def test_registered_scenarios_keep_engine_seat_default():
    # the roll composes with EVERY constructed scenario (engine_seat == 'p2');
    # frac=0 must reproduce today's behaviour exactly
    set_scenario_selfplay(0.0)
    scn = get_scenario("response_window")
    g = scn.sample(np.random.default_rng(3))
    assert g.players["p2"].is_ai
    assert g.players["p2"].ai_profile == episode_profile(3, scn.engine_profiles)


def test_terminator_grades_only_the_scripted_matchup():
    """known_threat ends the episode as a p1 win once the bot's turn has passed. With
    both seats on the policy that verdict would grade p2 on p1's lesson, so the game
    plays on to its natural result."""
    scn = get_scenario("known_threat")

    def passed_turn(frac):
        set_scenario_selfplay(frac)
        env = ScenarioEnv(scn, max_decisions=400)
        env.reset(seed=5)
        env.g.turn_number = env.scn_ctx["turn0"] + 2
        env.g.active_player = "p1"
        return env._terminal_override()

    try:
        assert passed_turn(0.0) == "p1"
        assert passed_turn(1.0) is None
    finally:
        set_scenario_selfplay(0.0)


def test_scenario_draw_is_a_decided_game():
    class Drawn(FishWar):
        engine_seat = None

        def terminator(self, env):
            return "draw"

    scn = Drawn(); scn.pool_n = 6
    env = ScenarioEnv(scn, max_decisions=400)
    env.reset(seed=2)
    assert env.winner is None and not env.truncated
    assert all(env.terminations.values()) and not any(env.truncations.values())

    capped = ScenarioEnv(FishWar(), max_decisions=0)
    capped.scenario.pool_n = 6
    capped.reset(seed=2)
    assert capped.winner is None and capped.truncated
