"""Priority grants that reach the policy offer a real choice."""
import numpy as np

from fishrl.env.aec_env import FishAEC
from fishrl.opponents.heuristic import HeuristicMatch


def _real_choice(mask):
    assert int(mask.sum()) >= 2, "a grant with PASS as its only action reached the policy"


def test_two_seat_env_never_shows_a_pass_only_grant():
    rng = np.random.default_rng(0)
    seen = 0
    for seed in range(3):
        env = FishAEC(max_decisions=600)
        env.reset(seed=seed)
        while True:
            s = env.agent_selection
            if env.terminations[s] or env.truncations[s]:
                break
            mask = env.observe(s)["action_mask"]
            if env._builder is None and env.g.pending.type == "priority":
                _real_choice(mask)
                seen += 1
            env.step(int(rng.choice(np.flatnonzero(mask))))
    assert seen > 100


def test_heuristic_match_never_shows_a_pass_only_grant():
    rng = np.random.default_rng(0)
    seen = 0
    for seed in range(6):
        match = HeuristicMatch(profile="heuristic_1_3")
        obs, done = match.reset(seed=seed), False
        while not done:
            mask = obs["action_mask"]
            if match._builder is None and match.g.pending.type == "priority":
                _real_choice(mask)
                seen += 1
            obs, _reward, done, _info = match.step(int(rng.choice(np.flatnonzero(mask))))
    assert seen > 30


def test_a_seat_acts_in_its_own_upkeep_and_in_the_opponents():
    # before the draw: a tutor or a mill in either upkeep decides what is drawn
    rng = np.random.default_rng(1)
    seen = {True: 0, False: 0}
    for seed in range(4):
        env = FishAEC(max_decisions=800)
        env.reset(seed=seed)
        while True:
            s = env.agent_selection
            if env.terminations[s] or env.truncations[s]:
                break
            g = env.g
            if (env._builder is None and g.pending.type == "priority" and not g.stack
                    and g.current_step == "upkeep"):
                seen[g.active_player == s] += 1
            mask = env.observe(s)["action_mask"]
            legal = np.flatnonzero(mask)
            env.step(0 if mask[0] and rng.random() < 0.7 else int(rng.choice(legal)))
    assert seen[True] > 10 and seen[False] > 10
