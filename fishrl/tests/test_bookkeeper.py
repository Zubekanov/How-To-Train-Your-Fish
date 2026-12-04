"""The analytic opponent-hand bookkeeper (fishrl.obs.belief).

Spec: known + (handn - known_total) * remaining/remaining_total, computed purely from
the viewer's own information. These tests pin it against an independent reference
implementation on real game states, check its properties, and check that the actor
observation carries exactly the bookkeeper's belief and remaining vectors.
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from fishrl.env.aec_env import FishAEC
from fishrl.obs import vocab as V
from fishrl.obs.belief import bookkeeper, library_counts, opponent_hand_counts
from fishrl.obs.encoder import (COUNT_SCALE, ACTOR_GLOBALS, CRITIC_GLOBALS, TOKENS_DIM, encode_critic,
                                encode_observation)


def _reference_bookkeeper(g, viewer: str) -> tuple:
    """Independent re-derivation of (belief, remaining) from GROUND TRUTH: remaining is
    the per-name count of cards the viewer cannot identify (unknown opponent-hand cards
    and unknown library slots). The production code must reach the same numbers from
    the viewer's own information alone; any card it fails to see, or sees twice, shows
    up here as a mismatch."""
    opp = "p2" if viewer == "p1" else "p1"
    obj = g.objects
    known = Counter(obj[iid].name for iid in g.players[opp].hand
                    if viewer in (obj[iid].known_by or []))
    hidden = Counter(obj[iid].name for iid in g.players[opp].hand
                     if viewer not in (obj[iid].known_by or []))
    hidden += Counter(obj[s.instance_id].name for s in g.library
                      if not (s.known_by.get(viewer) or s.loose_by.get(viewer)))
    out = np.zeros(V.N_NAMES, dtype=np.float64)
    remaining = np.zeros(V.N_NAMES, dtype=np.float64)
    for name, idx in V.NAME_INDEX.items():
        out[idx] = known.get(name, 0)
        remaining[idx] = hidden.get(name, 0)
    fill = len(g.players[opp].hand) - out.sum()
    rem = remaining.astype(np.float32)
    if fill <= 0 or remaining.sum() <= 0:
        return out.astype(np.float32), rem
    return (out + fill * remaining / remaining.sum()).astype(np.float32), rem


def _play_random(seed: int, steps: int = 120):
    env = FishAEC(max_decisions=400)
    env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    states = []
    n = 0
    for agent in env.agent_iter(max_iter=steps * 4):
        if env.terminations[agent] or env.truncations[agent]:
            env.step(None)
            continue
        states.append((env.g, agent))
        mask = env.observe(agent)["action_mask"]
        env.step(int(rng.choice(np.flatnonzero(mask))))
        n += 1
        if n >= steps:
            break
    return env, states


def test_bookkeeper_matches_reference_and_properties():
    env, _ = _play_random(seed=7)
    g = env.g
    for viewer in ("p1", "p2"):
        opp = "p2" if viewer == "p1" else "p1"
        bk, rem = bookkeeper(g, viewer)
        ref, ref_rem = _reference_bookkeeper(g, viewer)
        assert bk.shape == (V.N_NAMES,) and bk.dtype == np.float32
        assert (bk >= -1e-6).all() and (rem >= 0).all()
        np.testing.assert_allclose(bk, ref, atol=1e-5)
        np.testing.assert_allclose(rem, ref_rem, atol=1e-6)
        handn = len(g.players[opp].hand)
        if handn > 0:
            assert abs(float(bk.sum()) - handn) < 1e-4   # exactly hand-size consistent
        # never under-counts a shown card
        known = np.zeros(V.N_NAMES)
        for iid in g.players[opp].hand:
            o = g.objects[iid]
            if viewer in (o.known_by or []) and o.name in V.NAME_INDEX:
                known[V.NAME_INDEX[o.name]] += 1
        assert (bk + 1e-6 >= known).all()


def test_bookkeeper_matches_ground_truth_at_every_decision():
    """Every decision of a batch of random games, both viewers. Pins the cases that
    once miscounted: an ability on the stack (its source is also in a zone), a spell
    paused mid-resolution (in no zone), Fact or Fiction's revealed cards (set aside out
    of the library), and Mystic Sanctuary's trigger (source both resolving and on the
    battlefield)."""
    hit = Counter()
    for seed in range(12):
        env = FishAEC(max_decisions=600)
        env.reset(seed=seed)
        rng = np.random.default_rng(seed)
        for agent in env.agent_iter(max_iter=3000):
            if env.terminations[agent] or env.truncations[agent]:
                env.step(None)
                continue
            g = env.g
            hit[g.pending.type if g.pending else None] += 1
            hit["ability_on_stack"] += any(s.kind != "spell" for s in g.stack)
            for viewer in ("p1", "p2"):
                bk, rem = bookkeeper(g, viewer)
                ref, ref_rem = _reference_bookkeeper(g, viewer)
                np.testing.assert_array_equal(rem, ref_rem)
                np.testing.assert_allclose(bk, ref, atol=1e-5)
            env.step(int(rng.choice(np.flatnonzero(env.observe(agent)["action_mask"]))))
    for case in ("ability_on_stack", "fof_split", "fof_choose", "reorder"):
        assert hit[case] > 0, f"no {case} state reached; widen the seeds"


def test_bookkeeper_exact_when_hand_fully_known():
    env, _ = _play_random(seed=11)
    g = env.g
    for iid in g.players["p2"].hand:                 # reveal p2's whole hand to p1
        o = g.objects[iid]
        kb = set(o.known_by or [])
        kb.add("p1")
        o.known_by = list(kb)
    bk, _ = bookkeeper(g, "p1")
    np.testing.assert_allclose(bk, opponent_hand_counts(g, "p1"), atol=1e-6)


def test_opponent_hand_counts_matches_state():
    env, _ = _play_random(seed=4, steps=40)
    g = env.g
    for viewer in ("p1", "p2"):
        opp = "p2" if viewer == "p1" else "p1"
        counts = opponent_hand_counts(g, viewer)
        truth = Counter(g.objects[i].name for i in g.players[opp].hand)
        assert counts.sum() == len(g.players[opp].hand)
        for name, c in truth.items():
            assert counts[V.NAME_INDEX[name]] == c


def test_actor_globals_carry_the_bookkeeper_and_critic_the_library():
    env, _ = _play_random(seed=3, steps=60)
    g = env.g
    for viewer in ("p1", "p2"):
        obs = encode_observation(g, viewer)
        bk, rem = bookkeeper(g, viewer)
        b0 = TOKENS_DIM + ACTOR_GLOBALS["belief"][0]
        u0 = TOKENS_DIM + ACTOR_GLOBALS["unseen"][0]
        np.testing.assert_allclose(obs[b0:b0 + V.N_NAMES] * COUNT_SCALE, bk, atol=1e-5)
        np.testing.assert_allclose(obs[u0:u0 + V.N_NAMES] * COUNT_SCALE, rem, atol=1e-5)
    crit = encode_critic(g)
    l0 = TOKENS_DIM + CRITIC_GLOBALS["lib_counts"][0]
    lib = library_counts(g)
    np.testing.assert_allclose(crit[l0:l0 + V.N_NAMES] * COUNT_SCALE, lib, atol=1e-5)
    assert lib.sum() == len(g.library)
