"""The deckout clock: who is forced to draw from the SHARED empty library.

The library is shared and both seats draw one per turn, so the loser is decided by
(library_count mod 2) XOR (whose draw is next) -- and every EXTRA card drawn flips it. The
observation already carried the count, but only as len/80.0: an MLP given a direct supervised
label cannot recover parity from that float (0.508 vs a 0.514 base rate) and the 592h actor had
not learned it (trunk 0.525). These features are a
RE-ENCODING of information already present, so the rule itself must be exactly right.
"""
import numpy as np

from fishrl.obs.encoder import (ACTOR_GLOBALS, CRITIC_GLOBALS, OBS_DIM, TOKENS_DIM, deckout_clock,
                                encode_critic, encode_observation)


class _G:
    """Minimal stand-in: deckout_clock reads only these attributes."""

    def __init__(self, n, active, step, turn=5, first="p1"):
        self.library = [None] * n
        self.active_player = active
        self.current_step = step
        self.turn_number = turn
        self.first_player = first


def _loser_by_simulation(n, nxt):
    """Ground truth: actually alternate the draws and see who hits the empty library."""
    left = n
    while True:
        if left == 0:
            return nxt                       # this seat must draw and cannot
        left -= 1
        nxt = "p2" if nxt == "p1" else "p1"  # the other seat draws next turn


def test_clock_follows_the_next_drawer():
    for n in range(0, 25):
        for active in ("p1", "p2"):
            for step in ("upkeep", "draw", "main1", "declare_attackers", "main2", "end"):
                for viewer in ("p1", "p2"):
                    parity, nxt_is_me, i_deck = deckout_clock(_G(n, active, step), viewer)
                    nxt = viewer if nxt_is_me else ("p2" if viewer == "p1" else "p1")
                    assert parity == float(n % 2)
                    assert i_deck == float(_loser_by_simulation(n, nxt) == viewer)


def test_an_extra_draw_flips_who_decks_out():
    """The whole strategic point: drawing a card flips the parity, so a seat losing the
    deckout race can flip it by drawing. Brainstorm/Predict are deckout-tempo, not just
    card advantage."""
    before = deckout_clock(_G(10, "p1", "main1"), "p1")[2]
    after = deckout_clock(_G(9, "p1", "main1"), "p1")[2]      # one extra card drawn
    assert before != after


def test_the_draw_step_has_already_drawn():
    # in upkeep the active player has NOT drawn yet, so the next draw is theirs
    assert deckout_clock(_G(4, "p1", "upkeep"), "p1")[1] == 1.0
    # the engine draws on entering the draw step: from there on it is the opponent's
    assert deckout_clock(_G(4, "p1", "draw"), "p1")[1] == 0.0
    assert deckout_clock(_G(4, "p1", "main1"), "p1")[1] == 0.0


def test_the_first_turn_has_no_draw():
    # the first player skips the draw of turn 1: the next draw is the second player's
    for step in ("", "upkeep", "draw", "main1", "end"):
        for turn in (0, 1):
            assert deckout_clock(_G(60, "p1", step, turn=turn, first="p1"), "p1")[1] == 0.0
            assert deckout_clock(_G(60, "p1", step, turn=turn, first="p1"), "p2")[1] == 1.0
    assert deckout_clock(_G(60, "p2", "upkeep", turn=2, first="p1"), "p2")[1] == 1.0


def test_clock_names_the_seat_that_really_draws_next(monkeypatch):
    """Against the engine: at every decision of random games, the seat the clock says
    draws next is the seat whose turn-draw the engine performs next."""
    from fishrl.env.aec_env import FishAEC
    from fishrl.forgetful_fish import engine as ENG
    draws = []                               # (decision index it followed, drawer)
    seen = [0]
    real = ENG._enter_step

    def spy(g, step):
        if step == "draw" and not (g.turn_number == 1 and g.active_player == g.first_player):
            draws.append((seen[0], g.active_player))
        return real(g, step)

    monkeypatch.setattr(ENG, "_enter_step", spy)
    checked = 0
    for seed in range(6):
        draws.clear(); seen[0] = 0
        env = FishAEC(stops_mode="full", max_decisions=1500)
        env.reset(seed=seed)
        rng = np.random.default_rng(seed)
        claims = []                          # (decision index, seat the clock names)
        while True:
            s = env.agent_selection
            if env.terminations[s] or env.truncations[s]:
                break
            g = env.g
            if g.active_player in ("p1", "p2"):
                claims.append((seen[0], "p1" if deckout_clock(g, "p1")[1] else "p2"))
            seen[0] += 1
            env.step(int(rng.choice(np.flatnonzero(env.observe(s)["action_mask"]))))
        for at, seat in claims:
            nxt = next((who for k, who in draws if k > at), None)
            if nxt is not None:
                assert seat == nxt, (seed, at)
                checked += 1
    assert checked > 500


def test_clock_is_zeroed_in_the_pregame():
    """Before the play-order roll there is no active player, so the clock is undefined. It must
    not fall back to anything viewer-dependent -- that made BOTH seats read 'I draw next'."""
    from fishrl.env.aec_env import FishAEC
    env = FishAEC(max_decisions=200)
    env.reset(seed=3)                        # lands on choose_play_order: active_player == ""
    assert env.g.active_player not in ("p1", "p2")
    assert deckout_clock(env.g, "p1") == (0.0, 0.0, 0.0)
    assert deckout_clock(env.g, "p2") == (0.0, 0.0, 0.0)


def test_clock_is_in_the_observation_and_is_seat_relative():
    """It must actually reach the actor, and be viewer-oriented: exactly one seat draws next
    and exactly one decks first, so those bits must DISAGREE between the seats."""
    from fishrl.env.aec_env import FishAEC
    env = FishAEC(max_decisions=400)
    env.reset(seed=3)
    rng = np.random.default_rng(0)
    while env.agents and env.g.active_player not in ("p1", "p2"):   # play past the pregame
        s = env.agent_selection
        m = env.observe(s)["action_mask"]
        env.step(int(rng.choice(np.flatnonzero(m))))
    g = env.g
    o1, o2 = encode_observation(g, "p1"), encode_observation(g, "p2")
    assert o1.shape == (OBS_DIM,)
    k = TOKENS_DIM + ACTOR_GLOBALS["clock"][0]
    c1, c2 = o1[k:k + 3], o2[k:k + 3]
    assert c1[0] == c2[0] == float(len(g.library) % 2)   # parity is seat-agnostic
    assert c1[1] != c2[1]                                # exactly one seat draws next
    assert c1[2] != c2[2]                                # exactly one seat decks first
    # the critic carries the same clock, from p1's side
    kc = TOKENS_DIM + CRITIC_GLOBALS["clock"][0]
    assert np.array_equal(encode_critic(g)[kc:kc + 3], c1)
