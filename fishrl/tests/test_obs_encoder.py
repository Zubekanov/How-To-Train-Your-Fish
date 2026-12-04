"""The actor and critic observations: fixed size, the actor never leaks hidden card
identities while the critic sees both hands, and text changes are visible."""
import numpy as np

from fishrl.forgetful_fish import engine as E
from fishrl.forgetful_fish import state as S
from fishrl.forgetful_fish.cards import load_decklist
from fishrl.obs import vocab as V
from fishrl.obs.encoder import (CARD_F, CRITIC_DIM, F, F_KNOWN, F_UNK, F_ZONE, OBS_DIM,
                                T_CARD, TOKENS_DIM, ZONE_INDEX, encode_critic,
                                encode_observation)


def _opened_game(seed=0):
    """A game driven through the opening so both seats hold a 7-card hand."""
    g = E.new_multiplayer_game(load_decklist(), p1_name="p1", p2_name="p2", seed=seed)
    E.choose_play_order(g, g.pending.player, "first")
    guard = 0
    while g.pending is not None and g.pending.type == "mulligan" and guard < 10:
        guard += 1
        E.mulligan_decision(g, g.pending.player, "keep")
    return g


def _zone_rows(x, zone: str) -> np.ndarray:
    """The card-token rows of `x` whose zone one-hot is `zone`, in token order."""
    rows = x[:TOKENS_DIM].reshape(T_CARD, CARD_F)
    return rows[rows[:, F_ZONE + ZONE_INDEX[zone]] == 1.0]


def test_obs_fixed_size_and_finite():
    g = _opened_game()
    obs = encode_observation(g, "p1")
    assert obs.shape == (OBS_DIM,) and obs.dtype == np.float32
    assert np.all(np.isfinite(obs))
    crit = encode_critic(g)
    assert crit.shape == (CRITIC_DIM,) and crit.dtype == np.float32
    assert np.all(np.isfinite(crit))


def test_no_opponent_hand_identity_leak():
    g = _opened_game()
    for viewer, opp in (("p1", "p2"), ("p2", "p1")):
        rows = _zone_rows(encode_observation(g, viewer), "opp_hand")
        assert len(rows) == len(g.players[opp].hand) > 0
        for row in rows:
            assert row[:V.N_NAMES].sum() == 0.0, "leaked an opponent hand card's identity"
            assert row[F_UNK] == 1.0
            assert row[F_KNOWN] == 0.0


def test_own_hand_is_visible():
    g = _opened_game()
    rows = _zone_rows(encode_observation(g, "p1"), "own_hand")
    hand = [g.objects[i].name for i in g.players["p1"].hand]
    assert len(rows) == len(hand) > 0
    for row, name in zip(rows, hand):
        assert row[:V.N_NAMES].argmax() == V.NAME_INDEX[name] and row[:V.N_NAMES].sum() == 1.0
        assert row[F_KNOWN] == 1.0


def test_critic_sees_opponent_hand_actor_does_not():
    g = _opened_game()
    p2_hand = [g.objects[i].name for i in g.players["p2"].hand]
    assert p2_hand
    crit_rows = _zone_rows(encode_critic(g), "opp_hand")     # critic is p1-oriented
    assert [V.CARD_NAMES[int(r[:V.N_NAMES].argmax())] for r in crit_rows] == p2_hand
    assert (crit_rows[:, F_KNOWN] == 1.0).all() and (crit_rows[:, F_UNK] == 0.0).all()
    act_rows = _zone_rows(encode_observation(g, "p1"), "opp_hand")
    assert len(act_rows) == len(p2_hand)
    assert act_rows[:, :V.N_NAMES].sum() == 0.0


def test_text_change_exposed_in_observation():
    """A Mind-Bended Island (Island->Swamp) shows its EFFECTIVE basic type and the
    text-altered flag in the observation, not just the printed name 'Island'."""
    g = E.new_multiplayer_game(load_decklist(), p1_name="p1", p2_name="p2", seed=2)
    isl = next(i for i, o in g.objects.items() if o.name == "Island")
    g.library = [s for s in g.library if s.instance_id != isl]
    g.players["p1"].battlefield = [isl]
    g.objects[isl].controller = "p1"
    assert S.add_text_change(g.objects[isl], "Island", "Swamp", eot=False, turn=1)
    g.active_player, g.current_step = "p1", "main1"

    rows = _zone_rows(encode_observation(g, "p1"), "own_bf")
    assert len(rows) == 1
    row = rows[0]
    B = list(S.BASIC_TYPES)
    tl = F["basic_tl"]
    assert row[:V.N_NAMES].argmax() == V.NAME_INDEX["Island"]    # printed name unchanged
    assert row[tl + B.index("Swamp")] == 1.0                     # effective type is now Swamp
    assert row[tl + B.index("Island")] == 0.0
    assert row[F["txt_perm"]] == 1.0                             # text-altered flag set
    assert row[F["txt_eot"]] == 0.0


def test_determinism_same_seed():
    a = encode_observation(_opened_game(3), "p1")
    b = encode_observation(_opened_game(3), "p1")
    assert np.array_equal(a, b)
    assert np.array_equal(encode_critic(_opened_game(3)), encode_critic(_opened_game(3)))
