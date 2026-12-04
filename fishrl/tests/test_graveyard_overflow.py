"""Graveyard overflow ordering: the graveyard packs last into the fixed token budget.
While it fits, its tokens are in append order; past the budget the kept tokens are
chosen by value (AKs first, one of each distinct instant/sorcery name, then the
newest of the rest) -- identically in the actor and critic views."""
from __future__ import annotations

import copy

import numpy as np

from fishrl.forgetful_fish import engine as E
from fishrl.forgetful_fish.cards import load_decklist
from fishrl.obs import vocab as V
from fishrl.obs.encoder import (CARD_F, F_ZONE, T_CARD, TOKENS_DIM, ZONE_INDEX, encode_critic,
                                encode_observation, graveyard_order)

_AK = "Accumulated Knowledge"


def _game(n_gy: int, seed=5):
    g = E.new_multiplayer_game(load_decklist(), p1_name="p1", p2_name="p2", seed=seed)
    E.choose_play_order(g, g.pending.player, "first")
    for _ in range(2):
        E.mulligan_decision(g, g.pending.player, "keep")
    # mill the top n_gy cards of the shared library into the graveyard, in draw order
    for _ in range(n_gy):
        g.graveyard.append(g.library.pop(0).instance_id)
    return g


def _overflowing_game(extra: int = 30, seed=5):
    """The 80-card pool alone cannot outgrow the T_CARD-token budget, so mill the whole
    library and then append `extra` cloned cards (fresh instance ids) to the
    graveyard until it overflows."""
    g = _game(0, seed)
    while g.library:
        g.graveyard.append(g.library.pop(0).instance_id)
    src = list(g.graveyard)
    for k in range(extra):
        o = copy.deepcopy(g.objects[src[k % len(src)]])
        o.instance_id = f"clone{k}"
        g.objects[o.instance_id] = o
        g.graveyard.append(o.instance_id)
    return g


def _rows(x):
    return x[:TOKENS_DIM].reshape(T_CARD, CARD_F)


def _gy_names(x) -> list:
    rows = _rows(x)
    gy = rows[rows[:, F_ZONE + ZONE_INDEX["graveyard"]] == 1.0]
    return [V.CARD_NAMES[int(np.argmax(r[:V.N_NAMES]))] for r in gy]


def _n_other_tokens(x) -> int:
    rows = _rows(x)
    zone = rows[:, F_ZONE:F_ZONE + len(ZONE_INDEX)]
    return int(((zone.sum(1) == 1.0) & (zone[:, ZONE_INDEX["graveyard"]] == 0.0)).sum())


def test_order_helper():
    items = [("Island", "Land"), ("Memory Lapse", "Instant"), (_AK, "Instant"),
             ("Memory Lapse", "Instant"), ("Dandân", "Creature - Fish"), ("Ponder", "Sorcery"),
             (_AK, "Instant"), ("Dandân", "Creature - Fish")]
    nm, tl = (lambda x: x[0]), (lambda x: x[1])
    assert graveyard_order(items, 8, nm, tl) == items                   # no overflow: untouched
    out = graveyard_order(items, 5, nm, tl)
    assert [x[0] for x in out] == [_AK, _AK,
                                   "Memory Lapse", "Ponder",           # one per distinct name
                                   "Dandân"]                            # newest of the rest
    assert graveyard_order(items, 2, nm, tl) == [items[2], items[6]]    # cap respected


def test_no_change_below_capacity():
    g = _game(40)
    names = [g.objects[i].name for i in g.graveyard]
    assert _gy_names(encode_observation(g, "p1")) == names              # append order, all 40
    assert _gy_names(encode_critic(g)) == names


def test_overflow_orders_by_value_in_every_view():
    g = _overflowing_game()
    obj = g.objects
    gy = list(g.graveyard)
    n_ak = sum(obj[i].name == _AK for i in gy)
    assert n_ak > 0
    for x in (encode_observation(g, "p1"), encode_observation(g, "p2"), encode_critic(g)):
        budget = T_CARD - _n_other_tokens(x)
        assert budget < len(gy)                                          # really overflowing
        exp = [obj[i].name for i in graveyard_order(gy, budget, lambda i: obj[i].name,
                                                    lambda i: obj[i].type_line)]
        got = _gy_names(x)
        assert got == exp and len(got) == budget
        assert got[:n_ak] == [_AK] * n_ak                                # every AK kept, first
        # one of each distinct instant / sorcery name survives
        spells = {obj[i].name for i in gy
                  if any(t in obj[i].type_line.lower() for t in ("instant", "sorcery"))}
        assert spells <= set(got)
        # the newest card of the remainder survives
        rest = [i for i in gy if obj[i].name != _AK and obj[i].name not in spells]
        assert obj[rest[-1]].name in got
