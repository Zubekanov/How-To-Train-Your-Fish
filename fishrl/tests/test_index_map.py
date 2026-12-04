"""The index map points every legal slot action at the right card.

Over random self-play (every pending type that comes up, compound builder
sub-steps included), each legal slot-indexed action must resolve to an occupied
token whose identity is the card that action refers to, or, for ``name_card``,
to the vocabulary index of the named card. A slot action with no token would be
scored from a zero vector: legal but blind.
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from fishrl.env.aec_env import FishAEC
from fishrl.obs import encoder as E
from fishrl.obs import vocab as V
from fishrl.spaces import action_space as A
from fishrl.spaces.candidates import SINGLE_TYPES, compound_lists, single_list

_HAND_BLOCKS = ("PLAY_HAND", "PLAY_HAND_ALT", "CYCLE_HAND")
_BF_BLOCKS = ("TAP_LAND", "ACTIVATE")


def _name_of_row(row) -> str | None:
    hot = np.flatnonzero(row[:V.N_NAMES])
    return V.CARD_NAMES[hot[0]] if hot.size == 1 else None


def _expected(env, seat, block: str, local: int):
    """('token', iid-or-name) or ('name', vocab index) for a legal slot action."""
    g = env.g
    p = g.players[seat]
    if block in _HAND_BLOCKS:
        return "token", p.hand[local]
    if block == "TAP_LAND":
        return "token", p.battlefield[local]
    if block == "ACTIVATE":
        return "token", p.battlefield[local // A.ABIL_SLOTS]
    pend = g.pending
    if block == "PICK_SINGLE":
        item = single_list(g, pend)[local]
        if pend.type == "name_card":
            return "name", V.NAME_INDEX[item]
        if pend.type == "order_triggers":
            return "token", g.objects[item["source"]].name
        if pend.type == "search_library":
            return "token", g.objects[item].name     # one token per name
        return "token", item
    a_items, b_items = compound_lists(g, pend)
    return "token", (a_items if block == "PICK_A" else b_items)[local]


def _field_for(block: str, local: int):
    if block in _HAND_BLOCKS:
        return "hand", local
    if block == "TAP_LAND":
        return "bf", local
    if block == "ACTIVATE":
        return "bf", local // A.ABIL_SLOTS
    return {"PICK_SINGLE": "single", "PICK_A": "a", "PICK_B": "b"}[block], local


def test_every_legal_slot_action_resolves_to_its_card():
    rng = np.random.default_rng(0)
    env = FishAEC(max_decisions=1500)
    checked = Counter()
    for seed in range(12):
        env.reset(seed=seed)
        for seat in env.agent_iter(max_iter=8000):
            if env.terminations[seat] or env.truncations[seat]:
                env.step(None)
                continue
            obs = env.observe(seat)
            x, mask = obs["observation"], obs["action_mask"]
            rows = x[:E.TOKENS_DIM].reshape(E.T_CARD, E.CARD_F)
            idx = x[E.OBS_INDEX:E.OBS_INDEX + E.INDEX_DIM]
            g = env.g
            for a in np.flatnonzero(mask):
                block, local = A.decode(int(a))
                if block not in _HAND_BLOCKS + _BF_BLOCKS + ("PICK_SINGLE", "PICK_A", "PICK_B"):
                    continue
                kind, want = _expected(env, seat, block, local)
                field, k = _field_for(block, local)
                ptype = g.pending.type if g.pending is not None else "-"
                if kind == "name":
                    got = int(idx[E.INDEX_FIELDS["name"][0] + k])
                    assert got == want, (seed, ptype, block, local)
                    checked["name_card"] += 1
                    continue
                tok = int(idx[E.INDEX_FIELDS[field][0] + k])
                assert 0 <= tok < E.T_CARD, (seed, ptype, block, local, tok)
                row = rows[tok]
                assert row[E.F_UNK] + row[E.F_KNOWN] > 0, (seed, ptype, block, local)
                name = want if isinstance(want, str) and want in V.NAME_INDEX else g.objects[want].name
                assert _name_of_row(row) == name, (seed, ptype, block, local, name)
                checked[ptype if block.startswith("PICK") else block] += 1
            env.step(int(rng.choice(np.flatnonzero(mask))))
    # the sweep must actually reach the decision kinds the pointer heads serve
    for k in ("PLAY_HAND", "TAP_LAND", "choose_targets", "declare_attackers"):
        assert checked[k] > 0, (k, checked)
    assert sum(checked[t] for t in SINGLE_TYPES) > 0, checked
