"""Aliasing and visibility guards for the v4 observation.

Each test builds two engine states that differ in exactly one decision-relevant
fact and checks that the observation tells them apart through the field meant to
carry it (not merely "the vectors differ"). The visibility tests check the
reverse: facts the seat cannot know leave its observation unchanged.
"""
from __future__ import annotations

import copy

import numpy as np
import pytest

from fishrl.env.aec_env import FishAEC
from fishrl.forgetful_fish.state import StackObject, add_text_change
from fishrl.obs import encoder as E

ROWS = (E.T_CARD, E.CARD_F)


@pytest.fixture
def g():
    """A quiet main-phase state: p1 active with priority, empty hands, no pending."""
    env = FishAEC()
    env.reset(seed=0)
    g = env.g
    g.pending = None
    g.current_step = "main1"
    g.turn_number = 5
    g.active_player = g.priority_player = "p1"
    g.first_player = "p1"
    return g


def _take(g, name: str) -> str:
    """Pop the first library card called `name`; returns its instance id."""
    for i, s in enumerate(g.library):
        if g.objects[s.instance_id].name == name:
            return g.library.pop(i).instance_id
    raise LookupError(name)


def _to_bf(g, name: str, pid: str) -> str:
    iid = _take(g, name)
    o = g.objects[iid]
    o.controller = o.owner = pid
    o.entered_this_turn = False
    o.known_by = ["p1", "p2"]
    g.players[pid].battlefield.append(iid)
    return iid


def _to_hand(g, name: str, pid: str, known_by=None) -> str:
    iid = _take(g, name)
    o = g.objects[iid]
    o.controller = o.owner = pid
    o.known_by = list(known_by if known_by is not None else [pid])
    g.players[pid].hand.append(iid)
    return iid


def _rows(vec) -> np.ndarray:
    return vec[:E.TOKENS_DIM].reshape(ROWS)


def _token_of(g, vec, iid, viewer="p1") -> int:
    """Token row of a card, found through the index map (hand / battlefield slots)."""
    idx = vec[E.OBS_INDEX:E.OBS_INDEX + E.INDEX_DIM]
    for field, zone in (("hand", g.players[viewer].hand), ("bf", g.players[viewer].battlefield)):
        if iid in zone:
            return int(idx[E.INDEX_FIELDS[field][0] + zone.index(iid)])
    raise LookupError(iid)


def _name_row(rows, name: str) -> list:
    from fishrl.obs import vocab as V
    k = V.NAME_INDEX[name]
    return [r for r in range(rows.shape[0]) if rows[r, k] == 1.0]


def _field(row, name, width=1):
    o = E.F[name]
    return row[o:o + width]


# ── library depth ─────────────────────────────────────────────────────────────
def test_known_library_card_carries_its_true_depth(g):
    top, bottom = g.library[0], g.library[-1]
    top.known_by["p1"] = True
    v_top = E.encode_observation(g, "p1")
    top.known_by["p1"] = False
    bottom.known_by["p1"] = True
    v_bot = E.encode_observation(g, "p1")

    def lib_row(v):
        rows = _rows(v)
        r = [i for i in range(E.T_CARD) if rows[i, E.F_ZONE + E.ZONE_INDEX["library"]] == 1.0]
        assert len(r) == 1
        return _field(rows[r[0]], "lib", 6)

    lt, lb = lib_row(v_top), lib_row(v_bot)
    assert lt[1] == 1.0 and lt[5] == 0.0 and lt[0] == 0.0       # top: depth 0, not bottom
    assert lb[5] == 1.0 and lb[1] == 0.0 and lb[4] == 0.0       # bottom: 0 cards below


def test_unknown_library_cards_are_not_tokens(g):
    rows = _rows(E.encode_observation(g, "p1"))
    assert not rows[:, E.F_ZONE + E.ZONE_INDEX["library"]].any()


# ── stack kind and modes ──────────────────────────────────────────────────────
def test_stack_kind_separates_spell_from_ability(g):
    src = _to_bf(g, "Halimar Depths", "p1")
    g.stack = [StackObject("s1", kind="activated", source_instance_id=src, controller="p1")]
    v_act = E.encode_observation(g, "p1")
    charm = _to_hand(g, "Vision Charm", "p1")
    g.players["p1"].hand.remove(charm)
    g.stack = [StackObject("s1", kind="spell", source_instance_id=charm, controller="p1")]
    v_spell = E.encode_observation(g, "p1")

    def stack_row(v):
        rows = _rows(v)
        r = [i for i in range(E.T_CARD) if rows[i, E.F_ZONE + E.ZONE_INDEX["stack"]] == 1.0]
        assert len(r) == 1
        return rows[r[0]]

    ka = _field(stack_row(v_act), "stk_kind", len(E.STACK_KINDS))
    ks = _field(stack_row(v_spell), "stk_kind", len(E.STACK_KINDS))
    assert ka[E.STACK_KINDS.index("activated")] == 1.0
    assert ks[E.STACK_KINDS.index("spell")] == 1.0


def test_modal_spell_mode_is_visible(g):
    charm = _to_hand(g, "Vision Charm", "p1")
    g.players["p1"].hand.remove(charm)
    g.stack = [StackObject("s1", kind="spell", source_instance_id=charm, controller="p2")]
    modes = {}
    for mode in E.MODE_VOCAB:
        g.objects[charm].chosen["mode"] = mode
        rows = _rows(E.encode_observation(g, "p1"))
        r = [i for i in range(E.T_CARD) if rows[i, E.F_ZONE + E.ZONE_INDEX["stack"]] == 1.0][0]
        modes[mode] = _field(rows[r], "stk_mode", len(E.MODE_VOCAB)).copy()
        assert _field(rows[r], "stk_mine")[0] == 0.0               # opponent's spell
    vals = list(modes.values())
    assert not np.array_equal(vals[0], vals[1])


# ── text changes ──────────────────────────────────────────────────────────────
def test_permanent_and_eot_text_changes_differ(g):
    a = _to_bf(g, "Dandân", "p2")
    b = _to_bf(g, "Dandân", "p2")
    assert add_text_change(g.objects[a], "Island", "Swamp", eot=False, turn=g.turn_number)
    assert add_text_change(g.objects[b], "Island", "Swamp", eot=True, turn=g.turn_number)
    rows = _rows(E.encode_observation(g, "p1"))
    dandans = [r for r in _name_row(rows, "Dandân")]
    assert len(dandans) == 2
    pairs = {(rows[r, E.F["txt_perm"]], rows[r, E.F["txt_eot"]]) for r in dandans}
    assert pairs == {(1.0, 0.0), (0.0, 1.0)}


# ── phasing ───────────────────────────────────────────────────────────────────
def test_phased_out_is_visible(g):
    iid = _to_bf(g, "Dandân", "p1")
    v0 = E.encode_observation(g, "p1")
    g.objects[iid].phased_out = True
    v1 = E.encode_observation(g, "p1")
    assert _rows(v0)[_token_of(g, v0, iid), E.F["phased"]] == 0.0
    assert _rows(v1)[_token_of(g, v1, iid), E.F["phased"]] == 1.0


# ── combat ────────────────────────────────────────────────────────────────────
def test_blockers_link_to_the_attacker_they_block(g):
    a1, a2 = _to_bf(g, "Dandân", "p1"), _to_bf(g, "Dandân", "p1")
    b1, b2 = _to_bf(g, "Dandân", "p2"), _to_bf(g, "Dandân", "p2")
    g.current_step = "declare_blockers"

    def enc(pairs):
        g.combat.attackers = {a1: {"target": "p2", "blockers": [pairs[0]]},
                              a2: {"target": "p2", "blockers": [pairs[1]]}}
        return E.encode_observation(g, "p1")

    v = enc((b1, b2))
    w = enc((b2, b1))
    assert not np.array_equal(v, w)
    rows = _rows(v)
    ra1, ra2 = _token_of(g, v, a1), _token_of(g, v, a2)
    atk1 = _field(rows[ra1], "atk_id", E.L_COMBAT)
    atk2 = _field(rows[ra2], "atk_id", E.L_COMBAT)
    assert rows[ra1, E.F["attacking"]] == 1.0 and atk1.sum() == 1.0
    assert not np.array_equal(atk1, atk2)
    # each blocker's "blocks" field equals its attacker's id
    blk = [r for r in _name_row(rows, "Dandân") if rows[r, E.F["blocking"]] == 1.0]
    assert len(blk) == 2
    got = {tuple(_field(rows[r], "blocks", E.L_COMBAT)) for r in blk}
    assert got == {tuple(atk1), tuple(atk2)}


# ── globals ───────────────────────────────────────────────────────────────────
def test_land_played_this_turn_is_visible(g):
    off = E.TOKENS_DIM + E.ACTOR_GLOBALS["me"][0] + 12
    g.players["p1"].land_played_this_turn = False
    assert E.encode_observation(g, "p1")[off] == 0.0
    g.players["p1"].land_played_this_turn = True
    assert E.encode_observation(g, "p1")[off] == 1.0


# ── stack targets ─────────────────────────────────────────────────────────────
def _lapse_stack(g, n: int, deep_target: str, depth_from_top: int) -> None:
    """n Memory Lapse spells; the one `depth_from_top` below the top targets
    `deep_target`, the rest target a player."""
    objs = []
    for k in range(n):
        iid = _take(g, "Memory Lapse")
        g.objects[iid].controller = "p2"
        objs.append(StackObject(f"s{k}", kind="spell", source_instance_id=iid, controller="p2",
                                targets=[{"type": "player", "id": "p1"}]))
    objs[n - 1 - depth_from_top].targets = [{"type": "object", "id": deep_target}]
    g.stack = objs                                     # last = top


def test_target_identity_below_the_top_of_the_stack(g):
    x, y = _to_bf(g, "Dandân", "p1"), _to_bf(g, "Dandân", "p1")
    depth = 4
    gx, gy = copy.deepcopy(g), copy.deepcopy(g)
    _lapse_stack(gx, 5, x, depth)
    _lapse_stack(gy, 5, y, depth)
    vx, vy = E.encode_observation(gx, "p1"), E.encode_observation(gy, "p1")
    rx, ry = _rows(vx), _rows(vy)
    tgt_x = _field(rx[_token_of(gx, vx, x)], "tgt_by", E.L_STACK)
    tgt_y = _field(ry[_token_of(gy, vy, x)], "tgt_by", E.L_STACK)
    assert tgt_x[depth] == 1.0 and tgt_x.sum() == 1.0
    assert tgt_y.sum() == 0.0                            # x is not targeted in gy
    assert _field(ry[_token_of(gy, vy, y)], "tgt_by", E.L_STACK)[depth] == 1.0
    # the stack token at that depth carries the matching link id
    stack_rows = [i for i in range(E.T_CARD) if rx[i, E.F_ZONE + E.ZONE_INDEX["stack"]] == 1.0]
    linked = [i for i in stack_rows if _field(rx[i], "stk_id", E.L_STACK)[depth] == 1.0]
    assert len(linked) == 1


def test_identical_dandans_are_told_apart_by_targeting(g):
    a, b = _to_bf(g, "Dandân", "p2"), _to_bf(g, "Dandân", "p2")
    ga, gb = copy.deepcopy(g), copy.deepcopy(g)
    _lapse_stack(ga, 1, a, 0)
    _lapse_stack(gb, 1, b, 0)
    va, vb = E.encode_observation(ga, "p1"), E.encode_observation(gb, "p1")
    assert not np.array_equal(va, vb)
    ra = _rows(va)
    targeted = [r for r in _name_row(ra, "Dandân") if ra[r, E.F["tgt_by"]] == 1.0]
    assert len(targeted) == 1


# ── candidates already on the table ──────────────────────────────────────────
def _occupied(rows) -> int:
    return int(((rows[:, E.F_UNK] + rows[:, E.F_KNOWN]) > 0).sum())


@pytest.mark.parametrize("critic", [False, True])
def test_graveyard_candidates_are_not_packed_twice(g, critic):
    """A Mystic Sanctuary choice names graveyard cards: each keeps ONE token, labelled
    graveyard and flagged as a candidate, and the decision adds no tokens at all."""
    from fishrl.forgetful_fish.state import PendingDecision
    spells = ("Brainstorm", "Ponder", "Predict", "Memory Lapse",
              "Accumulated Knowledge", "Mystical Tutor")
    gy = [_take(g, n) for n in spells]
    g.graveyard.extend(gy)
    src = _to_bf(g, "Mystic Sanctuary", "p1")
    enc = (lambda: E.encode_critic(g)) if critic else (lambda: E.encode_observation(g, "p1"))
    before = _occupied(_rows(enc()))
    g.pending = PendingDecision(type="choose_graveyard", player="p1", context={
        "eligible": list(gy), "may": True, "resolving": src})
    vec = enc()
    rows = _rows(vec)
    assert _occupied(rows) == before
    zone = lambda r, z: rows[r, E.F_ZONE + E.ZONE_INDEX[z]]
    gy_tokens = [r for r in range(E.T_CARD) if zone(r, "graveyard")]
    assert len(gy_tokens) == len(g.graveyard)
    assert not any(zone(r, "cand") for r in range(E.T_CARD))
    flagged = [r for r in gy_tokens if _field(rows[r], "cand_single")[0]]
    assert len(flagged) == len(gy)
    if not critic:                            # the pointer lands on those same tokens
        idx = vec[E.OBS_INDEX:E.OBS_INDEX + E.INDEX_DIM]
        s0 = E.INDEX_FIELDS["single"][0]
        assert sorted(int(idx[s0 + k]) for k in range(len(gy))) == sorted(flagged)


# ── visibility ────────────────────────────────────────────────────────────────
def test_opponent_hand_identity_does_not_leak(g):
    """Swapping the identities of the opponent's unseen hand cards leaves the actor
    observation unchanged (the critic, which sees both hands, does change)."""
    for name in ("Dandân", "Island", "Brainstorm"):
        _to_hand(g, name, "p2")
    v0, c0 = E.encode_observation(g, "p1"), E.encode_critic(g)
    swapped = copy.deepcopy(g)
    h = swapped.players["p2"].hand
    for iid, name in zip(h, ("Island", "Brainstorm", "Dandân")):
        o = swapped.objects[iid]
        o.name = name
    v1, c1 = E.encode_observation(swapped, "p1"), E.encode_critic(swapped)
    # the actor's belief globals depend on the public pool only; tokens are hidden
    assert np.array_equal(v0, v1)
    assert not np.array_equal(c0, c1)
    rows = _rows(v0)
    opp = [r for r in range(E.T_CARD) if rows[r, E.F_ZONE + E.ZONE_INDEX["opp_hand"]] == 1.0]
    assert len(opp) == 3
    for r in opp:
        assert rows[r, E.F_UNK] == 1.0
        assert not rows[r, :E.F_UNK].any()                 # no name one-hot


def test_revealed_opponent_card_is_visible(g):
    iid = _to_hand(g, "Dandân", "p2", known_by=["p2", "p1"])
    rows = _rows(E.encode_observation(g, "p1"))
    opp = [r for r in range(E.T_CARD) if rows[r, E.F_ZONE + E.ZONE_INDEX["opp_hand"]] == 1.0]
    assert len(opp) == 1 and rows[opp[0], E.F_UNK] == 0.0
    assert opp[0] in _name_row(rows, g.objects[iid].name)


def test_library_order_does_not_leak(g):
    """Reordering cards the seat does not know leaves its observation unchanged."""
    v0 = E.encode_observation(g, "p1")
    shuffled = copy.deepcopy(g)
    shuffled.library.reverse()
    assert np.array_equal(v0, E.encode_observation(shuffled, "p1"))


def test_opponent_pending_context_is_hidden(g):
    """The seat sees that the opponent is deciding, not what they are choosing from."""
    from fishrl.forgetful_fish.state import PendingDecision
    _to_hand(g, "Dandân", "p2")
    _to_hand(g, "Island", "p2")
    g.pending = PendingDecision("discard", "p2", {"n": 1})
    v = E.encode_observation(g, "p1")
    rows = _rows(v)
    for f in ("cand_single", "cand_a", "cand_b"):
        assert not rows[:, E.F[f]].any()
    idx = v[E.OBS_INDEX:E.OBS_INDEX + E.INDEX_DIM]
    a0, n = E.INDEX_FIELDS["a"]
    assert (idx[a0:a0 + n] == -1).all()
