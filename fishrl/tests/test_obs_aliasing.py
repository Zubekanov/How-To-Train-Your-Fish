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
        return _field(rows[r[0]], "lib", 8)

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


# ── what each seat knows of the library ───────────────────────────────────────
def _lib_rows(v) -> list:
    rows = _rows(v)
    return [rows[i] for i in range(E.T_CARD) if rows[i, E.F_ZONE + E.ZONE_INDEX["library"]]]


def test_slot_only_the_opponent_knows_is_a_face_down_library_token(g):
    """The opponent looked at the top card: the seat sees THAT they know it and where
    it is, never which card it is."""
    g.library[0].known_by["p2"] = True
    v = E.encode_observation(g, "p1")
    (row,) = _lib_rows(v)
    assert row[E.F_UNK] == 1.0 and not row[:E.F_UNK].any()
    assert tuple(_field(row, "lib_know", 4)) == (0.0, 0.0, 1.0, 0.0)
    assert _field(row, "lib", 10)[1] == 1.0                       # the top slot
    other = copy.deepcopy(g)                                     # a different card there
    other.library[0], other.library[5] = other.library[5], other.library[0]
    other.library[0].known_by["p2"], other.library[5].known_by["p2"] = True, False
    assert np.array_equal(v, E.encode_observation(other, "p1"))


def test_library_token_says_whose_draw_reaches_it(g):
    """Turn draws alternate, so a known card's depth parity decides who draws it; the
    bit follows the seat and the step (the active player's own draw is still to come
    in their upkeep)."""
    for d in (0, 1, 4):
        g.library[d].known_by["p1"] = g.library[d].known_by["p2"] = True
    owner = lambda v: [tuple(_field(r, "lib", 10)[8:]) for r in _lib_rows(v)]   # noqa: E731
    mine, theirs = (1.0, 0.0), (0.0, 1.0)
    assert owner(E.encode_observation(g, "p1")) == [theirs, mine, theirs]    # p2 draws next
    assert owner(E.encode_observation(g, "p2")) == [mine, theirs, mine]
    assert owner(E.encode_critic(g)) == [theirs, mine] * (E.LIB_SLOTS // 2)   # the true top LIB_SLOTS
    g.current_step = "upkeep"
    assert owner(E.encode_observation(g, "p1")) == [mine, theirs, mine]
    g.active_player = None                                # pregame: no play order yet
    assert owner(E.encode_observation(g, "p1")) == [(0.0, 0.0)] * 3


def test_library_token_says_whether_the_opponent_knows_it_too(g):
    g.library[0].known_by["p1"] = True
    alone = _lib_rows(E.encode_observation(g, "p1"))[0].copy()
    g.library[0].known_by["p2"] = True
    both = _lib_rows(E.encode_observation(g, "p1"))[0]
    assert tuple(_field(alone, "lib_know", 4)) == (1.0, 0.0, 0.0, 0.0)
    assert tuple(_field(both, "lib_know", 4)) == (1.0, 0.0, 1.0, 0.0)


def test_cards_known_within_a_run_show_the_run_not_their_order(g):
    """After the opponent rearranges the top three out of sight, the seat's two known
    cards are tokens carrying the run's extent, and the true order does not reach the
    observation."""
    from fishrl.forgetful_fish.state import forget_rearranged
    names = [g.objects[s.instance_id].name for s in g.library[:3]]
    for s in g.library[:2]:
        s.known_by["p1"] = True
    for s in g.library[:3]:
        s.known_by["p2"] = True
    forget_rearranged(g, g.library[:3], "p2")
    v = E.encode_observation(g, "p1")
    lib = _lib_rows(v)
    assert len(lib) == 3
    faces = [r for r in lib if r[E.F_UNK] == 0.0]
    assert sorted(names[:2]) == sorted(
        next(n for n, k in E.V.NAME_INDEX.items() if r[k] == 1.0) for r in faces)
    for r in lib:
        f = _field(r, "lib", 8)
        assert f[6] == 1.0 and f[7] == 3 / 8.0 and f[0] == 0.0     # in a run of 3 from the top
        assert not f[1:4].any()                                      # no exact depth
    for r in faces:
        assert tuple(_field(r, "lib_know", 4)) == (0.0, 1.0, 1.0, 0.0)
    for order in ((1, 0, 2), (2, 1, 0), (0, 2, 1)):
        h = copy.deepcopy(g)
        h.library[:3] = [h.library[i] for i in order]
        assert np.array_equal(v, E.encode_observation(h, "p1")), order


def test_critic_library_tokens_carry_each_seats_knowledge(g):
    g.library[0].known_by["p1"] = True
    g.library[1].known_by["p2"] = True
    lib = _lib_rows(E.encode_critic(g))
    assert len(lib) == E.LIB_SLOTS
    assert tuple(_field(lib[0], "lib_know", 4)) == (1.0, 0.0, 0.0, 0.0)
    assert tuple(_field(lib[1], "lib_know", 4)) == (0.0, 0.0, 1.0, 0.0)
    assert not _field(lib[2], "lib_know", 4).any()


def test_library_search_shows_the_whole_library_by_name(g):
    """The searcher sees every library card: one library token per name with its copy
    count, the eligible names flagged as the candidates, and no depth (the library is
    shuffled when the search ends)."""
    from collections import Counter
    from fishrl.forgetful_fish import engine as ENG
    src = _to_hand(g, "Mystical Tutor", "p1")
    g.players["p1"].hand.remove(src)
    assert ENG.start_library_search(g, "p1", src, types=("instant", "sorcery"))
    v = E.encode_observation(g, "p1")
    lib = _lib_rows(v)
    counts = Counter(g.objects[s.instance_id].name for s in g.library)
    assert len(lib) == len(counts)
    for r in lib:
        name = next(n for n, k in E.V.NAME_INDEX.items() if r[k] == 1.0)
        assert abs(_field(r, "cand_count")[0] - counts[name] / E.COUNT_SCALE) < 1e-6
        assert not _field(r, "lib", 8).any()
        tl = next(g.objects[s.instance_id].type_line for s in g.library
                  if g.objects[s.instance_id].name == name).lower()
        assert bool(_field(r, "cand_single")[0]) == ("instant" in tl or "sorcery" in tl)
    idx = v[E.OBS_INDEX:E.OBS_INDEX + E.INDEX_DIM]
    s0 = E.INDEX_FIELDS["single"][0]
    from fishrl.spaces.candidates import single_list
    rows = _rows(v)
    for k, iid in enumerate(single_list(g, g.pending)[:8]):
        assert rows[int(idx[s0 + k]), E.V.NAME_INDEX[g.objects[iid].name]] == 1.0


# ── the spell being resolved, and the spell being cast ────────────────────────
def test_resolving_spell_has_a_token(g):
    """Mind Bend (lasting) and Crystal Spray (until end of turn) ask the same
    text-change question; the spell is off the stack while it resolves, so only its
    own token tells them apart. The opponent sees it as well."""
    from fishrl.forgetful_fish import engine as ENG
    tgt = _to_bf(g, "Island", "p2")
    seen = {}
    for name in ("Mind Bend", "Crystal Spray"):
        h = copy.deepcopy(g)
        src = _to_hand(h, name, "p1")
        h.players["p1"].hand.remove(src)
        assert ENG.start_text_change(h, "p1", src, then="mind_bend", change_targets=[tgt])
        for viewer in ("p1", "p2"):
            rows = _rows(E.encode_observation(h, viewer))
            (r,) = [i for i in range(E.T_CARD) if rows[i, E.F["resolving"]]]
            assert rows[r, E.F_ZONE + E.ZONE_INDEX["stack"]] == 1.0
            assert rows[r, E.V.NAME_INDEX[name]] == 1.0
            assert rows[r, E.F["stk_mine"]] == float(viewer == "p1")
            assert not _field(rows[r], "stk_id", E.L_STACK).any()      # not on the stack
        seen[name] = E.encode_observation(h, "p1")
    assert not np.array_equal(seen["Mind Bend"], seen["Crystal Spray"])


def test_card_being_cast_is_marked_while_choosing_targets_and_paying(g):
    """Two different target spells in hand: which one the targets (and then the mana)
    are for is on its token, and the chosen target is marked during the payment."""
    from fishrl.forgetful_fish import engine as ENG
    from fishrl.forgetful_fish.state import PendingDecision
    for _ in range(3):
        _to_bf(g, "Island", "p1")
    isl = _to_bf(g, "Island", "p2")
    bend, spray = _to_hand(g, "Mind Bend", "p1"), _to_hand(g, "Crystal Spray", "p1")
    g.pending = PendingDecision("priority", "p1")
    for cast in (bend, spray):
        h = copy.deepcopy(g)
        assert ENG.play(h, "p1", cast, hold=True) and h.pending.type == "choose_targets"
        v = E.encode_observation(h, "p1")
        rows = _rows(v)
        marked = [i for i in range(E.T_CARD) if rows[i, E.F["casting"]]]
        assert marked == [_token_of(h, v, cast)]
        assert ENG.complete_targets(h, "p1", [isl]) and h.pending.type == "pay"
        v = E.encode_observation(h, "p1")
        rows = _rows(v)
        assert [i for i in range(E.T_CARD) if rows[i, E.F["casting"]]] == [_token_of(h, v, cast)]
        (t,) = [i for i in range(E.T_CARD) if rows[i, E.F["cast_tgt"]]]
        assert rows[t, E.F_ZONE + E.ZONE_INDEX["opp_bf"]] == 1.0
        assert rows[t, E.V.NAME_INDEX["Island"]] == 1.0


def test_mode_of_a_modal_spell_is_visible_while_paying(g):
    from fishrl.forgetful_fish import engine as ENG
    from fishrl.forgetful_fish.state import PendingDecision
    _to_bf(g, "Island", "p1")
    charm = _to_hand(g, "Vision Charm", "p1")
    g.pending = PendingDecision("priority", "p1")
    seen = []
    for mode in E.MODE_VOCAB:
        h = copy.deepcopy(g)
        assert ENG.play(h, "p1", charm, hold=True, mode=mode) and h.pending.type == "pay"
        v = E.encode_observation(h, "p1")
        row = _rows(v)[_token_of(h, v, charm)]
        assert row[E.F["casting"]] == 1.0
        seen.append(_field(row, "stk_mode", len(E.MODE_VOCAB)).copy())
        assert seen[-1][E.MODE_VOCAB.index(mode)] == 1.0
    assert not np.array_equal(seen[0], seen[1])


# ── text changes: what an until-end-of-turn change reverts to ─────────────────
def test_eot_text_change_shows_what_it_reverts_to(g):
    """Two lands that both read Plains until end of turn: one was an Island, the other
    had been made a Swamp for good. They revert to different types."""
    a, b = _to_bf(g, "Island", "p2"), _to_bf(g, "Island", "p2")
    assert add_text_change(g.objects[a], "Island", "Plains", eot=True, turn=g.turn_number)
    assert add_text_change(g.objects[b], "Island", "Swamp", eot=False, turn=g.turn_number)
    assert add_text_change(g.objects[b], "Swamp", "Plains", eot=True, turn=g.turn_number)
    assert g.objects[a].type_line == g.objects[b].type_line
    rows = _rows(E.encode_observation(g, "p1"))
    ra, rb = _name_row(rows, "Island")
    back = {tuple(_field(rows[r], "revert_tl", 5)) for r in (ra, rb)}
    island, swamp = [0.0] * 5, [0.0] * 5
    island[E.BASIC_TYPES.index("Island")] = 1.0
    swamp[E.BASIC_TYPES.index("Swamp")] = 1.0
    assert back == {tuple(island), tuple(swamp)}
    assert np.array_equal(_field(rows[ra], "basic_tl", 5), _field(rows[rb], "basic_tl", 5))


# ── combat: blockers being assigned ───────────────────────────────────────────
def test_blocker_assigned_in_a_pending_block_is_marked_blocking(g):
    from fishrl.forgetful_fish.state import PendingDecision
    atk = _to_bf(g, "Dandân", "p2")
    b1, b2 = _to_bf(g, "Dandân", "p1"), _to_bf(g, "Dandân", "p1")
    g.objects[b2].tapped = True                                   # tell the two apart
    g.active_player = "p2"
    g.current_step = "declare_blockers"
    g.combat.attackers = {atk: {"target": "p1", "blockers": []}}
    g.pending = PendingDecision("declare_blockers", "p1", {
        "attackers": [atk], "eligible": [b1, b2], "blocks_pending": {atk: [b1]}})
    v = E.encode_observation(g, "p1")
    rows = _rows(v)
    assert rows[_token_of(g, v, b1), E.F["blocking"]] == 1.0
    assert rows[_token_of(g, v, b2), E.F["blocking"]] == 0.0


# ── graveyard recency ─────────────────────────────────────────────────────────
def test_newest_graveyard_card_is_marked(g):
    a, b = _take(g, "Brainstorm"), _take(g, "Ponder")
    out = {}
    for order in ((a, b), (b, a)):
        g.graveyard[:] = list(order)
        rows = _rows(E.encode_observation(g, "p1"))
        (newest,) = [r for r in range(E.T_CARD) if rows[r, E.F["gy"]]]
        out[order] = next(n for n, k in E.V.NAME_INDEX.items() if rows[newest, k] == 1.0)
        older = [r for r in range(E.T_CARD) if 0 < rows[r, E.F["gy"] + 1] < 1.0]
        assert len(older) == 1
    assert out == {(a, b): "Ponder", (b, a): "Brainstorm"}


# ── globals ───────────────────────────────────────────────────────────────────
def _glob(v, name, width=1, actor=True):
    lay = E.ACTOR_GLOBALS if actor else E.CRITIC_GLOBALS
    o = E.TOKENS_DIM + lay[name][0]
    return v[o:o + width]


def _player(v, who, field):
    off = 0
    for name, size in E._PLAYER_FIELDS:
        if name == field:
            return _glob(v, who, E._PER_PLAYER)[off:off + size]
        off += size
    raise KeyError(field)


def test_play_or_draw_is_visible_from_the_mulligan_on(g):
    """Keep-or-mulligan is a different decision on the play and on the draw."""
    from fishrl.forgetful_fish.state import PendingDecision
    g.current_step, g.turn_number = "", 0
    g.pending = PendingDecision("mulligan", "p1")
    g.first_player = "p1"
    play = E.encode_observation(g, "p1")
    g.first_player = "p2"
    draw = E.encode_observation(g, "p1")
    assert _player(play, "me", "first")[0] == 1.0 and _player(play, "opp", "first")[0] == 0.0
    assert _player(draw, "me", "first")[0] == 0.0 and _player(draw, "opp", "first")[0] == 1.0


def test_opponent_kept_and_passed_are_visible(g):
    g.players["p2"].kept = False
    g.passed = {"p1": False, "p2": False}
    v0 = E.encode_observation(g, "p1")
    g.players["p2"].kept = True
    g.passed["p2"] = True
    v1 = E.encode_observation(g, "p1")
    assert _player(v0, "opp", "kept")[0] == 0.0 and _player(v1, "opp", "kept")[0] == 1.0
    assert _player(v0, "opp", "passed")[0] == 0.0 and _player(v1, "opp", "passed")[0] == 1.0


def test_island_and_creature_counts_are_absolute(g):
    """Zone pools give fractions and presence; the counts the game turns on (Islands,
    creatures) are handed over as numbers, and follow a text change."""
    for _ in range(3):
        _to_bf(g, "Island", "p1")
    isl = _to_bf(g, "Island", "p2")
    _to_bf(g, "Dandân", "p2")
    _to_bf(g, "Dandân", "p2")
    v = E.encode_observation(g, "p1")
    assert abs(_player(v, "me", "islands")[0] - 0.3) < 1e-6
    assert abs(_player(v, "opp", "islands")[0] - 0.1) < 1e-6
    assert abs(_player(v, "opp", "creatures")[0] - 0.2) < 1e-6
    assert _player(v, "me", "creatures")[0] == 0.0
    add_text_change(g.objects[isl], "Island", "Swamp", eot=True, turn=g.turn_number)
    assert _player(E.encode_observation(g, "p1"), "opp", "islands")[0] == 0.0


def test_accumulated_knowledge_in_the_graveyard_is_counted(g):
    v0 = E.encode_observation(g, "p1")
    g.graveyard.extend(_take(g, "Accumulated Knowledge") for _ in range(2))
    v1 = E.encode_observation(g, "p1")
    assert _glob(v0, "ak_gy")[0] == 0.0 and _glob(v1, "ak_gy")[0] == 0.5


def test_picks_left_counts_down(g):
    from fishrl.forgetful_fish.state import PendingDecision
    for name in ("Island", "Dandân", "Brainstorm"):
        _to_hand(g, name, "p1")
    hand = g.players["p1"].hand
    g.pending = PendingDecision("bottom", "p1", {"count": 2})
    two = E.encode_observation(g, "p1")
    g.pending.context["placed_a"] = [hand[0]]
    one = E.encode_observation(g, "p1")
    assert _glob(two, "picks_left")[0] == 0.25 and _glob(one, "picks_left")[0] == 0.125


def test_mine_follows_the_zone_not_the_last_controller(g):
    """The engine object's controller is whoever last played the card. In a hand it
    is stale, in the library or graveyard it means nothing: `mine` says whose zone
    the token is in, so copies of a card encode alike."""
    top = g.library[0]
    top.known_by = {"p1": True}
    in_gy = _take(g, "Brainstorm")
    g.graveyard.append(in_gy)
    held = _to_hand(g, "Island", "p1")
    theirs = _to_hand(g, "Island", "p2", known_by=["p1", "p2"])
    cards = (top.instance_id, in_gy, held, theirs)

    def encode(controller):
        for iid in cards:
            g.objects[iid].controller = controller
        return E.encode_observation(g, "p1")

    vec = encode("p1")
    for other in ("p2", None):
        assert np.array_equal(vec, encode(other))
    rows = _rows(vec)
    mine = lambda zone: {float(r[E.F["mine"]]) for r in rows                  # noqa: E731
                         if r[E.F_ZONE + E.ZONE_INDEX[zone]]}
    assert mine("own_hand") == {1.0} and mine("opp_hand") == {0.0}
    assert mine("library") == {0.0} and mine("graveyard") == {0.0}


def test_ability_on_the_stack_leaves_its_source_on_the_battlefield_token(g):
    """An opponent's attacking Dandan with its sacrifice trigger on the stack: combat
    bits and a target pointer land on the battlefield token, as they do for one's own."""
    from fishrl.forgetful_fish.state import PendingDecision
    fish = _to_bf(g, "Dandân", "p2")
    g.active_player, g.current_step = "p2", "declare_blockers"
    g.combat.attackers = {fish: {"target": "p1", "blockers": []}}
    g.stack = [StackObject("t1", kind="triggered", source_instance_id=fish, controller="p2",
                           chosen={"state_trigger": "sacrifice"})]
    zone = lambda rows, z: [r for r in rows if r[E.F_ZONE + E.ZONE_INDEX[z]]]     # noqa: E731
    for vec in (E.encode_observation(g, "p1"), E.encode_critic(g)):
        rows = _rows(vec)
        (on_bf,), (on_stack,) = zone(rows, "opp_bf"), zone(rows, "stack")
        assert _field(on_bf, "attacking")[0] == 1.0 and _field(on_stack, "attacking")[0] == 0.0
    spell = _to_hand(g, "Metamorphose", "p1")
    g.combat.attackers = {}
    g.pending = PendingDecision("choose_targets", "p1", {
        "instance_id": spell, "name": "Metamorphose", "count": 1, "legal": [fish], "chosen": []})
    vec = E.encode_observation(g, "p1")
    pick = int(vec[E.OBS_INDEX + E.INDEX_FIELDS["single"][0]])
    assert _rows(vec)[pick, E.F_ZONE + E.ZONE_INDEX["opp_bf"]] == 1.0


def test_attacker_stays_blocked_after_its_blocker_leaves(g):
    """A blocked attacker whose blocker has gone deals no damage. It must not look
    like an unblocked one."""
    fish = _to_bf(g, "Dandân", "p1")
    g.current_step = "declare_blockers"
    g.combat.attackers = {fish: {"target": "p2", "blockers": []}}

    def blocked_bit(enc):
        return [float(_field(r, "blocked")[0]) for r in _rows(enc()) if _field(r, "attacking")[0]]

    views = (lambda: E.encode_observation(g, "p1"), lambda: E.encode_observation(g, "p2"),
             lambda: E.encode_critic(g))
    assert [blocked_bit(v) for v in views] == [[0.0]] * 3
    g.combat.attackers[fish]["blocked"] = True
    assert [blocked_bit(v) for v in views] == [[1.0]] * 3
