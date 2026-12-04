"""Guided text-change masking (Config.text_change_mode, passed to
fishrl.spaces.masking.atomic_mask).

The choose_text_change block collapses to one action per distinguishable outcome
in "guided" mode: for the type written on what the spell changes, every replacement
that means something on the table (Island, and any type written on a permanent or a
spell) plus one of the types that mean nothing, and a NO-OP = a from-type written on
none of the changed objects (provably inert). "auto" drops the NO-OP. "full" must
stay byte-identical to the legacy mask, and guided may only ever SHRINK the legal
set.
"""
from __future__ import annotations

import copy

from fishrl.forgetful_fish import engine as E
from fishrl.forgetful_fish.cards import load_decklist
from fishrl.forgetful_fish.state import add_text_change
from fishrl.spaces import action_space as A
from fishrl.spaces import masking


def _game_with_pending_text_change():
    """A real game paused on choose_text_change for p1, targeting an Island that
    p2 controls (the canonical Mind-Bend removal shape)."""
    g = E.new_multiplayer_game(load_decklist(), p1_name="p1", p2_name="p2", seed=5)
    E.choose_play_order(g, g.pending.player, "first")
    guard = 0
    while g.pending is not None and g.pending.type == "mulligan" and guard < 8:
        guard += 1
        E.mulligan_decision(g, g.pending.player, "keep")
    # move an Island from the library onto p2's battlefield
    slot = next(s for s in g.library if g.objects[s.instance_id].name == "Island")
    g.library.remove(slot)
    isl = slot.instance_id
    g.objects[isl].controller = "p2"
    g.players["p2"].battlefield.append(isl)
    # a source card for the text change (any instant in p1's hand works as the prop)
    src = g.players["p1"].hand[0]
    if "tc_test_noop" not in E._AFTER_TEXT_CHANGE:
        E.register_after_text_change("tc_test_noop")(lambda g, p, frm, to, ctx: None)
    assert E.start_text_change(g, "p1", src, then="tc_test_noop", change_targets=[isl])
    assert g.pending is not None and g.pending.type == "choose_text_change"
    return g


def _tc_ids(mask) -> set:
    off, size = A.block("TEXT_CHANGE")
    return {i for i in range(size) if mask[off + i]}


def test_full_mode_is_the_legacy_25_minus_diagonal():
    g = _game_with_pending_text_change()
    ids = _tc_ids(masking.atomic_mask(g, "p1", "full"))
    assert len(ids) == 20                       # 5x5 minus the no-op diagonal
    for li in ids:
        frm, to = A.text_change_pair(li)
        assert frm != to


def test_guided_mode_is_effect_plus_noop_and_a_subset_of_full():
    g = _game_with_pending_text_change()
    full = _tc_ids(masking.atomic_mask(g, "p1", "full"))
    ids = _tc_ids(masking.atomic_mask(g, "p1", "guided"))
    assert ids <= full and len(ids) == 2
    pairs = {A.text_change_pair(li) for li in ids}
    # EFFECT: Island (written on the target) -> Plains (first type absent from
    # p2's permanents, which are Island-only)
    assert ("Island", "Plains") in pairs
    # NO-OP: a from-type written on none of the targets
    noop = next(p for p in pairs if p != ("Island", "Plains"))
    assert noop[0] != "Island"
    # both survive the engine's own validation lists
    ctx = g.pending.context
    for frm, to in pairs:
        assert frm in ctx["from_types"] and to in ctx["to_types"]


def test_auto_mode_is_effect_only():
    g = _game_with_pending_text_change()
    ids = _tc_ids(masking.atomic_mask(g, "p1", "auto"))
    assert len(ids) == 1
    assert A.text_change_pair(next(iter(ids))) == ("Island", "Plains")


def test_guided_offers_one_inert_pair_when_nothing_can_change():
    g = _game_with_pending_text_change()
    g.pending.context["change_targets"] = []    # e.g. the target left the battlefield
    for mode in ("guided", "auto"):
        ids = _tc_ids(masking.atomic_mask(g, "p1", mode))
        assert len(ids) == 1
        frm, to = A.text_change_pair(next(iter(ids)))
        assert E.complete_text_change(copy.deepcopy(g), "p1", frm, to)


def test_guided_offers_the_rescue_of_a_changed_land():
    """A land already turned into a Swamp: turning it back into an Island is its own
    outcome and must be on offer, next to one of the types that mean nothing."""
    g = _game_with_pending_text_change()
    isl = g.pending.context["change_targets"][0]
    add_text_change(g.objects[isl], "Island", "Swamp", eot=False, turn=g.turn_number)
    pairs = {A.text_change_pair(li) for li in _tc_ids(masking.atomic_mask(g, "p1", "auto"))}
    assert pairs == {("Swamp", "Island"), ("Swamp", "Plains")}


def test_guided_keeps_types_the_table_carries_apart():
    """A type written on another permanent is live: changing the target into it is a
    different outcome from changing it into a type nobody has."""
    g = _game_with_pending_text_change()
    other = next(s for s in g.library if g.objects[s.instance_id].name == "Island")
    g.library.remove(other)
    o = g.objects[other.instance_id]
    o.controller = "p1"
    g.players["p1"].battlefield.append(o.instance_id)
    add_text_change(o, "Island", "Mountain", eot=False, turn=g.turn_number)
    pairs = {A.text_change_pair(li) for li in _tc_ids(masking.atomic_mask(g, "p1", "auto"))}
    assert pairs == {("Island", "Plains"), ("Island", "Mountain")}


def test_guided_vision_charm_land_mode_changes_the_lands_on_the_table():
    """Vision Charm's land mode names no target: it rewrites every land. The guided
    mask reads the types the lands carry instead of falling back to all 20 pairs."""
    g = _game_with_pending_text_change()
    ctx = g.pending.context
    ctx["change_targets"] = []
    ctx["then"] = "vision_land"
    ids = _tc_ids(masking.atomic_mask(g, "p1", "guided"))
    pairs = {A.text_change_pair(li) for li in ids}
    assert ("Island", "Plains") in pairs and len(pairs) == 2
    assert all(frm != "Island" for frm, _to in pairs - {("Island", "Plains")})


def test_guided_effect_is_accepted_by_the_engine():
    g = _game_with_pending_text_change()
    ids = _tc_ids(masking.atomic_mask(g, "p1", "guided"))
    li = next(i for i in ids if A.text_change_pair(i) == ("Island", "Plains"))
    frm, to = A.text_change_pair(li)
    assert E.complete_text_change(g, "p1", frm, to)   # the mask contract holds
    assert g.pending is None or g.pending.type != "choose_text_change"


def test_vision_charm_may_name_the_sphere():
    """Vision Charm's first choice is any land type. With The Surgical Bay on the
    table, Sphere -> Island is an effect of its own: the Bay becomes an Island until
    end of turn (a Dandan may then attack its controller). A spell limited to basic
    types is never offered it."""
    from fishrl.env.apply import apply_atomic
    from fishrl.forgetful_fish.state import LAND_TYPES
    g = _game_with_pending_text_change()
    assert not any(frm == "Sphere" for frm, _to in
                   map(A.text_change_pair, _tc_ids(masking.atomic_mask(g, "p1", "full"))))
    slot = next(s for s in g.library if g.objects[s.instance_id].name == "The Surgical Bay")
    g.library.remove(slot)
    bay = slot.instance_id
    g.objects[bay].controller = "p2"
    g.players["p2"].battlefield.append(bay)
    src = g.pending.context["resolving"]
    g.pending = None
    assert E.start_text_change(g, "p1", src, then="vision_land", change_targets=[],
                               from_types=LAND_TYPES)
    full = {A.text_change_pair(li) for li in _tc_ids(masking.atomic_mask(g, "p1", "full"))}
    assert len(full) == 25 and {("Sphere", b) for b in A.BASICS} <= full
    guided = {A.text_change_pair(li) for li in _tc_ids(masking.atomic_mask(g, "p1", "guided"))}
    assert ("Sphere", "Island") in guided and ("Island", "Plains") in guided
    assert guided <= full
    assert "Island" not in g.objects[bay].type_line
    assert apply_atomic(g, "p1", masking._pair("Sphere", "Island"))
    assert "Island" in g.objects[bay].type_line and "Sphere" not in g.objects[bay].type_line
