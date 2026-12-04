"""Mana-affordability gating and the removal of the reversible 'undo' actions.

The agent may only attempt casts/activations it can actually pay for (counting
sac-for-mana like Svyelunite Temple, and excluding an ability's self-tap source like
The Surgical Bay), it is never offered CANCEL_PAY / TARGET_CANCEL, and a committed
payment can never strand (so it is always completable without a cancel)."""
import numpy as np

from fishrl.forgetful_fish import engine as E
from fishrl.forgetful_fish.state import (
    GameState, PlayerState, CardInstance, PendingDecision, PERMANENT_ABILITIES, play_card,
)
from fishrl.spaces import action_space as A
from fishrl.spaces import masking as M


def _game():
    g = GameState()
    g.players = {"p1": PlayerState(pid="p1"), "p2": PlayerState(pid="p2")}
    g.priority_player = "p1"
    return g


def _put(g, name, type_line, pid="p1", oracle_text="", tapped=False):
    iid = f"{name}#{len(g.objects)}"
    g.objects[iid] = CardInstance(instance_id=iid, name=name, type_line=type_line,
                                  oracle_text=oracle_text, controller=pid, owner=pid,
                                  tapped=tapped, entered_this_turn=False)
    g.players[pid].battlefield.append(iid)
    return iid


def _pay_pending(g, need, generic, source=None):
    g.pending = PendingDecision(type="pay", player="p1",
                                context={"need": dict(need), "generic": generic,
                                         "ops": [], "source": source})


# ── affordability counts sac-for-mana and excludes self-tapping sources ────────
def test_affordable_counts_svyelunite_sacrifice():
    g = _game()
    _put(g, "Svyelunite Temple", "Land")             # {T}:U  OR  {T},Sac:UU
    assert M._affordable(g, "p1", {}, 2)             # can make 2 via sacrifice
    assert not M._affordable(g, "p1", {}, 3)


def test_surgical_bay_ability_cost_is_colour_aware():
    """The Surgical Bay's draw is {1}{U} (one generic AND one blue), paid from OTHER
    sources since it taps/sacrifices itself. So it needs a blue pip plus one more mana
    -- two RED lands cannot pay it (no blue), contrary to a flat 'two generic'."""
    g = _game()
    bay = _put(g, "The Surgical Bay", "Land")
    colored, generic = E._parse_cost(PERMANENT_ABILITIES["The Surgical Bay"][1]["cost"])
    assert (colored, generic) == ({"U": 1}, 1)       # not ({}, 2)
    _put(g, "Island", "Basic Land - Mountain")       # {R}
    _put(g, "Island", "Basic Land - Mountain")       # {R}
    assert not M._affordable(g, "p1", colored, generic, exclude_iid=bay)   # no blue
    _put(g, "Island", "Basic Land - Island")         # {U}
    assert M._affordable(g, "p1", colored, generic, exclude_iid=bay)       # blue + generic


def test_affordable_is_colour_aware():
    """A {U} cost (e.g. cycling Lonely Sandbar, or any blue spell) can't be paid by a
    land whose basic type was changed to Mountain (taps for R) -- otherwise the agent
    commits to an unpayable cost with no cancel and the pay mask goes empty."""
    g = _game()
    _put(g, "Island", "Basic Land - Mountain")       # text-changed -> taps for {R}
    assert not M._affordable(g, "p1", {"U": 1}, 0)
    _put(g, "Island", "Basic Land - Island")
    assert M._affordable(g, "p1", {"U": 1}, 0)


def test_affordable_checks_colour_not_just_total():
    """Affordability is by colour, not total mana: {U}{U} is unpayable with one blue
    and one red source even though the total is two. (Guards every gate that routes a
    coloured cost through _affordable -- casts and cycling.)"""
    g = _game()
    _put(g, "Island", "Basic Land - Island")         # {U}
    _put(g, "Island", "Basic Land - Mountain")       # {R}
    assert not M._affordable(g, "p1", {"U": 2}, 0)   # two mana, but only one is blue
    assert M._affordable(g, "p1", {"U": 1}, 1)       # one blue + one generic -> ok


# ── the reversible 'undo' actions are never offered ───────────────────────────
def test_cancel_pay_never_offered():
    g = _game()
    _put(g, "Island", "Basic Land - Island")
    _pay_pending(g, {}, 1)
    m = M.atomic_mask(g, "p1")
    assert m[A.aid("CANCEL_PAY")] == 0
    assert m.sum() >= 1                              # ...but the payment is still completable


def test_target_cancel_never_offered():
    g = _game()
    a, b = _put(g, "Fish", "Creature"), _put(g, "Fish", "Creature", tapped=True)
    g.pending = PendingDecision(type="choose_targets", player="p1",
                                context={"legal": [a, b], "count": 1})
    m = M.atomic_mask(g, "p1")
    assert m[A.aid("TARGET_CANCEL")] == 0
    assert m[A.aid("PICK_SINGLE", 0)] == 1 and m[A.aid("PICK_SINGLE", 1)] == 1


def test_identical_targets_share_one_slot():
    """Two untapped Islands of one player are the same Mind Bend target; the other
    player's Island, a tapped one, an attacker and a permanent something on the stack
    already targets are targets of their own."""
    from fishrl.forgetful_fish.state import StackObject
    g = _game()
    i1, i2 = _put(g, "Island", "Land - Island"), _put(g, "Island", "Land - Island")
    i3 = _put(g, "Island", "Land - Island", tapped=True)
    o1 = _put(g, "Island", "Land - Island", pid="p2")
    f1, f2, f3 = (_put(g, "Fish", "Creature") for _ in range(3))
    g.combat.attackers = {f2: {"target": "p2", "blockers": []}}
    g.stack.append(StackObject(stack_id="s", kind="spell", source_instance_id="x",
                               controller="p2", targets=[{"type": "object", "id": f3}]))
    legal = [i1, i2, i3, o1, f1, f2, f3]
    g.pending = PendingDecision(type="choose_targets", player="p1",
                                context={"legal": legal, "count": 1})
    m = M.atomic_mask(g, "p1")
    offered = [legal[k] for k in range(len(legal)) if m[A.aid("PICK_SINGLE", k)]]
    assert offered == [i1, i3, o1, f1, f2, f3]


def test_a_permanent_that_entered_this_turn_is_its_older_twin():
    """The engine keeps `entered_this_turn` until the controller's next untap. It
    separates two copies only for a creature in its controller's own turn."""
    g = _game()
    g.active_player = "p1"
    lands = [_put(g, "Island", "Basic Land - Island") for _ in range(2)]
    fish = [_put(g, "Fish", "Creature") for _ in range(2)]
    theirs = [_put(g, "Fish", "Creature", pid="p2") for _ in range(2)]
    for pair in (lands, fish, theirs):
        g.objects[pair[1]].entered_this_turn = True
    _pay_pending(g, {}, 1)
    m = M.atomic_mask(g, "p1")
    assert [int(m[A.aid("TAP_LAND", i)]) for i in range(2)] == [1, 0]
    legal = lands + fish + theirs
    g.pending = PendingDecision(type="choose_targets", player="p1",
                                context={"legal": legal, "count": 1})
    m = M.atomic_mask(g, "p1")
    offered = [legal[k] for k in range(len(legal)) if m[A.aid("PICK_SINGLE", k)]]
    assert offered == [lands[0], fish[0], fish[1], theirs[0]]
    from fishrl.spaces.candidates import compound_keys
    block = PendingDecision(type="declare_blockers", player="p2", context={})
    assert len(set(compound_keys(g, block, theirs))) == 1


def test_mana_abilities_are_offered_only_inside_a_payment():
    g = _game()
    _put(g, "Svyelunite Temple", "Land")
    g.pending = PendingDecision(type="priority", player="p1")
    m = M.atomic_mask(g, "p1")
    assert not any(m[A.aid("ACTIVATE", k)] for k in range(A.ABIL_SLOTS))
    _pay_pending(g, {"U": 1}, 1)
    m = M.atomic_mask(g, "p1")
    assert any(m[A.aid("ACTIVATE", k)] for k in range(A.ABIL_SLOTS))


# ── a committed payment can never strand (no-strand pay mask) ──────────────────
def test_pay_mask_no_strand_offers_only_the_sacrifice():
    g = _game()
    _put(g, "Svyelunite Temple", "Land")             # sole source; must make UU to pay {2}
    _pay_pending(g, {}, 2)
    m = M.atomic_mask(g, "p1")
    assert m[A.aid("ACTIVATE", 1)] == 1              # the {T},Sac:UU ability (index 1)
    assert m[A.aid("ACTIVATE", 0)] == 0             # tap-for-one would strand -> suppressed
    assert m[A.aid("TAP_LAND", 0)] == 0            # land-tap-for-one would strand too
    assert m[A.aid("CANCEL_PAY")] == 0


def test_pay_mask_required_source_may_use_smaller_option():
    """Per-option completability: Svyelunite Temple + Island paying {U}{U}. The Temple
    is REQUIRED (the Island alone can't cover {U}{U}), but its tap-for-one option still
    completes the cost (its 1 + the Island's 1 = {U}{U}), so it must be offered — the
    old required->MAX rule suppressed it and forced an unnecessary sacrifice the policy
    could never learn around."""
    g = _game()
    _put(g, "Svyelunite Temple", "Land")             # slot 0: {T}:U  OR  {T},Sac:UU
    _put(g, "Island", "Basic Land - Island")         # slot 1: {U}
    _pay_pending(g, {"U": 2}, 0)
    m = M.atomic_mask(g, "p1")
    assert m[A.aid("TAP_LAND", 0)] == 1              # Temple tap-for-one: completable now
    assert m[A.aid("ACTIVATE", 0)] == 0              # its "{T}: Add {U}" is that same tap
    assert m[A.aid("ACTIVATE", 1)] == 1              # the sacrifice stays on offer too
    assert m[A.aid("TAP_LAND", 1)] == 1              # and the Island


def test_pay_mask_sole_temple_paying_uu_still_forces_sacrifice():
    """Sole-source case: Temple alone paying {U}{U}. Tap-for-one strands (no other
    source can add the second {U}), so only the sacrifice may be offered — the
    per-option rule must not be MORE permissive than the anti-stall invariant allows."""
    g = _game()
    _put(g, "Svyelunite Temple", "Land")
    _pay_pending(g, {"U": 2}, 0)
    m = M.atomic_mask(g, "p1")
    assert m[A.aid("ACTIVATE", 1)] == 1              # {T},Sac:UU completes
    assert m[A.aid("ACTIVATE", 0)] == 0              # tap-for-one would strand
    assert m[A.aid("TAP_LAND", 0)] == 0


def test_pay_mask_offers_one_of_two_identical_islands():
    """Two untapped Islands are one choice: only the lower slot is offered, and the
    other once the first is tapped."""
    g = _game()
    _put(g, "Island", "Basic Land - Island")
    second = _put(g, "Island", "Basic Land - Island")
    _pay_pending(g, {}, 2)
    m = M.atomic_mask(g, "p1")
    assert m[A.aid("TAP_LAND", 0)] == 1 and m[A.aid("TAP_LAND", 1)] == 0
    g.objects[g.players["p1"].battlefield[0]].tapped = True
    _pay_pending(g, {}, 1)
    m = M.atomic_mask(g, "p1")
    assert m[A.aid("TAP_LAND", 1)] == 1
    assert g.players["p1"].battlefield[1] == second


def test_pay_mask_keeps_lands_that_differ():
    """A text-changed Island, or a different land, stays a separate choice."""
    g = _game()
    _put(g, "Island", "Basic Land - Island")
    bent = _put(g, "Island", "Basic Land - Island")
    g.objects[bent].text_changes = [{"frm": "Swamp", "to": "Island", "eot": True, "turn": 1}]
    _put(g, "Svyelunite Temple", "Land")
    _pay_pending(g, {}, 2)
    m = M.atomic_mask(g, "p1")
    assert m[A.aid("TAP_LAND", 0)] == 1 and m[A.aid("TAP_LAND", 1)] == 1
    assert m[A.aid("TAP_LAND", 2)] == 1


# ── affordability counts only ADDRESSABLE mana (the {U}-spell strand) ──────────
def test_unaddressable_u_source_past_slot_cap_does_not_count():
    """A {U} source sitting past the action space's battlefield-slot cap (A.BF) has no
    TAP_LAND id, so the pay mask can't emit it. Affordability must NOT count it -- else
    a {U} spell is offered at priority and then strands with an empty pay mask (the bug
    seen ~31x in the 6h run). With the only blue source at slot 20, the cast is simply
    not offered."""
    g = _game()
    for _ in range(A.BF):                            # 20 addressable non-blue lands ({R})
        _put(g, "Island", "Basic Land - Mountain")
    u_iid = _put(g, "Island", "Basic Land - Island")  # the ONLY {U}, at slot 20 (>= A.BF)
    assert g.players["p1"].battlefield.index(u_iid) >= A.BF
    assert not M._affordable(g, "p1", {"U": 1}, 0)   # unaddressable blue doesn't count
    # and the pay mask for a committed {U} is empty -- which is why it must not be offered
    _pay_pending(g, {"U": 1}, 0)
    assert int(M.atomic_mask(g, "p1").sum()) == 0


def test_affordable_implies_nonempty_pay_mask():
    """The invariant that kills the strand: if a coloured cost is deemed affordable, the
    pay mask for that exact cost is non-empty (the committed payment is completable).
    Checked across a U source within the cap and a sac-for-UU source."""
    for setup, need, generic in [
        (lambda g: _put(g, "Island", "Basic Land - Island"), {"U": 1}, 0),       # in-cap blue
        (lambda g: _put(g, "Svyelunite Temple", "Land"), {}, 2),                  # sac -> UU
    ]:
        g = _game()
        setup(g)
        assert M._affordable(g, "p1", need, generic)
        _pay_pending(g, need, generic)
        assert int(M.atomic_mask(g, "p1").sum()) >= 1


# ── floating mana empties when the phase moves (CR 500.4) ──────────────────────
def test_floating_mana_empties_on_step_advance():
    g = _game()
    g.current_step = "main1"
    g.players["p1"].mana_pool = {"U": 2}
    E._advance_step(g)
    assert g.players["p1"].mana_pool == {}


def _obj(g, name, type_line="Instant", pid="p1"):
    iid = f"{name}#{len(g.objects)}"
    g.objects[iid] = CardInstance(instance_id=iid, name=name, type_line=type_line,
                                  controller=pid, owner=pid, entered_this_turn=False)
    return iid


def test_search_library_offers_one_slot_per_hidden_name():
    """Mystical Tutor over 3 Memory Lapse + 1 Day's Undoing: one slot per name, else
    Memory Lapse gets 3x the probability of an equal logit. The library is shuffled
    when the search ends, so a copy the searcher had seen before is no different."""
    g = _game()
    ids = [_obj(g, "Memory Lapse") for _ in range(3)] + [_obj(g, "Day's Undoing")]
    g.pending = PendingDecision(type="search_library", player="p1",
                                context={"eligible": list(ids)})
    items = M.single_list(g, g.pending)
    m = M.atomic_mask(g, "p1")
    offered = [items[k] for k in range(len(items)) if m[A.aid("PICK_SINGLE", k)]]
    assert sorted(g.objects[i].name for i in offered) == ["Day's Undoing", "Memory Lapse"]
    g.objects[ids[2]].known_by = ["p1"]
    m = M.atomic_mask(g, "p1")
    assert sum(int(m[A.aid("PICK_SINGLE", k)]) for k in range(len(items))) == 2


def test_identical_hand_cards_are_one_play():
    """Three Islands in hand are one land drop, whichever the opponent has seen: the
    engine credits a play to the seen copy, so every choice leaves the same knowledge
    behind. The token still shows which copy the opponent knows."""
    import copy
    from fishrl.obs.encoder import CARD_F, F, T_CARD, encode_observation
    g = _game()
    g.active_player = "p1"
    g.current_step = "main1"
    g.pending = PendingDecision(type="priority", player="p1", context={})
    ids = [_obj(g, "Island", "Basic Land - Island") for _ in range(3)]
    g.players["p1"].hand.extend(ids)
    g.objects[ids[1]].known_by = ["p1"]
    g.objects[ids[2]].known_by = ["p1", "p2"]
    m = M.atomic_mask(g, "p1")
    assert [int(m[A.aid("PLAY_HAND", i)]) for i in range(3)] == [1, 0, 0]
    rows = encode_observation(g, "p1")[:T_CARD * CARD_F].reshape(T_CARD, CARD_F)
    assert rows[:3, F["opp_knows"]].tolist() == [0.0, 0.0, 1.0]

    def seen_after_playing(k):
        h = copy.deepcopy(g)
        assert play_card(h, "p1", ids[k])
        return sorted("p2" in h.objects[i].known_by for i in h.players["p1"].hand)

    assert seen_after_playing(0) == seen_after_playing(2) == [False, False]


def test_put_from_hand_keys_on_what_the_opponent_knows():
    g = _game()
    ids = [_obj(g, "Island", "Basic Land - Island") for _ in range(3)]
    g.players["p1"].hand.extend(ids)
    g.objects[ids[1]].known_by = ["p1"]
    g.objects[ids[2]].known_by = ["p1", "p2"]
    g.pending = PendingDecision(type="put_from_hand", player="p1",
                                context={"eligible": list(ids)})
    items = M.single_list(g, g.pending)
    m = M.atomic_mask(g, "p1")
    assert [int(m[A.aid("PICK_SINGLE", k)]) for k in range(len(items))] == [1, 0, 1]


def test_discard_offers_one_of_identical_hand_cards():
    from fishrl.spaces.compound import CompoundBuilder
    g = _game()
    ids = [_obj(g, "Island", "Basic Land - Island") for _ in range(2)] + [_obj(g, "Ponder")]
    g.players["p1"].hand.extend(ids)
    b = CompoundBuilder(g, "p1", "discard", {"count": 2})
    m = b.mask()
    assert [int(m[A.aid("PICK_A", i)]) for i in range(3)] == [1, 0, 0]   # Ponder comes second
    b.order.append(ids[0])                       # first Island discarded
    m = b.mask()
    assert [int(m[A.aid("PICK_A", i)]) for i in range(3)] == [0, 1, 1]


def _opposing_spell_targeting(g, iid):
    from fishrl.forgetful_fish.state import StackObject
    spell = _obj(g, "Metamorphose", pid="p2")
    g.stack = [StackObject("s1", kind="spell", source_instance_id=spell, controller="p2",
                           targets=[{"type": "object", "id": iid}])]
    g.pending = PendingDecision(type="priority", player="p1")


def test_targeted_permanent_is_not_merged_with_its_twin():
    """Two Surgical Bays, the second targeted by an opposing spell: activating the
    targeted one (drawing before it is removed) is its own action."""
    g = _game()
    _put(g, "The Surgical Bay", "Land")
    bay = _put(g, "The Surgical Bay", "Land")
    for _ in range(2):
        _put(g, "Island", "Basic Land - Island")
    g.pending = PendingDecision(type="priority", player="p1")
    draw = lambda slot: int(M.atomic_mask(g, "p1")[A.aid("ACTIVATE", slot * A.ABIL_SLOTS + 1)])  # noqa: E731
    assert [draw(0), draw(1)] == [1, 0]
    _opposing_spell_targeting(g, bay)
    assert [draw(0), draw(1)] == [1, 1]


def test_two_targeted_twins_are_two_choices():
    """Two Islands, each the target of a different opposing spell: tapping one in
    response is not tapping the other."""
    g = _game()
    a = _put(g, "Island", "Basic Land - Island")
    b = _put(g, "Island", "Basic Land - Island")
    _opposing_spell_targeting(g, a)
    first = g.stack
    _opposing_spell_targeting(g, b)
    g.stack[0].stack_id = "s2"
    g.stack = first + g.stack
    g.players["p1"].hand.append(_obj(g, "Day's Undoing", "Sorcery"))
    m = M.atomic_mask(g, "p1")
    assert [int(m[A.aid("TAP_LAND", i)]) for i in range(2)] == [1, 1]


def test_targeted_mana_source_may_be_used_at_priority():
    """Svyelunite Temple targeted by an opposing spell: sacrificing it leaves the spell
    without a target, and tapping it floats its mana, which is offered to a seat with
    something to spend mana on. An untargeted source stays a payment-only action."""
    g = _game()
    temple = _put(g, "Svyelunite Temple", "Land")
    _put(g, "Island", "Basic Land - Island")
    _opposing_spell_targeting(g, temple)
    legal = lambda: sorted(A.decode(int(a)) for a in np.flatnonzero(M.atomic_mask(g, "p1")))  # noqa: E731
    assert legal() == [("ACTIVATE", 1), ("PASS", 0)]
    g.players["p1"].hand.append(_obj(g, "Island", "Basic Land - Island"))
    assert legal() == [("ACTIVATE", 1), ("PASS", 0)]
    g.players["p1"].hand.append(_obj(g, "Day's Undoing", "Sorcery"))   # castable once the stack clears
    assert legal() == [("ACTIVATE", 1), ("PASS", 0), ("TAP_LAND", 0)]
    from fishrl.env.apply import apply_atomic
    assert apply_atomic(g, "p1", A.aid("ACTIVATE", 1))
    assert g.players["p1"].mana_pool.get("U") == 2 and temple in g.graveyard
    assert g.pending.type == "priority" and g.pending.player == "p1"


def test_identical_triggers_are_ordered_once():
    g = _game()
    fish = [_put(g, "Dandân", "Creature - Fish") for _ in range(2)]
    other = _put(g, "Halimar Depths", "Land")
    trig = lambda k, src, text: {"stack_id": f"t{k}", "source": src, "text": text,     # noqa: E731
                                 "needs_target": False}
    g.pending = PendingDecision(type="order_triggers", player="p1", context={"triggers": [
        trig(0, fish[0], "sacrifice"), trig(1, fish[1], "sacrifice"), trig(2, other, "look")]})
    m = M.atomic_mask(g, "p1")
    assert [int(m[A.aid("PICK_SINGLE", k)]) for k in range(3)] == [1, 0, 1]


def test_typed_lands_may_float_under_an_opposing_land_mode_vision_charm():
    """An opposing Vision Charm in its land mode targets nothing but may retype every
    Island: floating their blue in response is offered (one of two identical Islands),
    an untyped land is not, and the mill mode offers nothing."""
    from fishrl.forgetful_fish.state import StackObject
    g = _game()
    _put(g, "Island", "Basic Land - Island")
    _put(g, "Island", "Basic Land - Island")
    _put(g, "Svyelunite Temple", "Land")
    g.players["p1"].hand.append(_obj(g, "Memory Lapse"))            # something to spend on
    charm = _obj(g, "Vision Charm", pid="p2")
    g.objects[charm].chosen = {"mode": "land"}
    g.stack = [StackObject("s1", kind="spell", source_instance_id=charm, controller="p2")]
    g.pending = PendingDecision(type="priority", player="p1")
    legal = lambda: {A.decode(int(a)) for a in np.flatnonzero(M.atomic_mask(g, "p1"))}  # noqa: E731
    assert ("TAP_LAND", 0) in legal()
    assert ("TAP_LAND", 1) not in legal() and ("TAP_LAND", 2) not in legal()
    g.objects[charm].chosen = {"mode": "mill"}
    assert not {a for a in legal() if a[0] == "TAP_LAND"}


def test_paying_with_the_land_the_spell_targets_is_its_own_choice():
    """Crystal Spray on your own Island: tapping that Island to pay (before it stops
    making blue) differs from tapping its untargeted twin, so both are offered."""
    g = _game()
    _put(g, "Island", "Basic Land - Island")
    target = _put(g, "Island", "Basic Land - Island")
    _pay_pending(g, {"U": 1}, 0)
    m = M.atomic_mask(g, "p1")
    assert m[A.aid("TAP_LAND", 0)] == 1 and m[A.aid("TAP_LAND", 1)] == 0
    g.pending.context["targets"] = [{"type": "object", "id": target}]
    m = M.atomic_mask(g, "p1")
    assert m[A.aid("TAP_LAND", 0)] == 1 and m[A.aid("TAP_LAND", 1)] == 1


def test_fourteenth_hand_card_is_playable():
    """Hands reach 14 in heuristic games (Day's Undoing, then draw spells): every slot
    up to A.HAND is addressable, so the newest card can still be played."""
    g = _game()
    g.active_player = "p1"
    g.current_step = "main1"
    g.pending = PendingDecision(type="priority", player="p1", context={})
    g.players["p1"].hand.extend(_obj(g, "Memory Lapse") for _ in range(13))
    g.players["p1"].hand.append(_obj(g, "Island", "Basic Land - Island"))
    assert A.HAND >= 14
    assert M.atomic_mask(g, "p1")[A.aid("PLAY_HAND", 13)] == 1
