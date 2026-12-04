"""Candidate lists: what each slot-indexed pick action refers to.

``PICK_SINGLE[k]``, ``PICK_A[k]`` and ``PICK_B[k]`` are ordinal: index k names the
k-th entry of a list derived from the current pending decision. Four consumers
must agree on those lists exactly -- the legality mask, the action applier, the
compound builder and the observation encoder (whose pointer block tells the
model which card token index k resolves to). They all read them from here, so
the contract cannot drift.

Items are instance ids, except ``name_card`` (card-name strings) and
``order_triggers`` (the engine's trigger dicts). ``search_library`` and
``choose_graveyard`` eligibles are name-sorted (ties keep engine order): engine
order is library/graveyard order, which the observation does not show, so a
name order gives every index a stable meaning.
"""
from __future__ import annotations

SINGLE_TYPES = ("choose_targets", "choose_graveyard", "search_library", "put_from_hand",
                "name_card", "order_triggers")
COMPOUND_TYPES = ("scry", "reorder", "putback", "bottom", "discard",
                  "declare_attackers", "declare_blockers", "fof_split")


def card_key(o, own_turn: bool = False) -> tuple:
    """What makes two cards interchangeable as the object of an action: the same
    effective text and text-change history (a change reverts differently), and the
    same per-object state. Having entered this turn tells two copies apart only for a
    creature in its controller's turn (`own_turn`), where it decides whether the
    creature can attack; the engine keeps the flag on every permanent until its
    controller's next untap."""
    cnt = o.counters
    sick = own_turn and bool(o.entered_this_turn) and "Creature" in (o.type_line or "")
    return (o.name, o.type_line, o.oracle_text, o.mana_cost, repr(o.text_changes),
            o.power, o.toughness, o.damage_marked, sum(cnt.values()) if cnt else 0,
            bool(o.tapped), sick, bool(o.phased_out))


def hand_key(o, owner: str) -> tuple:
    """card_key for a hand card, plus whether the owner's opponent knows its identity:
    playing the copy the opponent has seen reveals less (the token carries the same
    bit, so the policy can tell the two apart)."""
    opp = "p2" if owner == "p1" else "p1"
    return card_key(o) + (opp in (o.known_by or ()),)


def stack_targets(g) -> set:
    """Ids of everything an object on the stack targets."""
    return {t.get("id") for so in g.stack for t in (so.targets or ())}


def target_key(g, iid) -> tuple:
    """Interchangeability key for a spell target: two permanents are the same target
    when one player controls both, they are identical cards (card_key), and neither
    is in combat or already the target of something on the stack. Anything else (a
    spell on the stack, a creature in combat) is its own target."""
    for pid, p in g.players.items():
        if iid in p.battlefield:
            break
    else:
        return ("iid", iid)
    atk = g.combat.attackers or {}
    if iid in atk or any(iid in info.get("blockers", ()) for info in atk.values()):
        return ("iid", iid)
    if iid in stack_targets(g):
        return ("iid", iid)
    return (pid,) + card_key(g.objects[iid], pid == g.active_player)


def single_keys(g, pend, items: list) -> list | None:
    """Interchangeability keys for a single-pick list (None: every item distinct).

    Searched library cards are interchangeable per card: the library is shuffled
    once the search ends, so which copy is taken changes nothing."""
    t = pend.type
    obj = g.objects
    if t == "choose_targets":
        return [target_key(g, iid) for iid in items]
    if t in ("search_library", "choose_graveyard"):
        return [card_key(obj[iid]) for iid in items]
    if t == "put_from_hand":
        return [hand_key(obj[iid], pend.player) for iid in items]
    if t == "order_triggers":             # the same trigger from identical cards
        return [(tr.get("text"), bool(tr.get("needs_target")))
                + (card_key(obj[tr["source"]]) if tr.get("source") in obj
                   else ("id", tr.get("stack_id")))
                for tr in items]
    return None


def compound_keys(g, pend, items: list) -> list | None:
    """Interchangeability keys for a compound decision's PICK_A list (None: distinct;
    an item with no object stays distinct)."""
    if g is None:
        return None
    obj = g.objects
    if pend.type in ("putback", "bottom", "discard"):
        key = lambda o: hand_key(o, pend.player)          # noqa: E731
    elif pend.type in ("scry", "reorder", "fof_split", "declare_attackers",
                       "declare_blockers"):
        key = card_key
    else:
        return None
    return [key(obj[iid]) if iid in obj else ("iid", iid) for iid in items]


def _name_sorted(g, items: list) -> list:
    obj = g.objects
    order = sorted(range(len(items)),
                   key=lambda k: ((obj[items[k]].name if items[k] in obj else "~"), k))
    return [items[k] for k in order]


def single_list(g, pend) -> list:
    """The ordered list ``PICK_SINGLE[k]`` resolves against ([] if none)."""
    if pend is None:
        return []
    t = pend.type
    ctx = pend.context or {}
    if t == "choose_targets":
        return list(ctx.get("legal", []))
    if t in ("choose_graveyard", "search_library"):
        return _name_sorted(g, list(ctx.get("eligible", [])))
    if t == "put_from_hand":
        return list(ctx.get("eligible", []))
    if t == "name_card":
        return list(ctx.get("names", []))
    if t == "order_triggers":
        return list(ctx.get("triggers", []))
    return []


def compound_lists(g, pend) -> tuple[list, list]:
    """(PICK_A items, PICK_B items) for a compound decision ([], [] if none).

    PICK_A and PICK_B address the same list everywhere except declare_blockers,
    where PICK_A picks a blocker and PICK_B selects the attacker it is assigned to."""
    if pend is None:
        return [], []
    t = pend.type
    ctx = pend.context or {}
    if t in ("scry", "reorder"):
        items = [c["instance_id"] for c in ctx.get("cards", [])]
    elif t in ("putback", "bottom", "discard"):
        items = list(g.players[pend.player].hand)
    elif t == "declare_attackers":
        return list(ctx.get("eligible", [])), []
    elif t == "declare_blockers":
        return list(ctx.get("eligible", [])), list(ctx.get("attackers", []))
    elif t == "fof_split":
        items = list(ctx.get("revealed", []))
    else:
        return [], []
    return items, items
