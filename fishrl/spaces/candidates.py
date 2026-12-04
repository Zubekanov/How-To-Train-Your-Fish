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
