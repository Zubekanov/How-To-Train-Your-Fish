"""Per-name card accounting from a seat's point of view.

Two vectors feed the actor's globals:

  * :func:`bookkeeper` -- the analytic opponent-hand belief: per-name EXPECTED
    counts of the opponent's hand, computed purely from what the viewer can see.
  * the ``remaining`` vector it is built from -- per-name copies the viewer cannot
    see (library + unknown opponent hand). A ReLU net cannot recover counts from
    the entity pools (masked mean/max give fractions and presence, never absolute
    counts), so they are handed over directly.

The critic sees both hands, so it gets :func:`library_counts` (exact) instead.
"""
from __future__ import annotations

import numpy as np

from fishrl.obs import vocab as V


def _name_idx_of(g) -> dict:
    """Per-game iid -> vocab name-index cache (lazy; -2 marks no-index/missing).
    A card's NAME never changes (text changes rewrite type/oracle text only), so the
    mapping is stable for the instance's lifetime. Plain attribute, not serialized."""
    ni = getattr(g, "_bk_nameidx", None)
    if ni is None:
        ni = {}
        g._bk_nameidx = ni
    return ni


def name_counts_into(g, iids, out: np.ndarray) -> None:
    """Add 1 to out[name_index] for every instance id in `iids`."""
    ni = _name_idx_of(g)
    obj = g.objects
    for iid in iids:
        idx = ni.get(iid, -1)
        if idx == -1:                       # not cached yet (-2 caches a definite miss)
            o = obj.get(iid)
            idx = -2 if o is None else V.NAME_INDEX.get(o.name, -2)
            ni[iid] = idx
        if idx >= 0:
            out[idx] += 1.0


def _deck_copies(g) -> np.ndarray:
    copies = getattr(g, "_bk_copies", None)
    if copies is None:                      # per-game cache; plain attr, not serialized
        copies = np.zeros(V.N_NAMES, dtype=np.float32)
        for o in g.objects.values():
            idx = V.NAME_INDEX.get(o.name)
            if idx is not None:
                copies[idx] += 1.0
        g._bk_copies = copies
    return copies


def bookkeeper(g, viewer: str) -> tuple[np.ndarray, np.ndarray]:
    """(belief, remaining) for `viewer`.

    belief = known + (handn - known_total) * remaining / remaining_total, per name, where
      * known      = opponent hand cards the viewer has been shown (known_by),
      * remaining  = deck copies - visible - known, with visible = every card whose
                     identity the viewer can see AND that cannot be in the opponent's
                     hand (own hand, both battlefields, graveyard, exile, stack
                     sources, library slots the viewer knows (exactly, or within a run), a spell paused
                     mid-resolution, Fact or Fiction's revealed cards), each card once,
      * handn      = the opponent's public hand size.
    remaining is non-negative by construction. If the viewer accounts for every unseen
    card (remaining_total == 0) the proportional term is zero and belief == known."""
    opp = "p2" if viewer == "p1" else "p1"
    copies = _deck_copies(g)
    known = np.zeros(V.N_NAMES, dtype=np.float32)
    visible = np.zeros(V.N_NAMES, dtype=np.float32)
    obj = g.objects
    for iid in g.players[opp].hand:
        o = obj.get(iid)
        if o is not None and viewer in (o.known_by or []):
            idx = V.NAME_INDEX.get(o.name)
            if idx is not None:
                known[idx] += 1.0
    # Instance ids, as a set: a card is counted once however many places name it.
    seen = set(g.players[viewer].hand)
    for pid in ("p1", "p2"):
        seen.update(g.players[pid].battlefield)
    seen.update(g.graveyard)
    seen.update(g.exile)
    seen.update(s.source_instance_id for s in g.stack)
    seen.update(s.instance_id for s in g.library
                if s.known_by.get(viewer) or s.loose_by.get(viewer))
    ctx = (g.pending.context or {}) if g.pending is not None else {}
    if ctx.get("resolving"):
        # A spell paused mid-resolution is off the stack and not yet in the graveyard.
        seen.add(ctx["resolving"])
    # Fact or Fiction's revealed cards are set aside face up, out of the library.
    for key in ("revealed", "pile1_ids", "pile2_ids"):
        seen.update(ctx.get(key, ()))
    name_counts_into(g, seen, visible)
    fill = len(g.players[opp].hand) - float(known.sum())
    remaining = np.maximum(copies - visible - known, 0.0)
    rtot = float(remaining.sum())
    if fill <= 0.0 or rtot <= 0.0:
        belief = known
    else:
        belief = (known + fill * remaining / rtot).astype(np.float32)
    return belief, remaining


def library_counts(g) -> np.ndarray:
    """Per-name count of cards in the shared library (exact)."""
    out = np.zeros(V.N_NAMES, dtype=np.float32)
    name_counts_into(g, (s.instance_id for s in g.library), out)
    return out


def opponent_hand_counts(g, viewer: str) -> np.ndarray:
    """Per-name count of the opponent's hand (ground truth; tests and probes only)."""
    opp = "p2" if viewer == "p1" else "p1"
    out = np.zeros(V.N_NAMES, dtype=np.float32)
    name_counts_into(g, g.players[opp].hand, out)
    return out
