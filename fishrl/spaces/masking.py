"""Legality masks for atomic (non-compound) decisions.

Every unmasked action is guaranteed to be accepted by the engine when applied —
the mask is the contract that lets the policy emit a single discrete id without
the env ever issuing an illegal engine call. Compound decisions are masked by the
builder (see :mod:`fishrl.spaces.compound`); this module covers everything else.

Two human-only "undo" affordances are deliberately withheld from the agent, so it
cannot stall indefinitely by oscillating in and out of a commitment (each such
oscillation is a counted decision with zero game progress):

  * ``CANCEL_PAY`` — aborting a half-made payment. Instead, casts/activations are
    only offered when the player can actually pay (see ``_affordable``), and the
    pay mask never offers a tap that would strand the payment, so once committed
    the cost is always completable.
  * ``TARGET_CANCEL`` — aborting target selection (targets are chosen before
    paying, so cancelling would hand the card back for free). ``choose_targets``
    is always mandatory-count, so the agent simply picks.

Mana is made inside a payment, where the pay mask offers every source a cost can
use. At priority the exception is a source an opposing spell or ability is about to
change (`_mana_from_targeted`): one it targets, or a typed land under an opposing
land-mode Vision Charm. Floating its mana, or sacrificing it, answers the spell.

Priority/pay legality is read from :func:`state.current_view` (which already
refines play/cycle/ability timing for the viewer); decision legality is read from
``g.pending.context`` (whose id lists are legal by construction).
"""
from __future__ import annotations

import re

import numpy as np

from fishrl.forgetful_fish import engine as E
from fishrl.forgetful_fish.state import (
    CYCLING, PERMANENT_ABILITIES, MODAL_SPELLS, _available_mana, _can_play_now,
    _is_land, change_relevant, current_view, land_mana_color,
)
from fishrl.spaces import action_space as A
from fishrl.spaces.candidates import (card_key, hand_key, single_keys, single_list,
                                      stack_targets)

# ── memoized text-pure engine helpers ────────────────────────────────────────────
# `land_mana_color` (regex over type_line/oracle_text) and `_is_land` (str.lower +
# substring) are pure functions of a card's EFFECTIVE text -- which text-change
# effects rewrite, so the cache keys on the strings themselves, never the instance.
# `_mana_options` runs them per untapped permanent per affordability probe, which
# made module-level `re.search` a measurable slice of collection. fishrl-side only:
# the vendored engine keeps calling its own copies.
_LAND_COLOR_CACHE: dict = {}
_IS_LAND_CACHE: dict = {}


def _land_color(o) -> str:
    key = (o.type_line, o.oracle_text)
    c = _LAND_COLOR_CACHE.get(key)
    if c is None:
        c = land_mana_color(o)
        _LAND_COLOR_CACHE[key] = c
    return c


def _is_land_tl(tl) -> bool:
    v = _IS_LAND_CACHE.get(tl)
    if v is None:
        v = _is_land(tl)
        _IS_LAND_CACHE[tl] = v
    return v

# ── choose_text_change action-space treatment ────────────────────────────────────
# "full"   -- every from->to pair the spell allows (minus the no-op diagonal).
# "guided" -- one action per distinguishable outcome: for each type actually written
#             on what the spell changes, every replacement type that means something
#             on the table (Island, and any type written on a permanent or a spell)
#             plus ONE of the types that mean nothing anywhere (they are
#             interchangeable), and one provably-inert pair (decline). Covers
#             severing a link (Island -> a type nobody controls), restoring one
#             (Swamp -> Island) and matching a type the table already carries.
# "auto"   -- "guided" without the decline.
# Guided masking only ever SHRINKS the legal set to one representative per outcome;
# on a state it cannot analyse it falls back to the full mask. The mode is an
# argument (the env owns it), not process state.
TEXT_CHANGE_MODES = ("full", "guided", "auto")
_BASIC_WORD = {b: re.compile(rf"\b{b}s?\b") for b in A.BASICS}


def atomic_mask(g, viewer: str, text_change_mode: str = "guided") -> np.ndarray:
    """Length-N 0/1 legality mask for the current atomic pending decision."""
    m = np.zeros(A.N, dtype=np.int8)
    pend = g.pending
    if pend is None:
        return m
    t = pend.type
    ctx = pend.context or {}

    if t == "priority":
        _priority_mask(g, viewer, m)
        _mana_from_targeted(g, viewer, m)
        _dedupe_equivalent(g, viewer, m)
    elif t == "pay":
        _pay_mask(g, viewer, ctx, m)
        _dedupe_equivalent(g, viewer, m)
    elif t == "choose_play_order":
        m[A.aid("PLAY_ORDER", 0)] = 1
        m[A.aid("PLAY_ORDER", 1)] = 1
    elif t == "mulligan":
        m[A.aid("MULLIGAN", 0)] = 1
        m[A.aid("MULLIGAN", 1)] = 1
    elif t == "fof_choose":
        m[A.aid("FOF_CHOOSE", 0)] = 1
        m[A.aid("FOF_CHOOSE", 1)] = 1
    elif t == "choose_text_change":
        _text_change_mask(g, ctx, m, text_change_mode)
    elif t == "choose_targets":
        # NB: no TARGET_CANCEL — targets are mandatory and chosen before paying, so
        # cancelling would be a free, reversible abort of the cast.
        items = single_list(g, pend)
        _single_pick_mask(items, m, allow_none=False, keys=single_keys(g, pend, items))
    elif t == "choose_graveyard":
        items = single_list(g, pend)
        _single_pick_mask(items, m, allow_none=ctx.get("may", True),
                          keys=single_keys(g, pend, items))
    elif t in ("search_library", "put_from_hand"):
        items = single_list(g, pend)
        _single_pick_mask(items, m, allow_none=True, keys=single_keys(g, pend, items))
    elif t in ("name_card", "order_triggers"):
        items = single_list(g, pend)
        _single_pick_mask(items, m, allow_none=False, keys=single_keys(g, pend, items))
    return m


def _dedupe_equivalent(g, viewer: str, m) -> None:
    """Keep only the lowest slot of each class of interchangeable cards, per action.

    Two untapped Islands paying a cost, or two copies of Ponder in hand, are the same
    choice; offering both made the policy spread probability (and the entropy bonus
    reward) over a distinction that does not exist, and left their advantages to
    noise. A cycled card also keys on whether the opponent knows it (hand_key). A
    played card does not: the engine credits a play to the copy the opponent knew
    (`_reconcile_played_name`), so either copy leaves the same knowledge behind. A
    permanent that something on the stack targets is not its untargeted twin: tapping
    or sacrificing the one about to be removed is a different play, and so is paying
    with the land the spell being paid for targets."""
    me = g.players[viewer]
    obj = g.objects
    pkeys = [card_key(obj[iid]) for iid in me.hand[:A.HAND]]
    ckeys = [hand_key(obj[iid], viewer) for iid in me.hand[:A.HAND]]
    targeted = stack_targets(g)
    if pend_targets := ((g.pending.context or {}).get("targets") if g.pending is not None
                        and g.pending.type == "pay" else None):
        targeted |= {t.get("id") for t in pend_targets}   # the spell being paid for
    own_turn = viewer == g.active_player
    bkeys = [("iid", iid) if iid in targeted else card_key(obj[iid], own_turn)
             for iid in me.battlefield[:A.BF]]
    for fam, keys in (("PLAY_HAND", pkeys), ("PLAY_HAND_ALT", pkeys), ("CYCLE_HAND", ckeys)):
        seen = set()
        for i, k in enumerate(keys):
            a = A.aid(fam, i)
            if m[a]:
                if k in seen:
                    m[a] = 0
                seen.add(k)
    seen = set()
    for i, k in enumerate(bkeys):
        a = A.aid("TAP_LAND", i)
        if m[a]:
            if k in seen:
                m[a] = 0
            seen.add(k)
    for j in range(A.ABIL_SLOTS):
        seen = set()
        for i, k in enumerate(bkeys):
            a = A.aid("ACTIVATE", i * A.ABIL_SLOTS + j)
            if m[a]:
                if k in seen:
                    m[a] = 0
                seen.add(k)


def _single_pick_mask(items, m, *, allow_none: bool, keys=None) -> None:
    """PICK_SINGLE over `items`; with `keys`, only the first of each interchangeable
    class (several slots on one choice multiply its probability and fake entropy)."""
    seen = set()
    for k in range(min(len(items), A.PICK_K)):
        if keys is not None:
            if keys[k] in seen:
                continue
            seen.add(keys[k])
        m[A.aid("PICK_SINGLE", k)] = 1
    if allow_none:
        m[A.aid("PICK_NONE")] = 1


def _full_text_change_mask(ctx: dict, m) -> None:
    """Every from!=to pair the engine will accept."""
    from_types = ctx.get("from_types") or list(A.BASICS)
    to_types = ctx.get("to_types") or list(A.BASICS)
    for li in range(len(A.LAND_TYPES) * len(A.BASICS)):
        frm, to = A.text_change_pair(li)
        if frm != to and frm in from_types and to in to_types:
            m[A.aid("TEXT_CHANGE", li)] = 1


def _pair(frm: str, to: str) -> int:
    return A.aid("TEXT_CHANGE", A.LAND_TYPES.index(frm) * len(A.BASICS) + A.BASICS.index(to))


def _guided_text_change(g, ctx: dict):
    """(effect ids, noop id or None) for the guided/auto modes.

    The objects the spell rewrites are its targets (Mind Bend / Crystal Spray) or
    every land on the battlefield (Vision Charm's land mode). An EFFECT is
    (frm, to) with `frm` written on one of them. `to` ranges over the types that
    are live -- Island (blue mana, and what the pool's cards refer to) and any type
    written on a permanent or a spell on the stack -- plus the first type that is
    written nowhere: those are interchangeable, so one stands for all.
    NO-OP = a from-type written on none of the objects: the rewrite provably matches
    nothing. Every id is an ordinary TEXT_CHANGE[5*frm+to] action the engine accepts,
    so the mask contract holds."""
    obj = g.objects
    if ctx.get("then") == "vision_land":
        changed = [obj[iid] for p in g.players.values() for iid in p.battlefield
                   if _is_land_tl(obj[iid].type_line)]
    else:
        changed = [obj[iid] for iid in ctx.get("change_targets", []) if iid in obj]
    from_types = [b for b in A.LAND_TYPES if b in (ctx.get("from_types") or A.BASICS)]
    to_types = [b for b in A.BASICS if b in (ctx.get("to_types") or A.BASICS)]
    written = [b for b in from_types if any(change_relevant(o, b) for o in changed)]

    table = [obj[iid] for p in g.players.values() for iid in p.battlefield]
    table += [obj[s.source_instance_id] for s in g.stack if s.source_instance_id in obj]
    live = {"Island"}
    for o in table:
        hay = (o.type_line or "") + " " + (o.oracle_text or "")
        live.update(b for b in A.BASICS if _BASIC_WORD[b].search(hay))

    effects = []
    for frm in written:
        dead_taken = False
        for to in to_types:
            if to == frm:
                continue
            if to not in live:
                if dead_taken:
                    continue
                dead_taken = True
            effects.append(_pair(frm, to))
    noop = None
    noop_frm = next((b for b in from_types if b not in written), None)
    if noop_frm is not None:
        noop_to = next((b for b in to_types if b != noop_frm), None)
        if noop_to is not None:
            noop = _pair(noop_frm, noop_to)
    return effects, noop


def _text_change_mask(g, ctx: dict, m, mode: str) -> None:
    if mode != "full":
        effects, noop = _guided_text_change(g, ctx)
        if not effects and noop is not None:
            m[noop] = 1                         # nothing it could change: one inert pair
            return
        if effects:
            m[effects] = 1
            if mode == "guided" and noop is not None:
                m[noop] = 1
            return
    _full_text_change_mask(ctx, m)              # legacy, and the guided fallback


# ── mana availability ─────────────────────────────────────────────────────────
# Each untapped permanent exposes one or more mana OPTIONS; every option taps the
# source, so only one per source can be used. We model affordability off the MAX
# option per source (e.g. Svyelunite Temple can make {U}{U} by sacrificing), and we
# exclude the cost's own source (an ability that taps/sacrifices itself can't help
# pay for itself — e.g. The Surgical Bay's draw needs two OTHER lands).

def _mana_options(g, viewer: str, exclude_iid):
    """List of (iid, ('tap_land'|'activate', idx_or_None), sym, amount) for every
    untapped source's mana options. Ability mana is always {U} in this game.

    Only ADDRESSABLE sources are returned: a permanent past the action space's
    battlefield-slot cap (``A.BF``) or an ability past ``A.ABIL_SLOTS`` has no
    TAP_LAND/ACTIVATE id, so the pay mask could never emit it. Counting such a
    source toward affordability would let a cast be offered at priority and then
    strand with an empty pay mask (the {U}-spell strand). Affordability
    (``_potential_pool``) and the pay mask both route through here, so applying the
    cap once keeps them consistent by construction."""
    opts = []
    for i, iid in enumerate(g.players[viewer].battlefield):
        if i >= A.BF:                         # beyond the addressable slot cap -> the
            break                             # pay mask can't tap it; don't count it
        if iid == exclude_iid:
            continue
        o = g.objects.get(iid)
        if o is None or o.tapped:
            continue
        land_u = False
        if _is_land_tl(o.type_line):
            sym = _land_color(o)
            opts.append((iid, ("tap_land", None), sym, 1))
            land_u = sym == "U"
        for idx, ab in enumerate(PERMANENT_ABILITIES.get(o.name, [])):
            if idx >= A.ABIL_SLOTS:           # ability id the action space can't reach
                continue
            if land_u and ab["adds"] == 1 and not ab["sac"] and not ab["cost"]:
                continue                      # "{T}: Add {U}" on a land is its land tap
            if ab["adds"] and not (ab["tap"] and o.tapped):   # an available mana ability
                opts.append((iid, ("activate", idx), "U", ab["adds"]))
    return opts


def _mana_sink(g, viewer: str) -> bool:
    """Whether the seat holds anything mana could pay for: a spell or a cycling card
    in hand, or a permanent's ability with a cost."""
    obj = g.objects
    me = g.players[viewer]
    if any(not _is_land_tl(obj[iid].type_line) or obj[iid].name in CYCLING for iid in me.hand):
        return True
    return any(not spec["adds"] and spec["cost"]
               for iid in me.battlefield for spec in PERMANENT_ABILITIES.get(obj[iid].name, ()))


def _vision_land_pending(g, viewer: str) -> bool:
    """Whether an opposing Vision Charm in its land mode is on the stack. It targets
    nothing, but on resolution it may retype every land of one type (its types are
    chosen then), so each land with a land type it could name is under threat."""
    obj = g.objects
    return any(so.controller != viewer and so.kind == "spell"
               and so.source_instance_id in obj
               and obj[so.source_instance_id].name == "Vision Charm"
               and (obj[so.source_instance_id].chosen or {}).get("mode") == "land"
               for so in g.stack)


def _mana_from_targeted(g, viewer: str, m) -> None:
    """At priority, a mana source that an opposing spell or ability is about to change
    may be used first: one the spell targets, or, under an opposing land-mode Vision
    Charm, any land with a land type it could name. Sacrificing a targeted source
    leaves the spell without a target. Tapping a source floats the mana until the step
    ends, which is a choice only for a seat with something to spend it on."""
    pend = g.pending
    if pend is None or pend.player != viewer:
        return
    obj = g.objects
    targeted = {t.get("id") for so in g.stack if so.controller != viewer
                for t in (so.targets or ())}
    if _vision_land_pending(g, viewer):
        targeted |= {iid for iid in g.players[viewer].battlefield
                     if _is_land_tl(obj[iid].type_line)
                     and any(change_relevant(obj[iid], t) for t in A.LAND_TYPES)}
    if not targeted:
        return
    sink = _mana_sink(g, viewer)
    slot = {iid: i for i, iid in enumerate(g.players[viewer].battlefield)}
    for iid, action, _sym, _amt in _mana_options(g, viewer, None):
        if iid not in targeted:
            continue
        if action[0] == "tap_land":
            if sink:
                m[A.aid("TAP_LAND", slot[iid])] = 1
        elif sink or PERMANENT_ABILITIES[obj[iid].name][action[1]]["sac"]:
            m[A.aid("ACTIVATE", slot[iid] * A.ABIL_SLOTS + action[1])] = 1


def _source_max(opts: list) -> dict:
    """iid -> (sym, amount) of that source's largest mana option."""
    best: dict = {}
    for iid, _action, sym, amt in opts:
        if amt > best.get(iid, (None, 0))[1]:
            best[iid] = (sym, amt)
    return best


def _potential_pool(g, viewer: str, exclude_iid) -> dict:
    """Floating mana + each untapped source's MAX producible mana."""
    pool = dict(g.players[viewer].mana_pool)
    for sym, amt in _source_max(_mana_options(g, viewer, exclude_iid)).values():
        pool[sym] = pool.get(sym, 0) + amt
    return pool


def _affordable(g, viewer: str, colored: dict, generic: int, *, exclude_iid=None) -> bool:
    """Whether `viewer` can pay (colored pips + generic) from floating mana and the
    max mana of every untapped source (except `exclude_iid`)."""
    return E._can_afford(_potential_pool(g, viewer, exclude_iid), colored, generic)


def _priority_mask(g, viewer: str, m) -> None:
    """Object-native priority mask: re-derives the view's can_play / can_cycle /
    modes / ability-availability annotations straight from engine objects and the
    same engine helpers `current_view` uses (`_can_play_now`, `_available_mana`),
    skipping the full UI-view build (which was ~8% of collection wall). MUST stay
    identical to `_priority_mask_ref` -- guarded by test_priority_mask_equivalence."""
    m[A.aid("PASS")] = 1
    obj = g.objects
    pend = g.pending
    your_priority = pend is not None and pend.type == "priority" and pend.player == viewer
    for i, iid in enumerate(g.players[viewer].hand[:A.HAND]):
        o = obj[iid]
        if _can_play_now(g, viewer, o):
            playable = True
            if not _is_land_tl(o.type_line):            # spells: need mana + legal targets
                colored, generic = E._parse_cost(o.mana_cost)
                if not _affordable(g, viewer, colored, generic):
                    playable = False
                spec = E._TARGETS.get(o.name)
                if spec is not None and len(spec["legal"](g, viewer)) < spec["count"]:
                    playable = False
            if playable:
                m[A.aid("PLAY_HAND", i)] = 1
                if o.name in MODAL_SPELLS:              # modal spell: alternate mode
                    m[A.aid("PLAY_HAND_ALT", i)] = 1
        # cycling costs {U} (always blue, even if the card's land type was changed);
        # gate it so the agent can't commit to a cost it can't pay (there is no cancel).
        cyc = CYCLING.get(o.name)
        if (cyc is not None and your_priority and _available_mana(g, viewer) >= cyc
                and _affordable(g, viewer, {"U": cyc}, 0)):
            m[A.aid("CYCLE_HAND", i)] = 1
    for i, iid in enumerate(g.players[viewer].battlefield[:A.BF]):
        o = obj[iid]
        specs = PERMANENT_ABILITIES.get(o.name)
        if not specs:
            continue
        for idx, spec in enumerate(specs):
            if idx >= A.ABIL_SLOTS or spec["adds"]:     # mana abilities: payments only
                continue
            if (spec["tap"] and o.tapped) or not your_priority:
                continue                                # _ability_view's availability
            # the ability must be payable (colour-aware) from OTHER sources, since
            # this one taps/sacs itself.
            if _affordable(g, viewer, *E._parse_cost(spec["cost"]), exclude_iid=iid):
                m[A.aid("ACTIVATE", i * A.ABIL_SLOTS + idx)] = 1


def _priority_mask_ref(g, viewer: str, m) -> None:
    """REFERENCE priority mask (the original current_view path) -- the behavioural
    contract `_priority_mask` must stay identical to. Kept as the equivalence oracle
    (test_priority_mask_equivalence), like the *_ref encoders."""
    m[A.aid("PASS")] = 1
    view = current_view(g, viewer)
    hand_view = view["players"][viewer]["hand"]
    hand_ids = g.players[viewer].hand
    for i, card in enumerate(hand_view[:A.HAND]):
        o = g.objects[hand_ids[i]]
        if card.get("can_play"):
            playable = True
            if not _is_land(o.type_line):               # spells: need mana + legal targets
                colored, generic = E._parse_cost(o.mana_cost)
                if not _affordable(g, viewer, colored, generic):
                    playable = False
                spec = E._TARGETS.get(o.name)
                if spec is not None and len(spec["legal"](g, viewer)) < spec["count"]:
                    playable = False
            if playable:
                m[A.aid("PLAY_HAND", i)] = 1
                if card.get("modes"):                   # modal spell: alternate mode
                    m[A.aid("PLAY_HAND_ALT", i)] = 1
        # cycling costs {U} (always blue, even if the card's land type was changed);
        # gate it so the agent can't commit to a cost it can't pay (there is no cancel).
        if card.get("can_cycle") and _affordable(g, viewer, {"U": CYCLING.get(o.name, 0)}, 0):
            m[A.aid("CYCLE_HAND", i)] = 1
    bf_ids = g.players[viewer].battlefield
    bf = view["players"][viewer]["battlefield"]
    for i, card in enumerate(bf[:A.BF]):
        iid = bf_ids[i]
        name = g.objects[iid].name
        for ab in card.get("abilities", []):
            idx = ab["index"]
            if not (ab.get("available") and idx < A.ABIL_SLOTS):
                continue
            spec = PERMANENT_ABILITIES[name][idx]
            if spec["adds"]:                            # mana abilities: payments only
                continue
            # the ability must be payable (colour-aware) from OTHER sources, since
            # this one taps/sacs itself.
            if _affordable(g, viewer, *E._parse_cost(spec["cost"]), exclude_iid=iid):
                m[A.aid("ACTIVATE", i * A.ABIL_SLOTS + idx)] = 1


def _pay_mask(g, viewer: str, ctx: dict, m) -> None:
    """Offer only payment actions that keep the cost completable — never a tap that
    would strand the payment (there is no CANCEL_PAY to bail out).

    The rule is per-OPTION completability: an option is offered iff floating mana +
    THIS option's mana + every OTHER untapped source at its MAX covers the remaining
    cost. That preserves the anti-stall guarantee — taking an offered option leaves a
    remainder that is still affordable from floating + remaining sources at max, and
    in any affordable state each remaining source's MAX option passes this very test
    (this-at-max + others-at-max IS the affordability pool), so the mask can never go
    empty mid-payment. But unlike the old "required source -> only its MAX option"
    rule, it does not over-force: with Svyelunite Temple + Island paying {U}{U}, the
    Temple is required, yet its tap-for-one still completes (1 + the Island's 1), so
    the agent may tap instead of being forced into an unnecessary sacrifice."""
    need = ctx.get("need", {})
    generic = ctx.get("generic", 0)
    source = ctx.get("source")
    bf_ids = g.players[viewer].battlefield
    idx_of = {iid: i for i, iid in enumerate(bf_ids)}

    opts = _mana_options(g, viewer, source)
    src_max = _source_max(opts)
    floating = dict(g.players[viewer].mana_pool)

    def can_pay(sym: str) -> bool:
        return need.get(sym, 0) > 0 or generic > 0

    def completable(this_iid, this_sym: str, this_amt: int) -> bool:
        """Can the remaining cost be paid from floating + THIS option's mana + every
        OTHER source at max? (This option taps its source, so the source's other —
        possibly larger — options are forgone.)"""
        pool = dict(floating)
        pool[this_sym] = pool.get(this_sym, 0) + this_amt
        for iid, (sym, amt) in src_max.items():
            if iid == this_iid:
                continue
            pool[sym] = pool.get(sym, 0) + amt
        return E._can_afford(pool, need, generic)

    for iid, action, sym, amt in opts:
        if not can_pay(sym):                            # this mana can't pay anything left
            continue
        if not completable(iid, sym, amt):
            continue                                    # this option would strand the payment
        i = idx_of.get(iid)
        if i is None or i >= A.BF:
            continue
        if action[0] == "tap_land":
            m[A.aid("TAP_LAND", i)] = 1
        elif action[1] < A.ABIL_SLOTS:
            m[A.aid("ACTIVATE", i * A.ABIL_SLOTS + action[1])] = 1

    # spend floating mana that can still pay something (always safe — it only
    # reduces the cost and consumes no source)
    pool = g.players[viewer].mana_pool
    for ci, c in enumerate(A.COLORS):
        if pool.get(c, 0) > 0 and can_pay(c):
            m[A.aid("ALLOC_MANA", ci)] = 1
