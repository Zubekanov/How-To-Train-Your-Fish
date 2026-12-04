"""Observation encoders: engine state -> fixed-width float vectors.

Two views share one card-token format:

  * actor (:func:`encode_observation`) -- one seat's fair perspective. The
    opponent's unseen hand cards are hidden tokens (no identity), the library shows
    the slots either seat knows (face down where only the opponent does), and
    pending-decision context is shown only for the seat's own decisions (plus Fact
    or Fiction, which is played face up).
  * critic (:func:`encode_critic`) -- p1-oriented, both hands fully visible, every
    pending decision's context, the true top of the library with what each seat
    knows of it, exact per-name library counts, plus who controls each seat
    (learner, past self, scripted, which heuristic version) and the training
    scenario, if any.

Vector layout: ``[T_CARD card tokens x CARD_F] [globals] [index map (actor only)]``.

Tokens are packed on the CPU: occupied cards only, zone by zone in priority order
(own hand, own battlefield, stack and the spell being resolved, opponent
battlefield, opponent hand, known library, decision candidates, exile, graveyard),
each carrying its zone as a one-hot field. The forgetful-fish pool is 80 physical cards with no tokens, so with up to
eight stack-ability duplicates and a few off-table candidates T_CARD = 97 never
truncates in practice; if it ever would, the graveyard tail (value-ordered) goes
first. The model appends a [CLS] token (sequence length 98).

The index map tells the model which token each slot-indexed action refers to:
hand slot i, battlefield slot i, PICK_SINGLE k, PICK_A k, PICK_B k (-1 = none), plus
a name-vocabulary index per PICK_SINGLE k < N_NAMES for ``name_card`` (scored from
the name embedding, not a token). Integers this small are exact in fp16 storage.

Relational facts are explicit token fields rather than left to inference: attacker
link ids on attackers and the matching ids on their blockers, a depth-from-top id
on each stack token and the matching "targeted by stack object d" bit on its
target, library depth and who knows the slot on library tokens, the card being
cast and its chosen targets while its targets or cost are being settled, graveyard
recency, and the in-progress state of the acting seat's compound decision
(placed/pile flags, placement order, focus).
"""
from __future__ import annotations

import re
from functools import lru_cache

import numpy as np

from fishrl.forgetful_fish.state import BASIC_TYPES, MODAL_SPELLS, _swap_basic_type
from fishrl.obs import vocab as V
from fishrl.obs.belief import bookkeeper, library_counts
from fishrl.spaces import action_space as A
from fishrl.spaces.candidates import SINGLE_TYPES, compound_lists, single_list

# ── vocabularies ──────────────────────────────────────────────────────────────
ZONES = ("own_hand", "opp_hand", "own_bf", "opp_bf", "graveyard", "exile", "stack",
         "library", "cand")
ZONE_INDEX = {z: i for i, z in enumerate(ZONES)}
N_ZONES = len(ZONES)
STACK_KINDS = ("spell", "triggered", "activated")
MODE_VOCAB = sorted({m["key"] for spec in MODAL_SPELLS.values() for m in spec})
L_STACK = 8           # stack tokens = the top eight objects; also the stack link-id width
L_COMBAT = 10         # attacker link ids (creatures are Dandâns; the deck has ten)
T_CARD = 97           # card tokens per observation (+ [CLS] in the model = 98)
LIB_SLOTS = 12        # library tokens shown, nearest the top first


def _layout(fields):
    out, off = {}, 0
    for name, size in fields:
        out[name] = (off, size)
        off += size
    return out, off


# ── card-token fields ────────────────────────────────────────────────────────
CARD_FIELDS, CARD_F = _layout([
    # identity + per-object state (cached per row key, see _build_row)
    ("name", V.N_NAMES), ("unk", 1), ("type", 4), ("basic_tl", 5), ("basic_ot", 5),
    ("txt_perm", 1), ("txt_eot", 1), ("revert_tl", 5), ("revert_ot", 5), ("stats", 4),
    ("tapped", 1), ("entered", 1), ("mine", 1), ("phased", 1), ("known", 1),
    # written per token
    ("zone", N_ZONES), ("opp_knows", 1),
    ("attacking", 1), ("blocking", 1), ("blocked", 1), ("atk_id", L_COMBAT), ("blocks", L_COMBAT),
    ("focus", 1),
    ("stk_kind", len(STACK_KINDS)), ("stk_mode", len(MODE_VOCAB)), ("stk_id", L_STACK),
    ("stk_tgt_player", 2), ("stk_mine", 1), ("tgt_by", L_STACK),
    ("lib", 10), ("lib_know", 4), ("gy", 2),
    ("resolving", 1), ("casting", 1), ("cast_tgt", 1), ("txt_target", 1),
    ("cand_single", 1), ("cand_a", 1), ("cand_b", 1), ("placed_a", 1), ("placed_b", 1),
    ("place_pos", 1), ("cand_count", 1), ("trigger", 1),
])
F = {k: v[0] for k, v in CARD_FIELDS.items()}
F_UNK, F_KNOWN, F_ZONE = F["unk"], F["known"], F["zone"]
_CACHED_END = F["known"] + 1          # rows [0, _CACHED_END) come from the row cache

# ── globals ───────────────────────────────────────────────────────────────────
_PLAYER_FIELDS = (("life", 1), ("hand", 1), ("lands", 1), ("untapped", 1), ("pool_total", 1),
                  ("pool", 5), ("mulligans", 1), ("has_lost", 1), ("land_played", 1),
                  ("islands", 1), ("creatures", 1), ("kept", 1), ("passed", 1), ("first", 1))
_PER_PLAYER = sum(s for _n, s in _PLAYER_FIELDS)
_COMMON = [("me", _PER_PLAYER), ("opp", _PER_PLAYER),
           ("turn", 1), ("active_me", 1), ("priority_me", 1), ("library", 1),
           ("stack_depth", 1), ("graveyard", 1), ("exile", 1),
           ("step", V.N_STEPS), ("combat", 4), ("pending", V.N_PENDING), ("pending_me", 1),
           ("pay", 4), ("clock", 3), ("ak_gy", 1), ("picks_left", 1)]
ACTOR_GLOBALS, ACTOR_G = _layout(_COMMON + [("builder", 1), ("belief", V.N_NAMES),
                                            ("unseen", V.N_NAMES)])
# The critic is privileged: it also sees who controls each seat and which scenario
# (if any) the game is, since both change what a board is worth.
CRITIC_GLOBALS, CRITIC_G = _layout(_COMMON + [("lib_counts", V.N_NAMES),
                                              ("ctl_p1", V.N_CONTROLLERS),
                                              ("ctl_p2", V.N_CONTROLLERS),
                                              ("scenario", V.N_SCENARIOS)])

# ── index map (actor only) ───────────────────────────────────────────────────
INDEX_FIELDS, INDEX_DIM = _layout([("hand", A.HAND), ("bf", A.BF), ("single", A.PICK_K),
                                   ("a", A.CMP_K), ("b", A.CMP_K), ("name", V.N_NAMES)])

TOKENS_DIM = T_CARD * CARD_F
OBS_DIM = TOKENS_DIM + ACTOR_G + INDEX_DIM
CRITIC_DIM = TOKENS_DIM + CRITIC_G
# Fingerprint of everything that fixes the vector layout. Checkpoints record it and
# loaders refuse a mismatch, so a net can never be fed a layout it was not trained on
# (the layout is a pure function of this module: no process-wide switches).
def _layout_id() -> str:
    import hashlib
    spec = repr((CARD_FIELDS, ACTOR_GLOBALS, CRITIC_GLOBALS, INDEX_FIELDS, T_CARD, A.N,
                 "counts/10", "critic-lib-top", "mine-by-zone", "picks/8",
                 V.CARD_NAMES, V.STEPS, V.PENDING_TYPES, ZONES, MODE_VOCAB,
                 V.CONTROLLERS, V.SCENARIO_NAMES))
    return hashlib.sha1(spec.encode()).hexdigest()[:12]


LAYOUT_ID = _layout_id()
# per-name card counts (belief, unseen, lib_counts) are divided by this, so the
# largest (18 Islands) sits near the other globals' [0, 1] scale
COUNT_SCALE = 10.0
# absolute positions other modules read
OBS_IN_PAY = TOKENS_DIM + ACTOR_GLOBALS["pay"][0] + 3       # 1.0 while paying a cost
CRITIC_TURN = TOKENS_DIM + CRITIC_GLOBALS["turn"][0]         # turn_number / 40
OBS_INDEX = TOKENS_DIM + ACTOR_G                             # start of the index map


# ── basic-type text matching ─────────────────────────────────────────────────
# Forgetful Fish rewrites the basic-type word in a card's text (Mind Bend / Crystal
# Spray / Vision Charm). The engine stores the EFFECTIVE (already-rewritten)
# type_line/oracle_text, so the current types are read off those strings.
_BASIC_RE = [re.compile(r"\b" + t + r"s?\b", re.I) for t in BASIC_TYPES]


@lru_cache(maxsize=8192)
def _basic_bits(text: str) -> tuple:
    """Which basic land types appear as whole words in `text` (pure, memoized)."""
    t = text or ""
    return tuple(1.0 if pat.search(t) else 0.0 for pat in _BASIC_RE)


# ── graveyard overflow ordering ──────────────────────────────────────────────
# The graveyard is the one zone that can outgrow the token budget late in deckout
# games. On overflow ONLY the kept tokens are chosen by value: every Accumulated
# Knowledge (its draw counts AKs in graveyards), then one of each distinct instant /
# sorcery name (Mystic Sanctuary's menu), then the newest of the rest.
_AK = "Accumulated Knowledge"


def graveyard_order(items: list, n: int, name_of, type_of) -> list:
    """Return the <= n graveyard entries to encode, in token order."""
    if len(items) <= n:
        return items
    ak, distinct, rest, seen = [], [], [], set()
    for x in items:
        nm = name_of(x)
        if nm == _AK:
            ak.append(x); continue
        tl = (type_of(x) or "").lower()
        if ("instant" in tl or "sorcery" in tl) and nm not in seen:
            seen.add(nm); distinct.append(x); continue
        rest.append(x)
    keep = n - len(ak) - len(distinct)
    rest = rest[-keep:] if keep > 0 else []
    return (ak + distinct + rest)[:n]


# ── deckout clock ─────────────────────────────────────────────────────────────
# The library is SHARED and both seats draw one per turn, so the seat forced to draw
# from an empty library is decided by (library_count mod 2) XOR (whose draw is next).
# A ReLU net cannot extract parity from len/80 (probed: 0.508 vs a 0.514 base rate),
# so the clock is handed over directly.
def next_drawer(g):
    """The seat the next turn-draw belongs to, or None in the pregame, where the
    play-order roll has not resolved.

    It is the active player only before their draw step: the engine draws on entering
    it, so from the draw step on it is the opponent's. The first player skips the draw
    of the game's first turn, so until that turn ends the next draw is the second
    player's."""
    active = g.active_player
    if active not in ("p1", "p2"):
        return None
    opp = "p2" if active == "p1" else "p1"
    first = g.first_player
    if g.turn_number <= 1 and first in ("p1", "p2"):
        return "p2" if first == "p1" else "p1"
    return active if g.current_step in ("untap", "upkeep") else opp


def deckout_clock(g, viewer: str) -> tuple:
    """(library_parity, next_drawer_is_viewer, viewer_decks_first), each 0/1; zero in
    the pregame."""
    nxt = next_drawer(g)
    if nxt is None:
        return 0.0, 0.0, 0.0
    n = len(g.library)
    loser = nxt if n % 2 == 0 else ("p2" if nxt == "p1" else "p1")
    return float(n % 2), float(nxt == viewer), float(loser == viewer)


# ── per-row cache ────────────────────────────────────────────────────────────
# A row's identity part is a pure function of (name, type_line, oracle_text,
# text-change bits): built once per key as a template. The full cached part adds
# the per-object state (stats, tapped, summoning sickness, controller, phased) and is
# keyed on all of it. Text changes rewrite the strings themselves, so a changed card
# simply takes a different key; reverting restores the old one.
_TEMPLATES: dict = {}
_ROW_CACHE: dict = {}
_ROW_CACHE_MAX = 200_000


def text_bits(o) -> tuple:
    """(has_permanent_text_change, has_until_end_of_turn_text_change), followed, for a
    card with an until-end-of-turn change, by the basic-type bits its type line and
    rules text will read once that change expires (the lasting changes alone)."""
    ch = o.text_changes
    perm = 1.0 if any(not c.get("eot") for c in ch) else 0.0
    if not any(c.get("eot") for c in ch):
        return (perm, 0.0)
    tl = o.text_orig.get("type_line", o.type_line) or ""
    ot = o.text_orig.get("oracle_text", o.oracle_text) or ""
    for c in ch:
        if not c.get("eot"):
            tl = _swap_basic_type(tl, c["frm"], c["to"])
            ot = _swap_basic_type(ot, c["frm"], c["to"])
    return (perm, 1.0) + _basic_bits(tl) + _basic_bits(ot)


def _static_template(name: str, tl: str, ot: str, tbits) -> np.ndarray:
    key = (name, tl, ot, tbits)
    t = _TEMPLATES.get(key)
    if t is None:
        t = np.zeros(CARD_F, dtype=np.float32)
        idx = V.NAME_INDEX.get(name)
        t[idx if idx is not None else F_UNK] = 1.0
        tll = tl.lower()
        o = F["type"]
        t[o + 0] = float("land" in tll)
        t[o + 1] = float("creature" in tll)
        t[o + 2] = float("instant" in tll)
        t[o + 3] = float("sorcery" in tll)
        t[F["basic_tl"]:F["basic_tl"] + 5] = _basic_bits(tl)
        t[F["basic_ot"]:F["basic_ot"] + 5] = _basic_bits(ot)
        if tbits:
            t[F["txt_perm"]], t[F["txt_eot"]] = tbits[:2]
            if len(tbits) > 2:
                t[F["revert_tl"]:F["revert_tl"] + 5] = tbits[2:7]
                t[F["revert_ot"]:F["revert_ot"] + 5] = tbits[7:12]
        t[F_KNOWN] = 1.0
        _TEMPLATES[key] = t
    return t


def _row_key(o, viewer: str) -> tuple:
    cnt = o.counters
    return (o.name, o.type_line, o.oracle_text,
            text_bits(o) if o.text_changes else None,
            o.power, o.toughness, o.damage_marked, sum(cnt.values()) if cnt else 0,
            bool(o.tapped), bool(o.entered_this_turn), o.controller == viewer,
            bool(o.phased_out))


def _build_row(o, key) -> np.ndarray:
    """Cache-miss row builder and the ONLY writer of _ROW_CACHE (the C fast path calls
    back into it), so both paths build and insert identically by construction."""
    row = _static_template(key[0], key[1] or "", key[2] or "", key[3]).copy()
    s = F["stats"]
    row[s + 0] = (o.power or 0) / 10.0
    row[s + 1] = (o.toughness or 0) / 10.0
    row[s + 2] = (o.damage_marked or 0) / 10.0
    row[s + 3] = key[7] / 10.0
    row[F["tapped"]] = float(key[8])
    row[F["entered"]] = float(key[9])
    row[F["mine"]] = float(key[10])
    row[F["phased"]] = float(key[11])
    if len(_ROW_CACHE) < _ROW_CACHE_MAX:
        _ROW_CACHE[key] = row
    return row


def _encode_obj_into(o, viewer: str, v: np.ndarray) -> None:
    """Write a CardInstance's cached fields into token row `v` (zeroed). None encodes
    a hidden card (identity unknown to the viewer)."""
    if o is None:
        v[F_UNK] = 1.0
        return
    key = _row_key(o, viewer)
    row = _ROW_CACHE.get(key)
    if row is None:
        row = _build_row(o, key)
    v[:] = row


def _fill_zone_py(rows: np.ndarray, base: int, objs: list, n: int, viewer: str) -> int:
    for i, o in enumerate(objs[:n]):
        _encode_obj_into(o, viewer, rows[base + i])
    return base + n


def _sum_values(d) -> int:
    return sum(d.values())


# The C fast path (fishrl/_speed/_fastenc.c) replicates _fill_zone_py: attribute
# reads, the row key, the shared-cache lookup, one memcpy per row -- calling back into
# Python only for text_bits / the counters sum / _build_row. Optional: an unbuilt
# checkout falls back to the Python loop with identical output (guarded by
# test_fastenc_equivalence when the module is present).
try:
    from fishrl._speed import _fastenc as _C

    _C.setup(_ROW_CACHE, _build_row, text_bits, _sum_values, CARD_F, V.N_NAMES)
    _fill_zone = _C.fill_zone
except ImportError:
    _fill_zone = _fill_zone_py


# ── encoding ──────────────────────────────────────────────────────────────────
_ISLAND = BASIC_TYPES.index("Island")


def _picks_left(pend) -> int:
    """How many more cards the pending arrangement still asks for (0: not one)."""
    ctx = pend.context or {}
    t = pend.type
    if t in ("putback", "bottom", "discard"):
        return int(ctx.get("slots") or ctx.get("count") or 0) - len(ctx.get("placed_a", ()))
    if t in ("scry", "reorder"):
        return (len(ctx.get("cards", ())) - len(ctx.get("placed_a", ()))
                - len(ctx.get("placed_b", ())))
    if t == "fof_split":
        return len(ctx.get("revealed", ())) - len(ctx.get("assigned", ()))
    return 0


def _write_player(g_vec, off: int, g, pid: str) -> None:
    p = g.players[pid]
    obj = g.objects
    lands = [obj[iid] for iid in p.battlefield if "land" in (obj[iid].type_line or "").lower()]
    pool = p.mana_pool
    g_vec[off + 0] = p.life / 20.0
    g_vec[off + 1] = len(p.hand) / 12.0
    g_vec[off + 2] = len(lands) / 20.0
    g_vec[off + 3] = sum(1 for c in lands if not c.tapped) / 20.0
    g_vec[off + 4] = sum(pool.values()) / 10.0
    for ci, c in enumerate(A.COLORS):
        g_vec[off + 5 + ci] = pool.get(c, 0) / 10.0
    g_vec[off + 10] = p.mulligans / 7.0
    g_vec[off + 11] = float(bool(p.has_lost))
    g_vec[off + 12] = float(bool(p.land_played_this_turn))
    g_vec[off + 13] = sum(1 for c in lands if _basic_bits(c.type_line or "")[_ISLAND]) / 10.0
    g_vec[off + 14] = sum(1 for iid in p.battlefield
                          if "creature" in (obj[iid].type_line or "").lower()) / 10.0
    g_vec[off + 15] = float(bool(p.kept))
    g_vec[off + 16] = float(bool(g.passed.get(pid)))     # passed priority this round
    g_vec[off + 17] = float(g.first_player == pid)


def _write_globals(g_vec, layout: dict, g, viewer: str) -> None:
    opp = "p2" if viewer == "p1" else "p1"
    _write_player(g_vec, layout["me"][0], g, viewer)
    _write_player(g_vec, layout["opp"][0], g, opp)
    g_vec[layout["turn"][0]] = g.turn_number / 40.0
    g_vec[layout["active_me"][0]] = float(g.active_player == viewer)
    g_vec[layout["priority_me"][0]] = float(g.priority_player == viewer)
    g_vec[layout["library"][0]] = len(g.library) / 80.0
    g_vec[layout["stack_depth"][0]] = len(g.stack) / 6.0
    g_vec[layout["graveyard"][0]] = len(g.graveyard) / 40.0
    g_vec[layout["exile"][0]] = len(g.exile) / 8.0
    g_vec[layout["step"][0] + V.STEP_INDEX.get(g.current_step, 0)] = 1.0
    atk = g.combat.attackers or {}
    c = layout["combat"][0]
    g_vec[c + 0] = float(any(a in g.players[viewer].battlefield for a in atk))
    g_vec[c + 1] = float(any(info.get("target") == viewer for info in atk.values()))
    g_vec[c + 2] = len(atk) / 20.0
    g_vec[c + 3] = sum(len(info.get("blockers", [])) for info in atk.values()) / 20.0
    pend = g.pending
    if pend is not None:
        pi = V.PENDING_INDEX.get(pend.type)
        if pi is not None:
            g_vec[layout["pending"][0] + pi] = 1.0
        g_vec[layout["pending_me"][0]] = float(pend.player == viewer)
        if pend.type == "pay":
            ctx = pend.context or {}
            need = ctx.get("need", {})
            p = layout["pay"][0]
            g_vec[p + 0] = need.get("U", 0) / 4.0
            g_vec[p + 1] = sum(need.values()) / 6.0
            g_vec[p + 2] = ctx.get("generic", 0) / 6.0
            g_vec[p + 3] = 1.0
        g_vec[layout["picks_left"][0]] = min(max(_picks_left(pend), 0), 8) / 8.0
    k = layout["clock"][0]
    g_vec[k], g_vec[k + 1], g_vec[k + 2] = deckout_clock(g, viewer)
    obj = g.objects
    g_vec[layout["ak_gy"][0]] = sum(1 for iid in g.graveyard if obj[iid].name == _AK) / 4.0


# `mine` per zone: a hand or battlefield card is its holder's; a card in a zone no
# seat controls is nobody's. The engine object's own controller field is whoever last
# played the card, which says nothing in either case. Stack tokens keep the object's
# controller (the caster, or the controller of an ability's source).
_ZONE_MINE = {"own_hand": 1.0, "own_bf": 1.0, "opp_hand": 0.0, "opp_bf": 0.0,
              "library": 0.0, "graveyard": 0.0, "exile": 0.0, "cand": 0.0}


class _Packer:
    """Append zones' tokens into the fixed token array, remembering where each card
    landed. A card maps to the token of the zone it is in: an ability on the stack is
    packed without an id, so its source keeps its own battlefield or graveyard token."""

    def __init__(self, rows: np.ndarray, viewer: str):
        self.rows = rows
        self.viewer = viewer
        self.n = 0
        self.where: dict = {}

    def zone(self, name: str, iids: list, objs: list) -> int:
        """Pack a zone; returns the base token index. Truncates at the budget."""
        base = self.n
        k = min(len(objs), T_CARD - base)
        if k <= 0:
            return base
        _fill_zone(self.rows, base, objs, k, self.viewer)
        self.rows[base:base + k, F_ZONE + ZONE_INDEX[name]] = 1.0
        mine = _ZONE_MINE.get(name)
        if mine is not None:
            self.rows[base:base + k, F["mine"]] = mine
        where = self.where
        for i in range(k):
            iid = iids[i]
            if iid is not None and iid not in where:
                where[iid] = base + i
        self.n = base + k
        return base

    def adopt(self, name: str, iids: list) -> list:
        """Cards of zone `name` that already hold a candidate token (candidates are
        packed first so they can never be starved) keep that token and take the
        zone's label; returns the rest, still to be packed. Without this a
        Mystic Sanctuary target would be packed twice, once as a candidate and
        once as a graveyard card."""
        cand, z = F_ZONE + ZONE_INDEX["cand"], F_ZONE + ZONE_INDEX[name]
        rest = []
        for iid in iids:
            r = self.where.get(iid)
            if r is not None and self.rows[r, cand]:
                self.rows[r, cand] = 0.0
                self.rows[r, z] = 1.0
            else:
                rest.append(iid)
        return rest

    def extra(self, obj, zone: str = "cand") -> int:
        """One more token (an off-table candidate card, a trigger, a searched
        library name); -1 when full."""
        if self.n >= T_CARD:
            return -1
        r = self.n
        _encode_obj_into(obj, self.viewer, self.rows[r])
        self.rows[r, F_ZONE + ZONE_INDEX[zone]] = 1.0
        mine = _ZONE_MINE.get(zone)
        if mine is not None:
            self.rows[r, F["mine"]] = mine
        self.n += 1
        return r


def _encode(g, viewer: str, actor: bool, out: np.ndarray, builder_progress: float = 0.0,
            ctl: dict | None = None, scenario: str | None = None) -> None:
    opp = "p2" if viewer == "p1" else "p1"
    obj = g.objects
    rows = out[:TOKENS_DIM].reshape(T_CARD, CARD_F)
    pk = _Packer(rows, viewer)

    me, op = g.players[viewer], g.players[opp]
    pk.zone("own_hand", me.hand, [obj[i] for i in me.hand])
    pk.zone("own_bf", me.battlefield, [obj[i] for i in me.battlefield])
    top = g.stack[::-1][:L_STACK]                     # top of the stack first
    stack_base = pk.zone("stack",
                         [s.source_instance_id if s.kind == "spell" else None for s in top],
                         [obj.get(s.source_instance_id) for s in top])
    n_stack = pk.n - stack_base
    pend = g.pending
    pctx = (pend.context or {}) if pend is not None else {}
    # A spell paused mid-resolution has left the stack and is not in the graveyard
    # yet. Everyone can see it, so it keeps a token of its own.
    res = pctx.get("resolving")
    if (res in obj and res not in pk.where
            and pctx.get("resolving_kind", "spell") == "spell"):
        rb = pk.zone("stack", [res], [obj[res]])
        if pk.n > rb:
            r = rows[rb]
            r[F["stk_kind"] + STACK_KINDS.index("spell")] = 1.0
            r[F["stk_mine"]] = float(pctx.get("resolving_by") == viewer)
            mode = obj[res].chosen.get("mode")
            if mode in MODE_VOCAB:
                r[F["stk_mode"] + MODE_VOCAB.index(mode)] = 1.0
    pk.zone("opp_bf", op.battlefield, [obj[i] for i in op.battlefield])
    if actor:
        vis = [iid if viewer in (obj[iid].known_by or []) else None for iid in op.hand]
        pk.zone("opp_hand", vis, [obj[i] if i is not None else None for i in vis])
    else:
        pk.zone("opp_hand", op.hand, [obj[i] for i in op.hand])
    # a hand card its owner's opponent has seen (the dedupe key's bit, hand_key)
    for hand, other in ((me.hand, opp), (op.hand, viewer)):
        for iid in hand:
            r = pk.where.get(iid)
            if r is not None and other in (obj[iid].known_by or ()):
                rows[r, F["opp_knows"]] = 1.0
    if res is not None and pk.where.get(res) is not None:
        rows[pk.where[res], F["resolving"]] = 1.0     # the spell, or an ability's source

    # A library search shows the whole library and ends in a shuffle: its order means
    # nothing, so the searched cards are packed per name with the candidates instead.
    searching = (pend is not None and pend.type == "search_library"
                 and (not actor or pend.player == viewer))
    if not searching:
        _library_tokens(g, viewer, opp, actor, pk)
    pend_visible = pend is not None and (not actor or pend.player == viewer
                                         or pend.type in ("fof_split", "fof_choose"))
    index = out[OBS_INDEX:OBS_INDEX + INDEX_DIM] if actor else None
    if index is not None:
        index[:] = -1.0
    cand_rows = _candidates(g, pend, pk, index) if pend_visible else []

    ex = pk.adopt("exile", list(g.exile))
    pk.zone("exile", ex, [obj[i] for i in ex])
    gy = graveyard_order(pk.adopt("graveyard", list(g.graveyard)), max(T_CARD - pk.n, 0),
                         lambda i: obj[i].name, lambda i: obj[i].type_line)
    pk.zone("graveyard", gy, [obj[i] for i in gy])

    where = pk.where
    # graveyard recency: the newest card, and a rank that fades over the last eight
    gz = F_ZONE + ZONE_INDEX["graveyard"]
    for rank, iid in enumerate(reversed(g.graveyard[-8:])):
        r = where.get(iid)
        if r is not None and rows[r, gz]:
            rows[r, F["gy"]] = float(rank == 0)
            rows[r, F["gy"] + 1] = 1.0 - rank / 8.0
    # hand / battlefield action slots -> their tokens
    if index is not None:
        h = INDEX_FIELDS["hand"][0]
        for i, iid in enumerate(me.hand[:A.HAND]):
            index[h + i] = where.get(iid, -1)
        b = INDEX_FIELDS["bf"][0]
        for i, iid in enumerate(me.battlefield[:A.BF]):
            index[b + i] = where.get(iid, -1)

    # combat: attacker link ids, blockers carry the id of what they block
    atk = g.combat.attackers or {}
    atk_ids = {}
    for li, (aid, info) in enumerate(atk.items()):
        atk_ids[aid] = li
        r = where.get(aid)
        if r is not None:
            rows[r, F["attacking"]] = 1.0
            # stays blocked after its blockers leave combat, and then deals no damage
            rows[r, F["blocked"]] = float(bool(info.get("blocked") or info.get("blockers")))
            if li < L_COMBAT:
                rows[r, F["atk_id"] + li] = 1.0
        for bid in info.get("blockers", ()):
            rb = where.get(bid)
            if rb is not None:
                rows[rb, F["blocking"]] = 1.0
                if li < L_COMBAT:
                    rows[rb, F["blocks"] + li] = 1.0

    # stack: kind / mode / controller / link id; targets carry the matching bit
    for d in range(n_stack):
        so = top[d]
        r = rows[stack_base + d]
        r[F["stk_id"] + d] = 1.0
        if so.kind in STACK_KINDS:
            r[F["stk_kind"] + STACK_KINDS.index(so.kind)] = 1.0
        r[F["stk_mine"]] = float(so.controller == viewer)
        if so.kind == "spell":
            src = obj.get(so.source_instance_id)
            mode = src.chosen.get("mode") if src is not None else None
            if mode in MODE_VOCAB:
                r[F["stk_mode"] + MODE_VOCAB.index(mode)] = 1.0
        for t in so.targets or ():
            if t.get("type") == "player":
                r[F["stk_tgt_player"] + (0 if t.get("id") == viewer else 1)] = 1.0
            else:
                rt = where.get(t.get("id"))
                if rt is not None:
                    rows[rt, F["tgt_by"] + d] = 1.0

    if pend_visible:
        _decision_flags(g, pend, rows, where, atk_ids, cand_rows)

    gl = out[TOKENS_DIM:TOKENS_DIM + (ACTOR_G if actor else CRITIC_G)]
    layout = ACTOR_GLOBALS if actor else CRITIC_GLOBALS
    _write_globals(gl, layout, g, viewer)
    if actor:
        gl[layout["builder"][0]] = float(builder_progress)
        belief, remaining = bookkeeper(g, viewer)
        gl[layout["belief"][0]:layout["belief"][0] + V.N_NAMES] = belief / COUNT_SCALE
        gl[layout["unseen"][0]:layout["unseen"][0] + V.N_NAMES] = remaining / COUNT_SCALE
    else:
        gl[layout["lib_counts"][0]:layout["lib_counts"][0] + V.N_NAMES] = (
            library_counts(g) / COUNT_SCALE)
        for pid in ("p1", "p2"):
            gl[layout["ctl_" + pid][0] + V.CONTROLLER_INDEX[seat_controller(g, pid, ctl)]] = 1.0
        if scenario is not None:
            gl[layout["scenario"][0] + V.SCENARIO_INDEX[scenario]] = 1.0


def _library_tokens(g, viewer: str, opp: str, actor: bool, pk: _Packer) -> None:
    """Pack the library tokens, nearest the top first.

    The actor gets a token for every slot either seat knows something about: the card
    itself where the viewer knows it, a face-down token where only the opponent does
    (what the opponent has looked at is public). A slot inside a run the opponent
    rearranged out of the viewer's sight (`LibrarySlot.run`) carries the run's extent
    instead of a depth, and run tokens are ordered by name, never by true position.
    The critic gets the true top LIB_SLOTS with both seats' knowledge, so a committed
    scry / reorder / put-back changes its value (per-name counts alone look the same
    for every order). A token at a known depth says whose turn-draw reaches it if
    nothing else moves the library: the draws alternate, and depth parity cannot be
    read off depth / 80."""
    obj = g.objects
    n_lib = len(g.library)
    nxt = next_drawer(g)
    entries = []          # (sort key, iid or None, lo, hi, in_run, know bits)
    if actor:
        span: dict = {}
        for d, s in enumerate(g.library):
            rid = s.run.get(viewer)
            if rid:
                lo, hi = span.get(rid, (d, d))
                span[rid] = (min(lo, d), max(hi, d))
        for d, s in enumerate(g.library):
            know = (bool(s.known_by.get(viewer)), bool(s.loose_by.get(viewer)),
                    bool(s.known_by.get(opp)), bool(s.loose_by.get(opp)))
            if not any(know):
                continue
            iid = s.instance_id if (know[0] or know[1]) else None
            rid = s.run.get(viewer)
            if rid:
                lo, hi = span[rid]
                name = obj[iid].name if iid is not None else "~"
                key = (lo, 1, name, know)
            else:
                lo = hi = d
                key = (d, 0, "", know)
            entries.append((key, iid, lo, hi, bool(rid), know))
        entries.sort(key=lambda e: e[0])
        entries = entries[:LIB_SLOTS]
    else:
        for d, s in enumerate(g.library[:LIB_SLOTS]):
            know = (bool(s.known_by.get(viewer)), bool(s.loose_by.get(viewer)),
                    bool(s.known_by.get(opp)), bool(s.loose_by.get(opp)))
            entries.append((None, s.instance_id, d, d, False, know))
    if not entries:
        return
    base = pk.zone("library", [e[1] for e in entries],
                   [obj[e[1]] if e[1] is not None else None for e in entries])
    o, k = F["lib"], F["lib_know"]
    for j, (_key, _iid, lo, hi, in_run, know) in enumerate(entries[:pk.n - base]):
        r = pk.rows[base + j]
        r[o + 0] = lo / 80.0
        r[o + 4] = (n_lib - 1 - hi) / 80.0
        if in_run:
            r[o + 6] = 1.0
            r[o + 7] = (hi - lo + 1) / 8.0
        else:
            r[o + 1] = float(lo == 0)
            r[o + 2] = float(lo == 1)
            r[o + 3] = float(lo == 2)
            r[o + 5] = float(lo == n_lib - 1)
            if nxt is not None:
                r[o + (8 if (lo % 2 == 0) == (nxt == viewer) else 9)] = 1.0
        r[k:k + 4] = know


def _candidates(g, pend, pk: _Packer, index) -> list:
    """Give every candidate of the pending decision a token, fill the index map, and
    return [(token, flag_field), ...] for the candidate flags.

    Cards already on the table (hand, battlefield, stack, visible opponent hand) map
    to their existing tokens; off-table cards (Fact or Fiction reveals, overflowed
    graveyard cards, triggers waiting to be placed) get a candidate token. A library
    search shows the searcher the whole library: one library token per card name with
    its copy count, the eligible names being the candidates. ``name_card`` names map
    to name-vocabulary indices instead of tokens. Library cards the viewer knows are
    already library tokens (packed before this); any other library card a decision
    names (scry / reorder for the critic) gets a candidate token."""
    obj = g.objects
    flags: list = []
    t = pend.type
    by_name: dict = {}

    def token_for(iid) -> int:
        r = pk.where.get(iid)
        if r is not None:
            return r
        o = obj.get(iid)
        if o is None:
            return -1
        r = pk.extra(o)
        if r >= 0:
            pk.where[iid] = r
        return r

    if t == "search_library":
        for slot in g.library:
            o = obj[slot.instance_id]
            r = by_name.get(o.name)
            if r is None:
                r = by_name[o.name] = pk.extra(o, "library")
            if r >= 0:
                pk.rows[r, F["cand_count"]] += 1.0 / COUNT_SCALE
    if t in SINGLE_TYPES:
        items = single_list(g, pend)
        s0 = INDEX_FIELDS["single"][0]
        n0 = INDEX_FIELDS["name"][0]
        for k, item in enumerate(items[:A.PICK_K]):
            if t == "name_card":                  # distinct names: k < N_NAMES
                if index is not None:
                    index[n0 + k] = V.NAME_INDEX.get(item, -1)
                continue
            if t == "order_triggers":
                r = pk.extra(obj.get(item.get("source")))
                if r >= 0:
                    pk.rows[r, F["trigger"]] = 1.0
            elif t == "search_library":
                r = by_name.get(obj[item].name, -1)
            else:
                r = token_for(item)
            if index is not None:
                index[s0 + k] = r
            if r >= 0:
                flags.append((r, "cand_single"))
    a_items, b_items = compound_lists(g, pend)
    for field, items in (("a", a_items), ("b", b_items)):
        f0 = INDEX_FIELDS[field][0]
        for k, iid in enumerate(items[:A.CMP_K]):
            r = token_for(iid)
            if index is not None:
                index[f0 + k] = r
            if r >= 0:
                flags.append((r, "cand_" + field))
    if t == "fof_choose":                     # piles shown even though nothing is picked
        ctx = pend.context or {}
        for iid in list(ctx.get("pile1_ids", ())) + list(ctx.get("pile2_ids", ())):
            token_for(iid)
    return flags


def _decision_flags(g, pend, rows, where, atk_ids, cand_rows) -> None:
    """Candidate flags + the acting seat's in-progress compound arrangement."""
    ctx = pend.context or {}
    for r, field in cand_rows:
        rows[r, F[field]] = 1.0
    t = pend.type
    if t in ("choose_targets", "pay"):
        # the card whose targets or cost are being settled (a spell in hand, a
        # cycling card, the permanent whose ability it is) and the targets chosen
        cast = ctx.get("instance_id") or ctx.get("source")
        r = where.get(cast)
        if r is not None:
            rows[r, F["casting"]] = 1.0
            mode = g.objects[cast].chosen.get("mode") if ctx.get("instance_id") else None
            if mode in MODE_VOCAB:
                rows[r, F["stk_mode"] + MODE_VOCAB.index(mode)] = 1.0
        for tg in ctx.get("targets") or ():
            rt = where.get(tg.get("id"))
            if rt is not None:
                rows[rt, F["cast_tgt"]] = 1.0
    if t == "choose_text_change":
        for iid in ctx.get("change_targets", ()):
            r = where.get(iid)
            if r is not None:
                rows[r, F["txt_target"]] = 1.0
    placed_a: list = []
    placed_b: list = []
    if t == "fof_split":
        assigned = set(ctx.get("assigned", ()))
        pile2 = [i for i in ctx.get("pile2", ()) if i in assigned]
        placed_b = pile2
        placed_a = [i for i in ctx.get("revealed", ()) if i in assigned and i not in pile2]
    elif t == "fof_choose":
        placed_a = list(ctx.get("pile1_ids", ()))
        placed_b = list(ctx.get("pile2_ids", ()))
    elif t in ("scry", "reorder", "putback", "bottom", "discard", "declare_attackers",
               "declare_blockers"):
        placed_a = list(ctx.get("placed_a", ()))
        placed_b = list(ctx.get("placed_b", ()))
    for field, items in (("placed_a", placed_a), ("placed_b", placed_b)):
        for pos, iid in enumerate(items):
            r = where.get(iid)
            if r is not None:
                rows[r, F[field]] = 1.0
                rows[r, F["place_pos"]] = (pos + 1) / 8.0
    if t == "declare_blockers":
        attackers = list(ctx.get("attackers", ()))
        focus = ctx.get("focus")
        if focus is not None and 0 <= int(focus) < len(attackers):
            r = where.get(attackers[int(focus)])
            if r is not None:
                rows[r, F["focus"]] = 1.0
        for aid, blockers in (ctx.get("blocks_pending") or {}).items():
            li = atk_ids.get(aid)
            if li is None or li >= L_COMBAT:
                continue
            for bid in blockers:
                rb = where.get(bid)
                if rb is not None:
                    rows[rb, F["blocking"]] = 1.0
                    rows[rb, F["blocks"] + li] = 1.0


def encode_observation(g, viewer: str, builder_progress: float = 0.0,
                       out: np.ndarray | None = None) -> np.ndarray:
    """The actor's OBS_DIM vector for `viewer`. `out`, when given, must be a ZEROED
    float32 vector of length OBS_DIM; it is filled in place and returned."""
    if out is None:
        out = np.zeros(OBS_DIM, dtype=np.float32)
    _encode(g, viewer, True, out, builder_progress)
    return out


def seat_controller(g, pid: str, ctl: dict | None = None) -> str:
    """Who controls seat `pid`: the engine's heuristic AI (its profile, read off the
    state), else `ctl[pid]` ("learner", "past", "random", "attacker"), else the
    learner."""
    p = g.players[pid]
    if p.is_ai:
        return p.ai_profile
    return (ctl or {}).get(pid, "learner")


def encode_critic(g, ctl: dict | None = None, scenario: str | None = None) -> np.ndarray:
    """The critic's CRITIC_DIM vector: p1-oriented, both hands visible. `ctl` names
    the non-engine controller of each seat (default: the learner on both) and
    `scenario` the training scenario the game is (None: a full game)."""
    out = np.zeros(CRITIC_DIM, dtype=np.float32)
    _encode(g, "p1", False, out, ctl=ctl, scenario=scenario)
    return out
