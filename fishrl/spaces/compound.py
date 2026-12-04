"""Env-side builders for compound (combinatorial) decisions.

The engine completes several decisions with structured arguments — an ordered
top/bottom partition (scry), a two-pile partition (Fact-or-Fiction split), a
bipartite blocker assignment, an ordered subset (putback / bottom / discard), a
full permutation (reorder), a subset (declare attackers). Rather than enumerate
those joint spaces, we accumulate them through a small shared sub-action alphabet
(``PICK_A`` / ``PICK_B`` / ``COMMIT`` / ``SHUFFLE``) and only call the engine's
completion function once the builder forms a well-formed, exactly-partitioning
argument. This keeps a single flat ``Discrete`` head + one mask, and the engine
never sees a partial/illegal call.

A builder is created when the env first encounters one of :data:`COMPOUND_TYPES`
and lives in the env (NOT in the serialized game state) until it finalizes.
"""
from __future__ import annotations

import collections

import numpy as np

from fishrl.forgetful_fish import engine as E
from fishrl.forgetful_fish.state import PendingDecision
from fishrl.spaces import action_space as A
from fishrl.spaces.candidates import (COMPOUND_TYPES as _COMPOUND_TYPES, card_key,
                                      compound_keys, compound_lists)

COMPOUND_TYPES = set(_COMPOUND_TYPES)


class CompoundBuilder:
    """Accumulates sub-actions for one compound decision, then calls the engine."""

    def __init__(self, g, player: str, ptype: str, ctx: dict):
        self.player = player
        self.ptype = ptype
        self.allow_shuffle = bool(ctx.get("allow_shuffle", False))
        # count of cards the agent must place (slots for putback, count otherwise)
        self.count = int(ctx.get("slots") or ctx.get("count") or 0)

        if ptype not in COMPOUND_TYPES:  # pragma: no cover - guarded by the env
            raise ValueError(f"not a compound decision: {ptype}")
        # The working item lists come from the shared candidate contract
        # (spaces/candidates.py) -- the encoder's pointer block reads the same lists.
        pend = PendingDecision(ptype, player, ctx)
        self.items, b_items = compound_lists(g, pend)
        # interchangeable items (two Islands to discard, two revealed copies to
        # split): only the first still-open one of each class is offered
        self.keys = compound_keys(g, pend, self.items)
        # pick order for decisions whose result is a set: list order with identical
        # items brought together, so a forward-only pass builds each set one way
        self.seq = _grouped(self.keys, min(len(self.items), A.CMP_K))
        self.pos = {i: p for p, i in enumerate(self.seq)}
        self.rank = _ranks(self.keys, self.seq)
        if ptype == "declare_blockers":
            self.attackers = b_items
            self.attacker_keys = [card_key(g.objects[a]) if g is not None and a in g.objects
                                  else ("iid", a) for a in b_items]
            self.aseq = _grouped(self.attacker_keys, min(len(b_items), A.CMP_K))
            self.apos = {j: p for p, j in enumerate(self.aseq)}

        # builder accumulators
        self.top: list[str] = []          # scry
        self.bottom: list[str] = []       # scry
        self.order: list[str] = []        # reorder / putback / bottom / discard
        self.pile2: list[str] = []        # fof_split (pile1 = the remainder)
        self.assigned: set[str] = set()   # scry / fof_split placement tracking
        self.attacking: list[str] = []    # declare_attackers
        self.blocks: dict[str, list] = {}  # declare_blockers: attacker_id -> [blocker_id]
        self.sel_attacker: int | None = None
        self.used_blockers: set[int] = set()

    # ── masking ────────────────────────────────────────────────────────────
    def mask(self) -> np.ndarray:
        m = np.zeros(A.N, dtype=np.int8)
        n = min(len(self.items), A.CMP_K)
        t = self.ptype
        if t == "scry":
            for i in range(n):
                if self.items[i] not in self.assigned:
                    m[A.aid("PICK_A", i)] = 1   # to top
                    m[A.aid("PICK_B", i)] = 1   # to bottom
        elif t == "reorder":
            for i in range(n):
                if self.items[i] not in self.order:
                    m[A.aid("PICK_A", i)] = 1
            if self.allow_shuffle and not self.order:
                m[A.aid("SHUFFLE")] = 1
        elif t in ("putback", "bottom"):
            for i in range(n):
                if self.items[i] not in self.order:
                    m[A.aid("PICK_A", i)] = 1
        elif t == "discard":
            # A discard is a set: picks go forward through the pick order, leaving
            # enough cards after each to finish, so one set is one sequence of picks.
            start = self.pos[self.items.index(self.order[-1])] + 1 if self.order else 0
            last = n - (self.count - len(self.order))
            for p in range(start, last + 1):
                m[A.aid("PICK_A", self.seq[p])] = 1
        elif t == "declare_attackers":
            # ADD only (no toggle-off to oscillate on), forward through the pick
            # order: a set of attackers is one sequence of picks.
            start = self.pos[self.items.index(self.attacking[-1])] + 1 if self.attacking else 0
            for p in range(start, n):
                m[A.aid("PICK_A", self.seq[p])] = 1
            m[A.aid("COMMIT")] = 1
        elif t == "declare_blockers":
            # Focusing an attacker (PICK_B) commits to blocking it: the next action
            # assigns a blocker. Focus moves forward through the attackers' pick
            # order, to the first of each class of identical attackers, and only to
            # one that has a blocker to take (see _open_blockers), so an assignment
            # has one way of being built.
            sel = self.sel_attacker
            unfinished = sel is not None and (not self.blocks.get(self.attackers[sel])
                                              or self._behind(sel))
            if sel is not None:
                for i in self._open_blockers(sel):
                    m[A.aid("PICK_A", i)] = 1
            if not unfinished:
                seen = set()
                for p in range(0 if sel is None else self.apos[sel] + 1, len(self.aseq)):
                    j = self.aseq[p]
                    if self.attacker_keys[j] not in seen and self._open_blockers(j):
                        m[A.aid("PICK_B", j)] = 1
                    seen.add(self.attacker_keys[j])
                m[A.aid("COMMIT")] = 1
        elif t == "fof_split":
            # Cards are assigned in pick order, one class of identical cards at a
            # time: its pile-1 copies first, then its pile-2 copies. The piles are
            # interchangeable, so while every class so far is split evenly, pile 2
            # may not take more copies of the next one than pile 1 has. A split then
            # has one way of being built.
            p = next((q for q in range(n) if self.items[self.seq[q]] not in self.assigned), None)
            if p is not None:
                i = self.seq[p]
                k1, k2, left = self._class_counts(p)
                if k2 == 0:
                    m[A.aid("PICK_A", i)] = 1   # pile 1
                if k2 > 0 or not self._even_so_far(p) or left <= k1:
                    m[A.aid("PICK_B", i)] = 1   # pile 2
        if self.keys is not None and t != "fof_split":
            self._dedupe(m, n, both=t == "scry")
        return m

    def _same(self, p: int, q: int) -> bool:
        """Whether pick-order positions p and q hold identical items."""
        return self.keys is not None and self.keys[self.seq[p]] == self.keys[self.seq[q]]

    def _class_counts(self, p: int) -> tuple:
        """For the class of the fof_split item at pick-order position p: copies in
        pile 1, copies in pile 2, and copies not yet assigned (this one included)."""
        k1 = k2 = left = 0
        for q in range(len(self.seq)):
            if q != p and not self._same(p, q):
                continue
            iid = self.items[self.seq[q]]
            if iid not in self.assigned:
                left += 1
            elif iid in self.pile2:
                k2 += 1
            else:
                k1 += 1
        return k1, k2, left

    def _even_so_far(self, p: int) -> bool:
        """Whether every class before position p's has as many copies in pile 2 as
        in pile 1 (the piles cannot yet be told apart)."""
        q = 0
        while q < p and not self._same(p, q):
            k1, k2, _left = self._class_counts(q)
            if k1 != k2:
                return False
            q += k1 + k2
        return True

    def _twin_ranks(self, j: int) -> tuple:
        """(classes of attacker j's blockers so far, classes of the blockers of the
        identical attacker before it in pick order; None when there is none)."""
        rank = lambda ids: [self.rank[self.items.index(b)] for b in ids]   # noqa: E731
        mine = rank(self.blocks.get(self.attackers[j]) or [])
        p = self.apos[j]
        if p == 0 or self.attacker_keys[self.aseq[p - 1]] != self.attacker_keys[j]:
            return mine, None
        return mine, rank(self.blocks.get(self.attackers[self.aseq[p - 1]]) or [])

    def _behind(self, j: int) -> bool:
        """Whether attacker j's blockers so far are only the start of its twin's."""
        mine, twin = self._twin_ranks(j)
        return twin is not None and len(mine) < len(twin) and mine == twin[:len(mine)]

    def _open_blockers(self, j: int) -> list:
        """Free blockers attacker j may take next. Identical attackers are
        interchangeable, so their blocker sequences are built in non-decreasing order
        (by class, in pick order): swapping two of them is not a second assignment.
        A blocker that only matches the twin's is offered when the rest can still
        match or pass it."""
        free = [i for i in self.seq if i not in self.used_blockers]
        if not self._behind(j):
            return free
        mine, twin = self._twin_ranks(j)
        k = len(mine)
        out = []
        for i in free:
            r = self.rank[i]
            if r > twin[k] or (r == twin[k] and _can_follow(
                    [self.rank[x] for x in free if x != i], twin[k + 1:])):
                out.append(i)
        return out

    def _dedupe(self, m, n: int, both: bool) -> None:
        """Keep PICK_A (and PICK_B when it addresses the same item) on the first open
        item of each interchangeable class. Blockers' PICK_B selects an attacker, a
        forward-only focus, so it is left alone."""
        seen = set()
        for i in range(n):
            a = A.aid("PICK_A", i)
            if not m[a]:
                continue
            k = self.keys[i]
            if k in seen:
                m[a] = 0
                if both:
                    m[A.aid("PICK_B", i)] = 0
            seen.add(k)

    def _mirror(self, g, *, a=None, b=None, last=None, focus=None, blocks=None) -> None:
        """Mirror the in-progress arrangement into the pending context so the
        observation encoders can see it (the fof_split pending has its own mirror
        below via the engine's update_fof_split). Env-owned keys the engine never
        reads; cheap plain-list writes."""
        if g is None or g.pending is None or g.pending.context is None:
            return
        ctx = g.pending.context
        if a is not None: ctx["placed_a"] = list(a)
        if b is not None: ctx["placed_b"] = list(b)
        if last is not None: ctx["last_placed"] = last
        if focus is not None: ctx["focus"] = focus
        if blocks is not None: ctx["blocks_pending"] = {k: list(v) for k, v in blocks.items()}

    # ── feeding sub-actions ──────────────────────────────────────────────────
    def feed(self, g, action: int) -> bool:
        """Apply one sub-action. Returns True iff the builder finalized (and the
        engine has been advanced); False if it merely accumulated."""
        name, i = A.decode(action)
        t = self.ptype
        if t == "scry":
            iid = self.items[i]
            if name == "PICK_A":
                self.top.append(iid)
            else:
                self.bottom.append(iid)
            self.assigned.add(iid)
            if len(self.assigned) == len(self.items):
                return self._finalize(E.complete_scry(g, self.player, self.top, self.bottom))
            self._mirror(g, a=self.top, b=self.bottom, last=iid)
            return False
        if t == "reorder":
            if name == "SHUFFLE":
                return self._finalize(E.complete_reorder(g, self.player, [], shuffle=True))
            self.order.append(self.items[i])
            if len(self.order) == len(self.items):
                return self._finalize(E.complete_reorder(g, self.player, self.order))
            self._mirror(g, a=self.order, last=self.items[i])
            return False
        if t in ("putback", "bottom", "discard"):
            self.order.append(self.items[i])
            if len(self.order) >= self.count:
                if t == "putback":
                    return self._finalize(E.complete_putback(g, self.player, self.order))
                if t == "bottom":
                    return self._finalize(E.bottom_cards(g, self.player, self.order))
                return self._finalize(E.discard_to_hand_size(g, self.player, self.order))
            self._mirror(g, a=self.order, last=self.items[i])
            return False
        if t == "declare_attackers":
            if name == "COMMIT":
                return self._finalize(E.declare_attackers(g, self.player, self.attacking))
            iid = self.items[i]
            if iid not in self.attacking:        # add-only (the mask never re-offers a chosen one)
                self.attacking.append(iid)
                self._mirror(g, a=self.attacking, last=iid)
            return False
        if t == "declare_blockers":
            if name == "COMMIT":
                return self._finalize(E.declare_blockers(g, self.player, self.blocks))
            if name == "PICK_B":
                self.sel_attacker = i
                self._mirror(g, focus=i)
                return False
            if name == "PICK_A" and self.sel_attacker is not None:
                attacker = self.attackers[self.sel_attacker]
                self.blocks.setdefault(attacker, []).append(self.items[i])
                self.used_blockers.add(i)
                self._mirror(g, a=[self.items[k] for k in self.used_blockers],
                             last=self.items[i], blocks=self.blocks)
            return False
        if t == "fof_split":
            iid = self.items[i]
            if name == "PICK_B":
                self.pile2.append(iid)
            self.assigned.add(iid)
            if len(self.assigned) == len(self.items):
                p1 = [x for x in self.items if x not in self.pile2]
                return self._finalize(E.complete_fof_split(g, self.player, p1, self.pile2))
            # Mirror the live arrangement into the pending context (the engine's own
            # in-progress API + an env-owned `assigned` key) so the feature encoders
            # can see the piles FORMING — without this, critic V is provably flat
            # across the five PICK toggles and GAE hands every toggle the same
            # advantage (measured 2026-08-26; the 0-5 degenerate-split pathology).
            E.update_fof_split(g, self.player, self.pile2)
            g.pending.context["assigned"] = list(self.assigned)
            return False
        return False  # pragma: no cover

    def autofinalize(self, g) -> bool:
        """Resolve a builder that has NO legal sub-action — only `scry`/`reorder`
        on an empty library (deck-out), where there are zero cards to arrange.
        Completing with empty arguments is the correct no-op; the env calls this so
        the agent is never handed an empty action mask (which would otherwise make
        the masked softmax uniform and let an illegal action be sampled)."""
        if self.ptype == "scry":
            return self._finalize(E.complete_scry(g, self.player, [], []))
        if self.ptype == "reorder":
            return self._finalize(E.complete_reorder(g, self.player, []))
        raise RuntimeError(f"cannot autofinalize a {self.ptype} builder with an empty mask")

    def progress(self) -> float:
        """Fraction of this compound decision already specified (0..1)."""
        n = len(self.items) or 1
        t = self.ptype
        if t in ("scry", "fof_split"):
            return len(self.assigned) / n
        if t == "reorder":
            return len(self.order) / n
        if t in ("putback", "bottom", "discard"):
            return len(self.order) / (self.count or 1)
        if t == "declare_blockers":
            return len(self.used_blockers) / n
        if t == "declare_attackers":
            return len(self.attacking) / n
        return 0.0

    @staticmethod
    def _finalize(ok: bool) -> bool:
        if not ok:
            raise RuntimeError("compound completion rejected by engine — malformed builder")
        return True


def _grouped(keys, n: int) -> list:
    """Indices 0..n-1 in list order, except that each item follows the earlier items
    identical to it (same key)."""
    if keys is None:
        return list(range(n))
    first: dict = {}
    for i in range(n):
        first.setdefault(keys[i], i)
    return sorted(range(n), key=lambda i: (first[keys[i]], i))


def _ranks(keys, seq: list) -> dict:
    """Item index -> its class's place in pick order (identical items share one)."""
    if keys is None:
        return {i: p for p, i in enumerate(seq)}
    first: dict = {}
    return {i: first.setdefault(keys[i], p) for p, i in enumerate(seq)}


def _can_follow(free: list, target: list) -> bool:
    """Whether blockers of the classes in `free` can spell a sequence that is not
    below `target` (matching it throughout, or passing it at some place)."""
    left = collections.Counter(free)
    for r in target:
        if any(c and f > r for f, c in left.items()):
            return True
        if not left[r]:
            return False
        left[r] -= 1
    return True
