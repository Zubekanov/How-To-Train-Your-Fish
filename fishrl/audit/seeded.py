"""Seeded bugs: one representative per class of bug that reached a long run.

Each is a context manager that patches the running code and restores it on exit, so
the benchmark needs no branch and leaves the tree untouched. `origin` names the
historical bug the seed stands for; `expect` the check that should catch it.
"""
from __future__ import annotations

import contextlib
import sys

import numpy as np

from fishrl.spaces import action_space as A


@contextlib.contextmanager
def _patched(obj, name: str, new):
    old = getattr(obj, name)
    setattr(obj, name, new)
    try:
        yield
    finally:
        setattr(obj, name, old)


@contextlib.contextmanager
def _patched_everywhere(func, wrap):
    """Replace `func` in every fishrl module that holds a reference to it (modules
    import it by name, so patching its home module alone would miss them)."""
    new = wrap(func)
    hits = [(m, k) for m in list(sys.modules.values())
            if m is not None and getattr(m, "__name__", "").startswith("fishrl.")
            for k, v in list(vars(m).items()) if v is func]
    for m, k in hits:
        setattr(m, k, new)
    try:
        yield
    finally:
        for m, k in hits:
            setattr(m, k, func)


# ── learning signal ───────────────────────────────────────────────────────────

@contextlib.contextmanager
def returns_cross_games():
    """Advantages run across game boundaries: every game in a batch is one segment."""
    from fishrl.data.buffer import RolloutBuffer
    real = RolloutBuffer.scalar

    def scalar(self, name):
        out = real(self, name)
        return np.zeros_like(out) if name == "game_id" else out

    with _patched(RolloutBuffer, "scalar", scalar):
        yield


@contextlib.contextmanager
def decided_game_unlabelled():
    """Games decided by decking are recorded with no winner."""
    from fishrl.train import collector as C
    real = C._stamp_game

    def stamp(buf, start, winner, truncated=False, deckout=False, **kw):
        return real(buf, start, None if deckout else winner, truncated=truncated,
                    deckout=deckout, **kw)

    with _patched(C, "_stamp_game", stamp):
        yield


@contextlib.contextmanager
def cap_scored_as_draw():
    """A game cut at the decision cap is scored as a draw instead of bootstrapping."""
    from fishrl.train import collector as C
    real = C._stamp_game

    def stamp(buf, start, winner, truncated=False, **kw):
        return real(buf, start, winner, truncated=False, **kw)

    with _patched(C, "_stamp_game", stamp):
        yield


# ── observation blind spots ───────────────────────────────────────────────────

@contextlib.contextmanager
def stack_targets_unseen():
    """Neither net is shown what the objects on the stack target."""
    from fishrl.obs import encoder as enc
    real = enc._encode

    def encode(g, *a, **kw):
        saved = [(so, so.targets) for so in g.stack]
        for so, _t in saved:
            so.targets = []
        try:
            return real(g, *a, **kw)
        finally:
            for so, t in saved:
                so.targets = t

    with _patched(enc, "_encode", encode):
        yield


@contextlib.contextmanager
def arrangement_unseen():
    """A compound decision's arrangement so far is not shown to the nets."""
    from fishrl.spaces.compound import CompoundBuilder

    with _patched(CompoundBuilder, "_mirror", lambda self, g, **kw: None):
        yield


# ── action space ──────────────────────────────────────────────────────────────

def _mask_wrapper(edit):
    def wrap(real):
        def atomic_mask(g, viewer, *a, **kw):
            m = real(g, viewer, *a, **kw)
            return edit(g, viewer, m)
        return atomic_mask
    return wrap


@contextlib.contextmanager
def undo_offered():
    """Choosing targets may be cancelled, returning the game to where it was."""
    from fishrl.spaces import masking

    def edit(g, viewer, m):
        if g.pending is not None and g.pending.type == "choose_targets" and g.pending.player == viewer:
            m = m.copy()
            m[A.aid("TARGET_CANCEL")] = 1
        return m

    with _patched_everywhere(masking.atomic_mask, _mask_wrapper(edit)):
        yield


@contextlib.contextmanager
def alternate_mode_withheld():
    """A modal spell's second mode is never offered."""
    from fishrl.spaces import masking
    off, size = A.block("PLAY_HAND_ALT")

    def edit(g, viewer, m):
        if m[off:off + size].any():
            m = m.copy()
            m[off:off + size] = 0
        return m

    with _patched_everywhere(masking.atomic_mask, _mask_wrapper(edit)):
        yield


@contextlib.contextmanager
def cycling_withheld():
    """Cycling a card is never offered."""
    from fishrl.spaces import masking
    off, size = A.block("CYCLE_HAND")

    def edit(g, viewer, m):
        if m[off:off + size].any():
            m = m.copy()
            m[off:off + size] = 0
        return m

    with _patched_everywhere(masking.atomic_mask, _mask_wrapper(edit)):
        yield


@contextlib.contextmanager
def end_step_stop_missing():
    """The learner is not stopped at its own end step or the opponent's."""
    from fishrl.env.driver import STOPS_MODES
    d = STOPS_MODES["default"]
    saved = {k: list(v) for k, v in d.items()}
    for k in d:
        d[k] = [s for s in d[k] if s != "end"]
    try:
        yield
    finally:
        d.update(saved)


# ── engine asymmetry ──────────────────────────────────────────────────────────

@contextlib.contextmanager
def targets_listed_p1_first():
    """Target lists put p1's permanents first, so one pick index means a different
    permanent in each seat."""
    from fishrl.forgetful_fish import engine as E
    saved = {name: spec["legal"] for name, spec in E._TARGETS.items()}

    def p1_first(real):
        def legal(g, caster):
            lst = list(real(g, caster))
            p1, p2 = g.players["p1"].battlefield, g.players["p2"].battlefield
            pos = [k for k, x in enumerate(lst) if x in p1 or x in p2]
            ordered = ([lst[k] for k in pos if lst[k] in p1] + [lst[k] for k in pos if lst[k] in p2])
            for k, x in zip(pos, ordered):
                lst[k] = x
            return lst
        return legal

    for name, spec in E._TARGETS.items():
        spec["legal"] = p1_first(saved[name])
    try:
        yield
    finally:
        for name, spec in E._TARGETS.items():
            spec["legal"] = saved[name]


SEEDED = {
    "returns_cross_games": dict(
        cm=returns_cross_games, cls="learning signal", expect="returns",
        origin="747fe50: every game in a buffer bootstrapped into the next one"),
    "decided_game_unlabelled": dict(
        cm=decided_game_unlabelled, cls="learning signal", expect="returns",
        origin="747fe50: games ended by the free-attack rule recorded winner=None"),
    "cap_scored_as_draw": dict(
        cm=cap_scored_as_draw, cls="learning signal", expect="returns",
        origin="747fe50: games cut at the decision cap scored as draws"),
    "stack_targets_unseen": dict(
        cm=stack_targets_unseen, cls="blind observation", expect="aliasing",
        origin="85dbd23: stack targets invisible to actor and critic"),
    "arrangement_unseen": dict(
        cm=arrangement_unseen, cls="blind observation", expect="aliasing",
        origin="bfba149, c0589c9: Fact or Fiction piles and builder arrangements invisible"),
    "undo_offered": dict(
        cm=undo_offered, cls="action space", expect="progress",
        origin="3ef51be: cancel actions let the policy stall instead of losing"),
    "alternate_mode_withheld": dict(
        cm=alternate_mode_withheld, cls="action space", expect="expressibility",
        origin="6653715: a line the bots play that the learner's actions cannot reach"),
    "cycling_withheld": dict(
        cm=cycling_withheld, cls="action space", expect="expressibility",
        origin="6653715: a line the bots play that the learner's actions cannot reach"),
    "end_step_stop_missing": dict(
        cm=end_step_stop_missing, cls="action space", expect="expressibility",
        origin="7a4f5a4: no stop at the own end step"),
    "targets_listed_p1_first": dict(
        cm=targets_listed_p1_first, cls="engine asymmetry", expect="seat_swap",
        origin="51e69da: p1-first target lists"),
}
