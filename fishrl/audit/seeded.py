"""Seeded bugs: representatives of each class of bug that reached a long run.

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


# ── config and plumbing ───────────────────────────────────────────────────────

def _entry_config(edit):
    """The trainer's entry point builds its Config through `edit(kwargs)` first."""
    from fishrl.audit.runs import _train_main
    TM = _train_main()

    class Edited(TM.Config):
        def __init__(self, **kw):
            edit(kw)
            super().__init__(**kw)

    return _patched(TM, "Config", Edited)


@contextlib.contextmanager
def cli_flag_dropped():
    """--critic-epochs is parsed and never reaches the config."""
    with _entry_config(lambda kw: kw.pop("critic_epochs", None)):
        yield


@contextlib.contextmanager
def cli_default_differs():
    """Started with no architecture flags, the trainer builds a model with no
    transformer layers instead of Config's."""
    from fishrl.train.config import Config

    def edit(kw):
        if kw.get("tf_layers") == Config.tf_layers:
            kw["tf_layers"] = 0

    with _entry_config(edit):
        yield


@contextlib.contextmanager
def eval_ignores_setting():
    """The inline evaluation plays under the default text-change mode whatever the
    run is set to."""
    from fishrl.eval import metrics
    real = metrics.panel_winrates

    def panel_winrates(*a, text_change_mode="guided", **kw):
        return real(*a, **kw)

    with _patched(metrics, "panel_winrates", panel_winrates):
        yield


@contextlib.contextmanager
def resume_resets_league():
    """A resumed run starts with an empty league: no past selves, no win rates."""
    from fishrl.train.pfsp import PFSPLeague

    with _patched(PFSPLeague, "load_state_dict", lambda self, state, make_nets=None: None):
        yield


# ── telemetry ─────────────────────────────────────────────────────────────────

@contextlib.contextmanager
def headline_from_last_batch():
    """The report's critic accuracy and Brier score are the last batch's, not the
    window's."""
    from fishrl.eval import metrics

    with _patched(metrics, "calib_from_sums", lambda turn_sums, bucket_sums: {}):
        yield


@contextlib.contextmanager
def choose_first_always_false():
    """The play-first rate compares the action with the wrong id and never counts one."""
    from fishrl.train import train_loop as TL

    with _patched(TL, "_CF_FIRST", -1):
        yield


@contextlib.contextmanager
def window_lost_on_restart():
    """A restart discards the open report window: its games reach no report row."""
    from fishrl.train import checkpoint as ckpt
    real = ckpt.save_checkpoint

    def save_checkpoint(path, payload):
        real(path, {k: v for k, v in payload.items() if k != "window"})

    with _patched(ckpt, "save_checkpoint", save_checkpoint):
        yield


# ── infrastructure ────────────────────────────────────────────────────────────

@contextlib.contextmanager
def shm_left_behind():
    """The collector closes without unlinking its shared memory."""
    from fishrl.train.pcollect import ParallelCollector
    real = ParallelCollector.close
    kept: list = []

    def close(self):
        kept.extend(self._pool)
        kept.append(self._ring)
        self._pool, self._ring = [], None
        real(self)

    with _patched(ParallelCollector, "close", close):
        try:
            yield
        finally:
            for block in kept:
                with contextlib.suppress(Exception):
                    block.unlink()
            kept.clear()


@contextlib.contextmanager
def dead_worker_ends_run():
    """A worker killed mid-game ends the session instead of being replaced."""
    from fishrl.train.pcollect import ParallelCollector

    def retry(self, failed):
        if failed:
            raise failed[0][4]
        return []

    with _patched(ParallelCollector, "_retry_chunks", retry):
        yield


@contextlib.contextmanager
def batch_kept_alive():
    """Every iteration's batch stays referenced: memory grows without bound."""
    from fishrl.train import train_loop as TL
    real = TL.ppo_update
    kept: list = []

    def ppo_update(batch, *a, **kw):
        kept.append(batch)
        return real(batch, *a, **kw)

    with _patched(TL, "ppo_update", ppo_update):
        try:
            yield
        finally:
            kept.clear()


SEEDED = {
    "returns_cross_games": dict(
        cm=returns_cross_games, cls="learning signal", expect="returns", scope="game",
        origin="747fe50: every game in a buffer bootstrapped into the next one"),
    "decided_game_unlabelled": dict(
        cm=decided_game_unlabelled, cls="learning signal", expect="returns", scope="game",
        origin="747fe50: games ended by the free-attack rule recorded winner=None"),
    "cap_scored_as_draw": dict(
        cm=cap_scored_as_draw, cls="learning signal", expect="returns", scope="game",
        origin="747fe50: games cut at the decision cap scored as draws"),
    "stack_targets_unseen": dict(
        cm=stack_targets_unseen, cls="blind observation", expect="aliasing", scope="game",
        origin="85dbd23: stack targets invisible to actor and critic"),
    "arrangement_unseen": dict(
        cm=arrangement_unseen, cls="blind observation", expect="aliasing", scope="game",
        origin="bfba149, c0589c9: Fact or Fiction piles and builder arrangements invisible"),
    "undo_offered": dict(
        cm=undo_offered, cls="action space", expect="progress", scope="game",
        origin="3ef51be: cancel actions let the policy stall instead of losing"),
    "alternate_mode_withheld": dict(
        cm=alternate_mode_withheld, cls="action space", expect="expressibility", scope="game",
        origin="6653715: a line the bots play that the learner's actions cannot reach"),
    "cycling_withheld": dict(
        cm=cycling_withheld, cls="action space", expect="expressibility", scope="game",
        origin="6653715: a line the bots play that the learner's actions cannot reach"),
    "end_step_stop_missing": dict(
        cm=end_step_stop_missing, cls="action space", expect="expressibility", scope="game",
        origin="7a4f5a4: no stop at the own end step"),
    "targets_listed_p1_first": dict(
        cm=targets_listed_p1_first, cls="engine asymmetry", expect="seat_swap", scope="game",
        origin="51e69da: p1-first target lists"),
    "cli_flag_dropped": dict(
        cm=cli_flag_dropped, cls="config", expect="config", scope="trainer",
        origin="5bfa3aa: a learning-rate flag that was inert on every resumed run"),
    "cli_default_differs": dict(
        cm=cli_default_differs, cls="config", expect="config", scope="trainer",
        origin="the command line silently built the flat critic in place of the entity one"),
    "eval_ignores_setting": dict(
        cm=eval_ignores_setting, cls="config", expect="config", scope="trainer",
        origin="evaluation ran under a different belief setting from training"),
    "resume_resets_league": dict(
        cm=resume_resets_league, cls="config", expect="resume", scope="trainer",
        origin="a resume reset the league"),
    "headline_from_last_batch": dict(
        cm=headline_from_last_batch, cls="telemetry", expect="telemetry", scope="trainer",
        origin="e37f82e: the last batch's calibration shown as the window's"),
    "choose_first_always_false": dict(
        cm=choose_first_always_false, cls="telemetry", expect="telemetry", scope="trainer",
        origin="fc3d9eb: choose_first compared a flat action id with 0, always false"),
    "window_lost_on_restart": dict(
        cm=window_lost_on_restart, cls="telemetry", expect="telemetry", scope="trainer",
        origin="65e1865: a restart dropped the open report window"),
    "shm_left_behind": dict(
        cm=shm_left_behind, cls="infrastructure", expect="soak", scope="process",
        origin="655182d: about 14 GB of shared memory left behind per restart"),
    "dead_worker_ends_run": dict(
        cm=dead_worker_ends_run, cls="infrastructure", expect="soak", scope="process",
        origin="79c67f0: one killed worker poisoned the pool and ended the session"),
    "batch_kept_alive": dict(
        cm=batch_kept_alive, cls="infrastructure", expect="soak", scope="process",
        origin="b50cbc3: a leak that ended in the session being killed for memory"),
}
