"""Checks that run the trainer itself: its command line, a restart, its report rows
and its worker processes.

Same contract as fishrl.audit.checks: `fn(games, seed)` returns
{"findings": Counter, "checked": int, "games": int}. The runs are tiny (a 32-wide
net, a handful of iterations) and write only to a temporary directory.

  config     the command line and deploy/*.args resolve to the config they say
  resume     a stopped or killed run, resumed, equals the run left alone, bit for bit
  telemetry  report rows, status lines and ticks recomputed from the games themselves
  soak       a killed worker, a stop with games in flight; nothing left behind
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import gc
import glob
import io
import json
import math
import os
import re
import shlex
import shutil
import signal
import sys
import tempfile
import threading
import time
from collections import Counter

import numpy as np
import torch

from fishrl.spaces import action_space as A
from fishrl.train import checkpoint as ckpt
from fishrl.train import stats as stats_io
from fishrl.train import train_loop as TL
from fishrl.train.config import Config
from fishrl.train.pfsp import stat_key

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


# ── running the trainer in this process ───────────────────────────────────────

def tiny_cfg(ckpt_dir: str, **kw) -> Config:
    base = dict(warmup_games=1, warmup_epochs=1, games_per_iter=4, minibatch=128,
                max_decisions=400, report_winrate_games=0, report_every_seconds=0.0,
                checkpoint_every_seconds=0.0, d_model=32, tf_layers=1, tf_heads=2,
                ctx_dim=64, critic_hidden=(32, 32), lr_warmup_iters=0, amp=False,
                gns_every=0, pool_frac=0.5, league_size=2, tick_every_seconds=0.0,
                archive_every_iters=0, ckpt_dir=ckpt_dir)
    base.update(kw)
    return Config(**base)


@contextlib.contextmanager
def _patched(obj, name: str, new):
    old = getattr(obj, name)
    setattr(obj, name, new)
    try:
        yield
    finally:
        setattr(obj, name, old)


@contextlib.contextmanager
def _trainer_state():
    """train() sets process-wide state (collector thresholds, the scenario seat
    mode, thread-count variables for its workers); put it back afterwards."""
    from fishrl.train.scenarios import base as scen
    gc_was, threads_was, frac_was = gc.get_threshold(), torch.get_num_threads(), scen.scenario_selfplay()
    env_was = {k: os.environ.get(k) for k in _THREAD_VARS}
    torch.set_num_threads(2)                      # a 32-wide net is slower on more
    try:
        yield
    finally:
        gc.unfreeze()
        gc.set_threshold(*gc_was)
        torch.set_num_threads(threads_was)
        scen.set_scenario_selfplay(frac_was)
        for k, v in env_was.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def run_train(cfg: Config, resume: bool = False) -> list:
    """One train() call on cfg.ckpt_dir; returns its log lines."""
    path = ckpt.latest_path(cfg.ckpt_dir)
    logs: list = []
    with _trainer_state(), contextlib.redirect_stdout(io.StringIO()):
        TL.train(cfg, TL.build_models(cfg), log=logs.append,
                 resume_path=path if resume else None, checkpoint_path=path)
    return logs


class _Crash(RuntimeError):
    """The audit's stand-in for a trainer process dying mid-iteration."""


@contextlib.contextmanager
def _interrupt(ckpt_dir: str, after: int, how: str):
    """End the run once `after` updates have finished: "stop" drops the STOP file
    the trainer honours at its next iteration, "crash" raises inside the update
    that follows (the games of that iteration are played and lost)."""
    real, n = TL.ppo_update, [0]

    def ppo_update(*a, **kw):
        if how == "crash" and n[0] == after:
            raise _Crash()
        out = real(*a, **kw)
        n[0] += 1
        if how == "stop" and n[0] == after:
            open(os.path.join(ckpt_dir, "STOP"), "w").close()
        return out

    with _patched(TL, "ppo_update", ppo_update):
        yield


def _result(findings: Counter, checked: int, games: int) -> dict:
    return {"findings": findings, "checked": checked, "games": games}


# ── config: what the command line resolves to ─────────────────────────────────

# Flags that are not meant to change the resolved config of a fresh run.
_NOT_CONFIG = {"help", "resume", "fresh", "claim", "reserve_cores", "gpu", "ckpt_dir"}
# Flags a resume must ignore: the saved weights fix these.
_FRESH_ONLY = {"d_model", "tf_layers", "tf_heads", "ctx_dim", "critic_hidden", "text_change",
               "seed"}


def _train_main():
    env_was = {k: os.environ.get(k) for k in _THREAD_VARS}
    with contextlib.redirect_stdout(io.StringIO()):
        import fishrl.train.__main__ as TM         # sets thread variables on import
    for k, v in env_was.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    return TM


class _Resolved(Exception):
    def __init__(self, cfg, kw):
        self.cfg, self.kw = cfg, kw


def _resolve(argv: list, ckpt_dir: str):
    """Run the trainer's entry point on `argv` up to the train() call. Returns
    (flat config, parser), or (None, parser) with the refusal text in parser.refusal."""
    TM = _train_main()
    os.makedirs(ckpt_dir, exist_ok=True)
    parsers: list = []
    real_parse = argparse.ArgumentParser.parse_args

    def parse_args(self, *a, **kw):
        parsers.append(self)
        return real_parse(self, *a, **kw)

    def train(cfg, models, **kw):
        raise _Resolved(cfg, kw)

    err = io.StringIO()
    flat = None
    with _patched(TM, "train", train), _patched(TM, "build_models", lambda cfg: None), \
            _patched(TM, "_N_THREADS", None), \
            _patched(argparse.ArgumentParser, "parse_args", parse_args), \
            _patched(sys, "argv", ["fishrl.train", "--ckpt-dir", ckpt_dir, *argv]), \
            contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
        try:
            TM.main()
        except _Resolved as r:
            flat = dataclasses.asdict(r.cfg)
            flat.pop("ckpt_dir")
            flat["max_seconds"] = r.kw.get("max_seconds")
            flat["resuming"] = r.kw.get("resume_path") is not None
        except SystemExit:
            pass
    parser = parsers[0]
    parser.refusal = (err.getvalue().strip().splitlines() or ["exited"])[-1]
    return flat, parser


def _perturb(action) -> list | None:
    """Arguments that give `action`'s flag a value other than its default."""
    opt = action.option_strings[-1]
    if isinstance(action, argparse.BooleanOptionalAction):
        return [next(o for o in action.option_strings if o.startswith("--no-") == bool(action.default))]
    if action.nargs == 0:
        return None if action.default else [opt]
    if action.choices:
        return [opt, next(str(c) for c in action.choices if c != action.default)]
    if action.dest == "scenario_weight":
        return [opt, "deckout=0.25"]
    if action.dest == "critic_hidden":
        return [opt, "48,24"]
    if action.type is int:
        return [opt, str((action.default or 0) + 1)]
    if action.type is float:
        return [opt, repr((action.default or 0.0) + 0.0625)]
    return [opt, "0"]


def _same(a, b) -> bool:
    if isinstance(a, float) and isinstance(b, float):
        return a == b or (math.isnan(a) and math.isnan(b))
    return a == b


def _changed(flat: dict, base: dict) -> set:
    return {k for k in flat if not _same(flat[k], base[k])}


@contextlib.contextmanager
def _env_spy(seen: list):
    """Record the settings of every game environment built while this is active."""
    from fishrl.env.aec_env import FishAEC
    from fishrl.opponents.heuristic import HeuristicMatch
    inside = ("fishrl.env", "fishrl.audit", "fishrl.train.scenarios", "fishrl.opponents")

    def spy(real):
        def init(self, *a, **kw):
            real(self, *a, **kw)
            where, f = "?", sys._getframe(1)
            while f is not None:
                mod = f.f_globals.get("__name__", "")
                if mod.startswith("fishrl.") and not mod.startswith(inside):
                    where = f"{mod.rsplit('.', 1)[-1]}.{f.f_code.co_name}"
                    break
                f = f.f_back
            seen.append((where, self.text_change_mode, self.max_decisions))
        return init

    with _patched(FishAEC, "__init__", spy(FishAEC.__init__)), \
            _patched(HeuristicMatch, "__init__", spy(HeuristicMatch.__init__)):
        yield


def check_config(games: int, seed: int) -> dict:
    """The command line and the deployed argument files resolve to the config they
    say, a resume takes its architecture from the checkpoint, and every environment
    a run builds (collection, warm-up, the inline evaluation) uses the run's
    settings."""
    from fishrl.train.scenarios import scenario_names
    findings: Counter = Counter()
    checked = 0
    root = tempfile.mkdtemp(prefix="fishrl-audit-")
    n_dir = [0]

    def fresh_dir(with_ckpt=None) -> str:
        n_dir[0] += 1
        d = os.path.join(root, f"p{n_dir[0]}")
        os.makedirs(d)
        if with_ckpt is not None:
            torch.save({"config": with_ckpt}, ckpt.latest_path(d))
        return d

    try:
        base, parser = _resolve([], fresh_dir())
        if base is None:
            findings[f"the trainer refuses to start with no flags: {parser.refusal}"] += 1
            return _result(findings, 1, 0)
        # a fresh run with no flags is Config's defaults
        default = dataclasses.asdict(Config())
        for k, v in default.items():
            if k == "ckpt_dir":
                continue
            checked += 1
            if not _same(base[k], v):
                findings[f"fresh run, no flags: {k} is {base[k]!r}, Config's default is {v!r}"] += 1
        # every flag reaches the config
        effect: dict = {}
        for action in parser._actions:
            argv = _perturb(action) if action.dest not in _NOT_CONFIG else None
            if argv is None:
                continue
            checked += 1
            flat, _p = _resolve(argv, fresh_dir())
            if flat is None:
                findings[f"fresh run: {' '.join(argv)} is refused: {_p.refusal}"[:160]] += 1
                continue
            effect[action.dest] = _changed(flat, base)
            if not effect[action.dest]:
                findings[f"fresh run: {action.option_strings[-1]} does not change the config"] += 1
        # a resume: architecture from the checkpoint, every other flag still live
        saved_cfg = Config(d_model=64, tf_layers=2, tf_heads=2, ctx_dim=128, critic_hidden=(64, 32),
                           text_change_mode="full", critic_deckout_aux=0.3, seed=7)
        rec = TL._arch_record(saved_cfg)
        rbase, _p = _resolve(["--resume"], fresh_dir(rec))
        if rbase is None:
            findings[f"resume is refused: {_p.refusal}"[:160]] += 1
        else:
            for k in TL.ARCH_KEYS + ("seed",):
                checked += 1
                want = getattr(saved_cfg, k)
                if not _same(rbase[k], want):
                    findings[f"resume: {k} is {rbase[k]!r}, the checkpoint was trained with {want!r}"] += 1
            checked += 1
            if not rbase["resuming"]:
                findings["resume: the run does not load the checkpoint"] += 1
            for action in parser._actions:
                argv = _perturb(action) if action.dest not in _NOT_CONFIG else None
                if argv is None:
                    continue
                checked += 1
                flat, _p = _resolve(["--resume", *argv], fresh_dir(rec))
                if flat is None:
                    findings[f"resume: {' '.join(argv)} is refused: {_p.refusal}"[:160]] += 1
                    continue
                moved = _changed(flat, rbase)
                if action.dest in _FRESH_ONLY and moved:
                    findings[f"resume: {action.option_strings[-1]} changes {sorted(moved)}, "
                             f"which the saved weights fix"] += 1
                if action.dest not in _FRESH_ONLY and not moved:
                    findings[f"resume: {action.option_strings[-1]} does not change the config"] += 1
        # the deployed argument files say what the config ends up as
        opts = parser._option_string_actions
        scen = set(scenario_names())
        for path in sorted(glob.glob(os.path.join(REPO, "deploy", "*.args"))):
            name = "deploy/" + os.path.basename(path)
            with open(path) as f:
                tokens = shlex.split(f.read())
            checked += 1
            flat, _p = _resolve(tokens, fresh_dir())
            if flat is None:
                findings[f"{name}: the trainer refuses these flags: {_p.refusal}"[:200]] += 1
                continue
            i = 0
            while i < len(tokens):
                action = opts.get(tokens[i].split("=", 1)[0])
                if action is None:
                    i += 1
                    continue
                if action.nargs == 0:
                    val, i = None, i + 1
                else:
                    val, i = tokens[i + 1], i + 2
                checked += 1
                if action.dest == "scenario_weight":
                    sname, _eq, w = val.partition("=")
                    if sname not in scen:
                        findings[f"{name}: --scenario-weight {sname} names no scenario"] += 1
                    elif flat["scenario_weights"].get(sname) != float(w):
                        findings[f"{name}: --scenario-weight {val} but the config has "
                                 f"{flat['scenario_weights'].get(sname)!r}"] += 1
                    continue
                fields = effect.get(action.dest, set())
                want = True if val is None else (action.type(val) if action.type else val)
                if len(fields) == 1 or val is None:
                    for k in fields:
                        if not _same(flat[k], want) and not (val is None and flat[k] is True):
                            findings[f"{name}: {tokens[i - (1 if val is None else 2)]} "
                                     f"{'' if val is None else val} but the config has {k}={flat[k]!r}"] += 1
        # a run's environments use the run's settings
        seen: list = []
        cfg = tiny_cfg(fresh_dir(), iters=1, games_per_iter=8, pool_frac=0.75, max_decisions=90,
                       text_change_mode="full", report_winrate_games=1, seed=seed)
        with _env_spy(seen):
            run_train(cfg)
        for where, mode, cap in seen:
            checked += 1
            if mode != cfg.text_change_mode:
                findings[f"an environment built in {where} has text_change_mode={mode!r}; "
                         f"the run is set to {cfg.text_change_mode!r}"] += 1
            if cap != cfg.max_decisions:
                findings[f"an environment built in {where} has max_decisions={cap}; "
                         f"the run is set to {cfg.max_decisions}"] += 1
        return _result(findings, checked, 2)
    finally:
        shutil.rmtree(root, ignore_errors=True)


# ── resume: an interrupted run continues as the uninterrupted one ─────────────

_CLOCKS = {"elapsed", "win_elapsed", "wall_time", "elapsed_h", "iters_per_h", "collect_s",
           "update_s", "book_s", "collect_frac", "book_frac"}


def _differs(x, y) -> bool:
    if isinstance(x, dict) and isinstance(y, dict):
        return set(x) != set(y) or any(_differs(x[k], y[k]) for k in x if k not in _CLOCKS)
    if isinstance(x, (list, tuple)) and isinstance(y, (list, tuple)):
        return len(x) != len(y) or any(_differs(a, b) for a, b in zip(x, y))
    if torch.is_tensor(x) or torch.is_tensor(y):
        return not (torch.is_tensor(x) and torch.is_tensor(y) and x.shape == y.shape
                    and torch.equal(x, y))
    if isinstance(x, np.ndarray) or isinstance(y, np.ndarray):
        return not np.array_equal(np.asarray(x), np.asarray(y), equal_nan=True)
    if isinstance(x, float) and isinstance(y, float):
        return not _same(x, y)
    return x != y


def check_resume(games: int, seed: int) -> dict:
    """A run stopped and resumed, and a run killed mid-iteration and resumed, end
    in the same checkpoint and the same report rows as a run left alone."""
    findings: Counter = Counter()
    checked = 0
    iters = max(4, games // 4)
    root = tempfile.mkdtemp(prefix="fishrl-audit-")
    try:
        def cfg(name):
            return tiny_cfg(os.path.join(root, name), iters=iters, seed=seed)

        run_train(cfg("straight"))
        want = ckpt.load_checkpoint(ckpt.latest_path(cfg("straight").ckpt_dir))
        want_rows = stats_io.load(cfg("straight").ckpt_dir)["reports"]
        for how in ("stop", "crash"):
            c = cfg(how)
            with _interrupt(c.ckpt_dir, iters // 2, how):
                try:
                    run_train(c)
                except _Crash:
                    pass
            at = ckpt.load_checkpoint(ckpt.latest_path(c.ckpt_dir))["done"]
            label = f"resumed after a {how}"
            checked += 1
            if at != iters // 2:
                findings[f"{how}: the checkpoint left behind is not at the last finished iteration"] += 1
            try:
                run_train(c, resume=True)
            except Exception as exc:
                findings[f"{label}: the run raised {type(exc).__name__}: {exc}"[:160]] += 1
                continue
            got = ckpt.load_checkpoint(ckpt.latest_path(c.ckpt_dir))
            for area in sorted(set(want) | set(got)):
                if area in _CLOCKS:
                    continue
                checked += 1
                if area not in want or area not in got or _differs(want[area], got[area]):
                    findings[f"{label}: '{area}' in the checkpoint differs from the uninterrupted run"] += 1
            checked += 1
            if _differs(want_rows, stats_io.load(c.ckpt_dir)["reports"]):
                findings[f"{label}: the report rows differ from the uninterrupted run"] += 1
        return _result(findings, checked, 3 * iters * 4)
    finally:
        shutil.rmtree(root, ignore_errors=True)


# ── telemetry: the report rows, recomputed from the games ─────────────────────

class _Recorder:
    """Every game the serial trainer plays and every update's own numbers, kept
    apart from the trainer's accumulators."""

    def __init__(self):
        self.iters: list = []
        self.cur: list = []

    @contextlib.contextmanager
    def recording(self):
        real_play, real_update = TL.play_spec, TL.ppo_update

        def play_spec(spec, actor, member=None, **kw):
            buf = real_play(spec, actor, member, **kw)
            steps = buf.steps
            self.cur.append({
                "kind": spec["kind"], "name": spec.get("name"), "lseat": spec.get("lseat", "p1"),
                "member": None if member is None else member.name,
                "mkind": None if member is None else member.kind,
                "winner": buf.games[0], "meta": dict(buf.meta[0]), "T": len(steps),
                "actions": [int(s.action) for s in steps],
                "forced": sum(1 for s in steps if int((np.asarray(s.mask) != 0).sum()) <= 1)})
            return buf

        def ppo_update(batch, *a, **kw):
            keep = batch["valid"] > 0
            p = ((batch["seat_sign"][keep] * batch["value"][keep]).double().cpu() + 1.0) * 0.5
            y = batch["y_p1"][keep].double().cpu()
            calib = (int(keep.sum()), float(((p - y) ** 2).sum()),
                     float(((p > 0.5).double() == y).double().sum()))
            stats = real_update(batch, *a, **kw)
            self.iters.append({"games": self.cur, "stats": dict(stats), "calib": calib})
            self.cur = []
            return stats

        self.cur = []                       # games of an iteration a crash cut short
        with _patched(TL, "play_spec", play_spec), _patched(TL, "ppo_update", ppo_update):
            yield


_LOSS_KEYS = ("policy_loss", "critic_loss", "entropy", "approx_kl", "clip_frac",
              "grad_norm_actor", "grad_norm_critic")


def _ratio(num, den):
    return (num / den) if den else None


def _expected_row(window: list, games_before: int) -> dict:
    """The report row for `window` (iteration records), from the raw games."""
    from fishrl.train.pfsp import HEURISTIC_KINDS
    G = [g for it in window for g in it["games"]]
    n = len(G)
    scen = [g for g in G if g["kind"] == "scenario"]
    full = [g for g in G if g["kind"] != "scenario"]
    mirror = [g for g in G if g["kind"] == "self"]
    pool = [g for g in G if g["kind"] in ("opponent", "heuristic")]
    past = [g for g in pool if g["mkind"] == "self"]

    def decided(gs):
        return [g for g in gs if g["winner"] in ("p1", "p2")]

    T = sum(g["T"] for g in G)
    first, second = A.aid("PLAY_ORDER", 0), A.aid("PLAY_ORDER", 1)
    acts = [a for g in G for a in g["actions"]]
    cf1, cf2 = acts.count(first), acts.count(second)
    played = [g for g in decided(mirror) if g["meta"].get("first")]
    settled = [g for g in decided(full) if not g["meta"]["truncated"]]
    row = {
        "iters": len(window), "games": n, "games_done": games_before + n, "transitions": T,
        "dec_per_game": _ratio(sum(g["T"] for g in full), len(full)),
        "scen_dec_per_game": _ratio(sum(g["T"] for g in scen), len(scen)),
        "trunc_rate": _ratio(sum(1 for g in G if g["meta"]["truncated"]), n),
        "draw_rate": _ratio(sum(1 for g in G if not g["meta"]["truncated"] and g["winner"] is None), n),
        "mirror_p1_wr": _ratio(sum(1 for g in decided(mirror) if g["winner"] == "p1"),
                               len(decided(mirror))),
        "forced_dec_frac": _ratio(sum(g["forced"] for g in G), T),
        "deckout_frac": _ratio(sum(1 for g in settled if g["meta"].get("deckout")), len(settled)),
        "turns_per_game": _ratio(sum(g["meta"].get("turns", 0) for g in full), len(full)),
        "play_n": len(played),
        "play_wr_train": _ratio(sum(1 for g in played if g["winner"] == g["meta"]["first"]), len(played)),
        "past_n": len(decided(past)),
        "past_wr": _ratio(sum(1 for g in decided(past) if g["winner"] == g["lseat"]), len(decided(past))),
        "choose_n": cf1 + cf2, "choose_first_frac_train": _ratio(cf1, cf1 + cf2),
        "opp_self": _ratio(len(mirror), n), "opp_past": _ratio(len(past), n),
        "opp_trained": _ratio(len(mirror) + len(past), n),
        "opp_scenario": _ratio(len(scen), n),
        "scenario_mix": {k: sum(1 for g in scen if g["name"] == k) / n
                         for k in sorted({g["name"] for g in scen})},
        "scenario_wr_win": {k: [sum(1 for g in decided(scen) if g["name"] == k and g["winner"] == "p1"),
                                sum(1 for g in decided(scen) if g["name"] == k)]
                            for k in sorted({g["name"] for g in decided(scen)})},
    }
    scripted = HEURISTIC_KINDS + ("attacker", "random")
    for kind in scripted:
        vs = [g for g in pool if g["mkind"] == kind]
        row["opp_" + stat_key(kind)] = _ratio(len(vs), n)
    row["wr_train"] = {stat_key(k): [sum(1 for g in pool if g["mkind"] == k and g["winner"] == g["lseat"]),
                                     sum(1 for g in pool if g["mkind"] == k)] for k in scripted}
    for k in _LOSS_KEYS:
        vals = [it["stats"][k] for it in window if math.isfinite(it["stats"].get(k, math.nan))]
        row[k] = _ratio(sum(vals), len(vals))
    cn, csq, chit = (sum(it["calib"][j] for it in window) for j in range(3))
    row.update(critic_calib_n=cn, critic_brier=_ratio(csq, cn), critic_acc=_ratio(chit, cn))
    ln, lsq, lhit = window[-1]["calib"]
    row.update(critic_brier_batch=_ratio(lsq, ln), critic_acc_batch=_ratio(lhit, ln))
    return row


def _close(a, b) -> bool:
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(_close(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_close(x, y) for x, y in zip(a, b))
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) <= 1e-4 * max(1.0, abs(a), abs(b))
    return a == b


_RATE = re.compile(r"(\S+?)=(-?\d+\.\d+)\((\d+)\)")


def check_telemetry(games: int, seed: int) -> dict:
    """Every number in a report row, the status lines and the per-iteration ticks
    equals the same number recomputed from the games themselves. The run is killed
    once inside its first report window, so that window spans a restart."""
    findings: Counter = Counter()
    checked = 0
    n = max(3, games // 12)
    root = tempfile.mkdtemp(prefix="fishrl-audit-")
    rec = _Recorder()
    logs: list = []
    try:
        weights = {k: 0.0 for k in Config().scenario_weights} | {"fish_war": 1.0, "lethal_on_board": 1.0}

        def cfg(iters, every=1e9):
            return tiny_cfg(root, iters=iters, games_per_iter=6, seed=seed, report_every_seconds=every,
                            tick_every_seconds=1e-6, scenarios_in_pool=True, scenario_weights=weights,
                            scenario_boost=1.0, scenario_selfplay_frac=0.0)

        with rec.recording(), _interrupt(root, 2, "crash"):
            try:
                run_train(cfg(n))
            except _Crash:
                pass
        with rec.recording():
            logs += run_train(cfg(n), resume=True)       # closes the window the crash left open
        with rec.recording():
            logs += run_train(cfg(2 * n, every=0.0), resume=True)   # then a window per iteration,
                                                                    # each adding a past self to the league
        rows = stats_io.load(root)["reports"]
        status = [s for s in logs if s.startswith("[status")]
        scen_lines = {int(re.search(r"it=(\d+)", s).group(1)): s for s in logs if s.startswith("[scenario")}
        league_lines = {int(re.search(r"it=(\d+)", s).group(1)): s for s in logs if s.startswith("[league")}

        checked += 2
        if sum(r["iters"] for r in rows) != len(rec.iters):
            findings["report rows: their iterations do not add up to the iterations run"] += 1
        if sum(r["games"] for r in rows) != sum(len(it["games"]) for it in rec.iters):
            findings["report rows: their games do not add up to the games played"] += 1
        prev = 0
        tally: dict = {}                                 # league member -> [learner wins, decided games]
        for i, row in enumerate(rows):
            window = rec.iters[prev:row["it"]]
            before = sum(len(it["games"]) for it in rec.iters[:prev])
            prev = row["it"]
            if not window:
                continue
            want = _expected_row(window, before)
            for k, v in want.items():
                checked += 1
                if k not in row:
                    findings[f"report row: {k} is missing"] += 1
                elif not _close(row[k], v):
                    findings[f"report row: {k} is not what the games give"] += 1
            # the lines a person reads
            line = status[i] if i < len(status) else ""
            m = re.search(r"it=(\d+) \(\+(\d+),.*? T=(\d+)\].*? games=(\d+) ", line)
            checked += 1
            if not m or (int(m.group(2)), int(m.group(3)), int(m.group(4))) != (
                    want["iters"], want["transitions"], want["games"]):
                findings["[status] line: iterations, T or games is not what the games give"] += 1
            sline = scen_lines.get(row["it"], "")
            for name, rate, cnt in _RATE.findall(sline.split("| wr ")[-1].split(" | ")[0] if "| wr " in sline else ""):
                checked += 1
                w, g = want["scenario_wr_win"].get(name, [0, 0])
                if int(cnt) != g or not g or abs(float(rate) - w / g) > 0.006:
                    findings["[scenario] line: a win rate or its (n) is not this window's"] += 1
            for it in window:
                for g in it["games"]:
                    if g["kind"] in ("opponent", "heuristic") and g["winner"] in ("p1", "p2"):
                        t = tally.setdefault(g["member"], [0, 0])
                        t[0] += g["winner"] == g["lseat"]
                        t[1] += 1
            lline = league_lines.get(row["it"], "")
            for name, rate, cnt in _RATE.findall(lline.split(" | ")[-1]):
                w, g = tally.get(name, [0, 0])
                if not int(cnt):
                    continue
                checked += 1
                if int(cnt) != g:
                    findings["[league] line: the (n) beside a win rate is not the games decided against it"] += 1
                elif abs(float(rate) - w / g) > 0.006:
                    findings["[league] line: the win rate beside (n) is not the rate over those n games"] += 1
        # per-iteration ticks
        with open(os.path.join(root, "ticks.json")) as f:
            ticks = {t["it"]: t for t in json.load(f)["ticks"]}
        for i, it in enumerate(rec.iters, 1):
            checked += 1
            t = ticks.get(i)
            if t is None:
                findings["ticks: an iteration has no tick"] += 1
            elif (t["T"], t["games"]) != (sum(g["T"] for g in it["games"]), len(it["games"])) \
                    or not _close(t["policy_loss"], it["stats"]["policy_loss"]):
                findings["ticks: T, games or policy_loss is not that iteration's"] += 1
        return _result(findings, checked, sum(len(it["games"]) for it in rec.iters))
    finally:
        shutil.rmtree(root, ignore_errors=True)


# ── soak: the worker processes ────────────────────────────────────────────────

def _children() -> list:
    """Live child processes of this one, as (pid, command line)."""
    out = []
    me = os.getpid()
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            with open(f"/proc/{d}/stat") as f:
                stat = f.read()
            ppid, state = int(stat.rsplit(")", 1)[1].split()[1]), stat.rsplit(")", 1)[1].split()[0]
            if ppid != me or state == "Z":
                continue
            with open(f"/proc/{d}/cmdline") as f:
                out.append((int(d), f.read().replace("\0", " ")))
        except (OSError, ValueError, IndexError):
            continue
    return out


def _workers() -> list:
    return [pid for pid, cmd in _children() if "resource_tracker" not in cmd]


def _own_shm() -> list:
    try:
        return sorted(f for f in os.listdir("/dev/shm") if f.startswith(f"fishrl_{os.getpid()}_"))
    except OSError:
        return []


def _rss_mb() -> float:
    """This process's private memory (shared-memory pages left out: the result
    pool's are touched for the first time over a run's opening iterations)."""
    gc.collect()
    with contextlib.suppress(Exception):          # freed heap back to the system first
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("RssAnon:"):
                return int(line.split()[1]) / 1024.0
    return 0.0


def _shm_fds() -> int:
    n = 0
    for fd in os.listdir("/proc/self/fd"):
        with contextlib.suppress(OSError):
            n += os.readlink(f"/proc/self/fd/{fd}").startswith("/dev/shm/fishrl_")
    return n


LEAK_MB_PER_ITER = 8.0


def check_soak(games: int, seed: int) -> dict:
    """A run on worker processes survives a worker killed mid-game, and when it
    ends (normally, or stopped with games in flight) it leaves no worker process,
    no shared memory, no open files and no temporary files behind. The floor of
    its private memory does not rise by more than LEAK_MB_PER_ITER an iteration
    (slower leaks need a longer run than this)."""
    findings: Counter = Counter()
    checked = 0
    if not sys.platform.startswith("linux"):
        return _result(findings, 0, 0)
    from fishrl.train import pcollect
    import multiprocessing
    iters = max(12, games // 4)
    root = tempfile.mkdtemp(prefix="fishrl-audit-")
    played = 0
    fds_after: list = []
    try:
        for mode in ("worker killed", "stopped mid-flight"):
            d = os.path.join(root, mode.split()[0])
            cfg = tiny_cfg(d, iters=iters, seed=seed, collect_workers=2, report_every_seconds=1e9,
                           collect_stream=mode != "worker killed",
                           pipeline_collect=mode != "worker killed")
            cols: list = []
            rss: list = []
            real_init, real_update = pcollect.ParallelCollector.__init__, TL.ppo_update
            real_submit, submits = pcollect.ParallelCollector.submit, [0]

            def init(self, *a, **kw):
                real_init(self, *a, **kw)
                cols.append(self)

            def kill_one():
                procs = list((getattr(cols[-1]._ex, "_processes", None) or {}).values())
                if procs:
                    os.kill(procs[0].pid, signal.SIGKILL)

            def submit(self, *a, **kw):
                out = real_submit(self, *a, **kw)
                submits[0] += 1
                if submits[0] == 3 and mode == "worker killed":
                    threading.Timer(0.3, kill_one).start()        # while this set's games are being played
                return out

            def ppo_update(*a, **kw):
                out = real_update(*a, **kw)
                rss.append(_rss_mb())
                if len(rss) == 3 and mode != "worker killed":
                    open(os.path.join(d, "STOP"), "w").close()
                return out

            err = None
            with _patched(pcollect.ParallelCollector, "__init__", init), \
                    _patched(pcollect.ParallelCollector, "submit", submit), \
                    _patched(TL, "ppo_update", ppo_update):
                try:
                    run_train(cfg)
                except Exception as exc:
                    err = exc
            done = ckpt.load_checkpoint(ckpt.latest_path(d)) if os.path.exists(ckpt.latest_path(d)) else {}
            played += int(done.get("games_done", 0))
            checked += 6
            if err is not None:
                findings[f"{mode}: the run ended with {type(err).__name__}: {err}"[:160]] += 1
            elif mode == "worker killed":
                if done.get("done") != iters or done.get("games_done") != iters * cfg.games_per_iter:
                    findings["worker killed: the run did not finish every iteration with every game"] += 1
                if done.get("game_errors"):
                    findings["worker killed: games were skipped"] += 1
                if cols and cols[-1]._gen < 2:
                    findings["worker killed: the worker pool was never rebuilt (did the kill land?)"] += 1
                # the lowest reading of the last third against the middle third's: a
                # batch that is larger than its neighbours lifts single readings only
                tail = rss[3:]
                third = len(tail) // 3
                if third and (min(tail[-third:]) - min(tail[third:2 * third])) / third > LEAK_MB_PER_ITER:
                    findings[f"memory grows by more than {LEAK_MB_PER_ITER:.0f} MB per iteration"] += 1
            elif done.get("done") != 3:
                findings["stopped mid-flight: the checkpoint is not at the iteration the stop landed on"] += 1
            deadline = time.monotonic() + 20.0
            while _workers() and time.monotonic() < deadline:
                multiprocessing.active_children()                 # reaps the ones that have exited
                time.sleep(0.2)
            left = _workers()
            if left:
                findings[f"{mode}: worker processes outlive the run"] += 1
                for pid in left:
                    with contextlib.suppress(OSError):
                        os.kill(pid, signal.SIGKILL)
            shm = _own_shm()
            if shm:
                findings[f"{mode}: shared memory is left behind"] += 1
                from multiprocessing import shared_memory
                for name in shm:
                    with contextlib.suppress(Exception):
                        blk = shared_memory.SharedMemory(name=name)
                        blk.close()
                        blk.unlink()
            cols.clear()
            gc.collect()
            fds_after.append(len(os.listdir("/proc/self/fd")))
            # the first run opens what the process keeps for life (the resource
            # tracker's pipe, a GPU driver handle); a second run adds to it only by leaking
            if _shm_fds() or (len(fds_after) > 1 and fds_after[-1] > fds_after[0] + 4):
                findings[f"{mode}: files are left open"] += 1
            if glob.glob(os.path.join(d, "*.tmp")):
                findings[f"{mode}: temporary files are left in the checkpoint directory"] += 1
        return _result(findings, checked, played)
    finally:
        shutil.rmtree(root, ignore_errors=True)


CHECKS = {"config": check_config, "resume": check_resume, "telemetry": check_telemetry,
          "soak": check_soak}
BUDGET = {"config": 2, "resume": 16, "telemetry": 36, "soak": 48}
