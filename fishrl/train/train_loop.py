"""Orchestration: critic warmup, then iterate {collect, PPO update}.

Logging is consolidated: rather than a line per iteration, `train` accumulates the
per-iter losses and emits ONE status line every `cfg.report_every_seconds` (default
hourly) plus a final line. Each status line carries the window-mean losses, critic
calibration, game telemetry and (optionally) win-rates vs the frozen-self / random /
attacker / heuristic anchors.
"""
from __future__ import annotations

import copy
import json
import math
import gc
import os
import platform
import signal
import time
from dataclasses import dataclass

import numpy as np
import torch

from fishrl.data.buffer import RolloutBuffer
from fishrl.eval.metrics import TURN_BUCKETS, TURN_MAX
from fishrl.models import device_of
from fishrl.models.estimators import Critic
from fishrl.models.policy import MaskedActor
from fishrl.obs import encoder as E
from fishrl.train import checkpoint as ckpt
from fishrl.train import stackprof
from fishrl.train import stats as stats_io
from fishrl.train import sysstats
from fishrl.train.collector import (
    actor_act_fn,
    collect_games,
    collect_heuristic_games,
    collect_vs_opponent,
    fill_critic_values,
)
from fishrl.train.config import Config
from fishrl.train.pfsp import SCRIPTED_KINDS, PFSPLeague
from fishrl.train.ppo import make_optimizers, ppo_update, set_lr
from fishrl.spaces import action_space as A

# The two PLAY_ORDER action ids (0=play first, 1=draw first): the window
# choose-first telemetry counts the policy's own roll-winner choices over the
# full training population (see the gwin cf_* keys).
_CF_FIRST = A.aid("PLAY_ORDER", 0)
_CF_SECOND = A.aid("PLAY_ORDER", 1)


@dataclass
class Models:
    actor: MaskedActor
    critic: Critic


NETS = ("actor", "critic")

# Config keys that define the network shapes and the observation contract: saved in
# every checkpoint and read back by config_from_checkpoint.
ARCH_KEYS = ("d_model", "tf_layers", "tf_heads", "ctx_dim", "critic_hidden",
             "text_change_mode", "critic_deckout_aux")


def make_actor(cfg: Config) -> MaskedActor:
    return MaskedActor(d=cfg.d_model, layers=cfg.tf_layers, heads=cfg.tf_heads,
                       ctx_dim=cfg.ctx_dim).to(cfg.device)


def build_models(cfg: Config) -> Models:
    torch.manual_seed(cfg.seed)
    critic = Critic(d=cfg.d_model, layers=cfg.tf_layers, heads=cfg.tf_heads,
                    ctx_dim=cfg.ctx_dim, hidden=tuple(cfg.critic_hidden)).to(cfg.device)
    return Models(make_actor(cfg), critic)


def _arch_record(cfg: Config) -> dict:
    rec = {k: getattr(cfg, k) for k in ARCH_KEYS}
    rec["critic_hidden"] = list(cfg.critic_hidden)
    return rec | {"seed": cfg.seed, "layout_id": E.LAYOUT_ID}


def check_layout(cd: dict) -> None:
    """Refuse weights trained against a different observation layout."""
    saved = cd.get("layout_id")
    if saved != E.LAYOUT_ID:
        raise ValueError(f"checkpoint observation layout {saved!r} != this build's "
                         f"{E.LAYOUT_ID!r}; the weights do not fit this encoder")


def config_from_checkpoint(cd: dict, **overrides) -> Config:
    """Rebuild a Config from a checkpoint's saved `config` dict. This is the ONE
    place that knows the checkpoint -> architecture mapping; every loader (train
    resume, eval panels, serve) goes through it. `overrides` win over the saved
    values -- for the RUNTIME knobs (device, iters, pool_frac, ...)."""
    check_layout(cd)
    kw = {k: cd[k] for k in ARCH_KEYS}
    kw["critic_hidden"] = tuple(kw["critic_hidden"])
    kw["seed"] = cd.get("seed", 0)
    kw.update(overrides)
    return Config(**kw)


def _snapshot(m: Models) -> Models:
    """Frozen (eval-mode, grad-free) deep copy used as the 'vs frozen self' anchor."""
    s = copy.deepcopy(m)
    for n in NETS:
        net = getattr(s, n)
        net.eval()
        for p in net.parameters():
            p.requires_grad_(False)
    return s


def _model_state(m: Models) -> dict:
    return {n: getattr(m, n).state_dict() for n in NETS}


def _load_model_state(m: Models, state: dict) -> None:
    for n in NETS:
        getattr(m, n).load_state_dict(state[n])


def _harvest_count(entry: list, game_winners: list, lseat: str) -> None:
    """Fold one pool game's outcome(s) into a wr_train [wins, games] entry under
    the EVAL convention (metrics.py): every game counts in the denominator --
    draws and decision-cap truncations included (winner None) -- and only a
    strict decision for the learner's seat counts as a win. This is what lets
    the eval service pool these with its own top-up games into one estimate."""
    entry[1] += len(game_winners)
    entry[0] += sum(1 for w in game_winners if w == lseat)


def _rng_state(device: str) -> dict:
    rng = {"torch": torch.get_rng_state(), "numpy": np.random.get_state()}
    if str(device).startswith("cuda") and torch.cuda.is_available():
        rng["cuda"] = torch.cuda.get_rng_state_all()
    return rng


def _set_rng_state(rng: dict) -> None:
    # .cpu(): resume loads the payload with map_location=cfg.device, which on a
    # --gpu resume moves EVERY tensor to CUDA -- including these RNG states, and
    # torch requires CPU ByteTensors here ("RNG state must be a torch.ByteTensor").
    # On a CPU resume .cpu() returns the same tensor, so the ODROID path is untouched.
    torch.set_rng_state(rng["torch"].cpu())
    np.random.set_state(rng["numpy"])
    if "cuda" in rng and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in rng["cuda"]])


def train(cfg: Config, models: Models | None = None, log=print,
          max_seconds: float | None = None, resume_path: str | None = None,
          checkpoint_path: str | None = None) -> Models:
    """Run warmup + PPO self-play. If `max_seconds` is set, stop once that wall-clock
    budget is spent (cfg.iters is then just an upper cap) -- this is how fixed-wall-
    clock head-to-heads are run. The entropy schedule anneals over the budget (by
    elapsed fraction) rather than over iters so it doesn't depend on the iter count.

    Durability (opt-in via the two path kwargs; both default None so existing callers are
    unaffected):
      * `resume_path` -- if the file exists, restore models + frozen anchor + optimizers +
        RNG + the iteration counter and skip warmup, so the run continues seamlessly.
      * `checkpoint_path` -- enable periodic `latest.pt` saves (every
        cfg.checkpoint_every_seconds, cheap, no eval) + a milestone at each status report,
        and install SIGTERM/SIGINT handlers that checkpoint-then-exit gracefully. This is
        what makes the systemd service survivable; `cfg.iters <= 0` runs it indefinitely.

    Logging is consolidated into a status line emitted every cfg.report_every_seconds
    (plus a final line) -- see module docstring."""
    from fishrl.eval.metrics import (calib_from_sums, critic_metrics, jump_from_sums,
                                     panel_winrates)
    from fishrl.train.warmup import warmup
    from fishrl.train.scenarios import selfplay_mode, set_scenario_selfplay
    set_scenario_selfplay(getattr(cfg, "scenario_selfplay_frac", 0.0))
    m = models or build_models(cfg)
    opt_actor, opt_critic = make_optimizers(m.actor, m.critic, cfg)

    # Mutable run state (the resume-vs-warmup branch below sets the initial values). The
    # 'frozen self' anchor is the post-warmup policy, re-snapshot at every status report, so
    # 'vs frozen' reads as improvement over the previous report's self (>0.5 still improving).
    done = 0
    frozen_it = 0
    elapsed_offset = 0.0           # cumulative training seconds carried across restarts
    frozen: Models | None = None
    KEYS = ("policy_loss", "critic_loss", "entropy", "approx_kl", "clip_frac",
            "deckout_aux_loss", "gns_b", "gns_tr_sigma", "gns_g2", "critic_consist_loss",
            "grad_norm_actor", "grad_norm_critic", "lr_scale")
    acc = {k: 0.0 for k in KEYS}
    # finite contributions per key: a key that is NaN on some iterations (the GNS
    # probe runs every gns_every iters, a diverged loss) is averaged over the
    # iterations that produced it, not diluted by zeros over the whole window
    acc_n = {k: 0 for k in KEYS}
    win_iters = win_T = 0
    win_start_elapsed = 0.0        # total_elapsed() when this window opened (downtime-free)
    games_done = 0                 # cumulative games played over the run (checkpointed)
    # Window sums for the by-turn calibration (n/sq/hit per turn slot + per bucket).
    # The report row's critic_turn aggregates EVERY batch scored this window: one
    # batch's ~360 games are ~250 effective samples per turn cell (decisions within a
    # game share the outcome, ICC ~0.96), which reads as vertical streaks on the
    # by-turn graph; pooling the window's ~50k games removes them.
    calib_turn = np.zeros((3, TURN_MAX))
    calib_bucket = {lbl: np.zeros(3) for lbl, _lo, _hi in TURN_BUCKETS}
    # Window det-transition |dV| sums (n / sum / 1000-bin hist): the jump telemetry
    # pooled over every batch scored this report instead of the last one (2026-08-29).
    jwin = {"n": 0, "sum": 0.0, "hist": np.zeros(1000)}
    # Per-scenario WINDOW win/game counts: the [scenario] wr table used to print the
    # PFSP EMA (alpha 0.1 == ~10-game memory) beside a CUMULATIVE game count -- a
    # sampler signal masquerading as a winrate. The EMA stays the sampler's input
    # (stats scenario_wr); the printed table and scenario_wr_win are true window rates.
    scen_win: dict = {}
    # Per-window game/health telemetry (reset each report alongside the loss means):
    # game endings (truncation/draw), mirror seat balance, scenario vs full-game
    # episode lengths, forced-decision dilution, and the collect/update wall-clock split.
    GW_KEYS = ("games", "trunc", "draw",
               "mirror_dec", "mirror_p1", "scen_games", "scen_T",
               # scenario games split by seat mode (scenario_selfplay_frac):
               # decided games / p1 wins, self-play seats vs the v1.3 engine seat
               "scen_self_g", "scen_self_w", "scen_scr_g", "scen_scr_w",
               # full-population game telemetry (2026-08-29): on-the-play winrate
               # over decided MIRROR games (first_player from the game meta -- the
               # eval panel's seat-diag n=48 was the only source before), deckout
               # share of decided games, summed end turn_number, learner wr in
               # pool games vs PAST SELVES (PFSP-weighted: a training-pressure
               # gauge, not an anchor), and the policy's PLAY_ORDER choices.
               "play_dec", "play_w", "deck_g", "turn_sum",
               "past_g", "past_w", "cf_first", "cf_total",
               "forced_steps", "collect_s", "update_s", "book_s")
    gwin = {k: 0.0 for k in GW_KEYS}
    # Per-report opponent composition: games played vs each opponent category, so the
    # status line can report the proportion of TRAINED (neural) opponents -- mirror
    # self-play + frozen past-selves -- vs the scripted/engine bots (random/attacker/
    # heuristic). Reset each report alongside win_iters.
    OPP_CATS = ("self", "pastself", "heuristic", "heuristic_1_1", "heuristic_1_2",
                "heuristic_1_3", "attacker", "random")
    opp_mix = {k: 0 for k in OPP_CATS}
    # Harvested anchor win-rates: [wins, games] vs each SCRIPTED anchor this window,
    # from the pool games training plays anyway. Counted under the EVAL convention
    # (metrics.py docstring): denominator = ALL games incl. draws/truncations, wins =
    # strictly decided for the learner -- so the eval service can pool these with its
    # own top-up games into one estimate. Distinct from league.update (EMA,
    # decided-only) and from opp_mix (game counts, no outcomes).
    AWIN_KINDS = ("heuristic", "heuristic_1_1", "heuristic_1_2", "heuristic_1_3",
                  "attacker", "random")
    awin = {k: [0, 0] for k in AWIN_KINDS}
    # Near-live per-iteration ticks (fishrl.serve's SSE feed; reports stay the hourly
    # durable record). Buffered in memory, flushed to ticks.json at most every
    # cfg.tick_every_seconds; the file keeps only the newest TICK_KEEP rows. Single
    # writer + atomic replace -> readers (fishrl.serve) need no lock. Existing rows
    # are re-read at the first flush so a resume continues the ring, not resets it.
    TICK_KEEP = 2000
    ticks: list = []             # the ring, seeded from disk so resume continues it
    if checkpoint_path is not None and cfg.tick_every_seconds > 0:
        sysstats.start()         # background %cpu/%ram/%gpu sampler feeding the ticks
        try:
            with open(os.path.join(os.path.dirname(os.path.abspath(checkpoint_path)),
                                   "ticks.json")) as f:
                ticks = list(json.load(f).get("ticks", []))
        except (OSError, ValueError):
            ticks = []
    tick_pending = False         # rows appended since the last flush?
    last_tick_flush = time.perf_counter()

    def _flush_ticks() -> None:
        nonlocal tick_pending, last_tick_flush
        if checkpoint_path is None or not tick_pending:
            return
        ckpt_dir = os.path.dirname(os.path.abspath(checkpoint_path))
        path = os.path.join(ckpt_dir, "ticks.json")
        del ticks[:-TICK_KEEP]
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"schema": 1, "ticks": ticks}, f)
        ckpt.replace_with_retry(tmp, path)
        tick_pending = False
        last_tick_flush = time.perf_counter()
    scen_mix: dict = {}            # scenario games played this window (DEBUG logging only)
    # Critic calibration is scored on each batch BEFORE the update touches it (an
    # honest online held-out estimate: the critic has never seen these games). Scored
    # after the update it measured the fit to the batch just trained on, which a
    # critic that can fingerprint games (it sees both hands) drives to ~0 Brier
    # regardless of how it generalises (2026-08-21; held-out probe showed .28 while
    # the post-update number read .03).
    last_pre_est: dict = {}
    # PFSP opponent league: scripted anchors + a ring of frozen past selves, appended
    # at each report. In-memory only (never serialized), so resume refills it over the
    # first few reports. Unused when cfg.pool_frac <= 0.
    league = PFSPLeague.from_config(cfg)
    # Scenario curriculum, one of two modes:
    #  * scenarios_in_pool — scenarios are MEMBERS of the main league, competing with
    #    the anchors/past-selves for the pool_frac budget by PFSP difficulty; their
    #    combined share floats instead of being pinned to scenario_frac.
    #  * scenario_frac carve-out (legacy) — a fixed slice of each iteration sampled
    #    from a dedicated scenario league.
    scen_league = None
    if cfg.scenarios_in_pool:
        from fishrl.train.scenarios import scenario_names
        league.add_scenarios(cfg, scenario_names())   # weight x scenario_boost
    elif cfg.scenario_frac > 0:
        from fishrl.train.scenarios import scenario_names
        scen_league = PFSPLeague.scenario_league(cfg, scenario_names())
    run_start = last_report = last_ckpt = time.perf_counter()
    report_n = 0                 # status reports emitted this PROCESS (league_every phase)

    def total_elapsed() -> float:
        return elapsed_offset + (time.perf_counter() - run_start)

    def _payload() -> dict:
        return {
            "format": ckpt.FORMAT,
            "config": _arch_record(cfg),
            "done": done, "elapsed": total_elapsed(), "frozen_it": frozen_it,
            "warmup_done": True,
            "models": _model_state(m), "frozen": _model_state(frozen),
            "optim": {"actor": opt_actor.state_dict(), "critic": opt_critic.state_dict()},
            "rng": _rng_state(cfg.device),
            # League continuity across restarts: member EMAs + the past-self ring.
            # Absent in pre-persistence checkpoints (resume tolerates that).
            "league": league.state_dict(),
            "scen_league": scen_league.state_dict() if scen_league is not None else None,
            # open report window + run-wide game counter (absent in older checkpoints:
            # resume then starts a fresh window, the old behaviour)
            "window": _window_state(),
            "games_done": games_done,
        }

    def _checkpoint(milestone: bool = False) -> None:
        if checkpoint_path is None:
            return
        payload = _payload()
        ckpt.save_checkpoint(checkpoint_path, payload)
        if milestone:
            ckpt.save_milestone(os.path.dirname(os.path.abspath(checkpoint_path)),
                                done, payload, cfg.keep_last_checkpoints)

    def _window_state() -> dict:
        """Every report-window accumulator, checkpointed with the weights so a crash
        or restart CONTINUES the open window instead of discarding its games: the
        report that finally closes it covers every iteration since the previous one
        (sum of report `iters` == `it`, sum of `games` == `games_done`)."""
        return copy.deepcopy({
            "acc": acc, "acc_n": acc_n, "win_iters": win_iters, "win_T": win_T,
            "win_elapsed": total_elapsed() - win_start_elapsed,
            "calib_turn": calib_turn, "calib_bucket": calib_bucket, "jwin": jwin,
            "scen_win": scen_win, "gwin": gwin, "opp_mix": opp_mix, "awin": awin,
            "scen_mix": scen_mix})

    def _load_window_state(w: dict) -> None:
        nonlocal win_iters, win_T, win_start_elapsed
        for name, dst in (("acc", acc), ("acc_n", acc_n), ("gwin", gwin),
                          ("opp_mix", opp_mix), ("awin", awin), ("jwin", jwin)):
            for k, v in w[name].items():
                if k in dst:
                    dst[k] = v
        calib_turn[:] = w["calib_turn"]
        for k, v in w["calib_bucket"].items():
            calib_bucket[k][:] = v
        scen_win.clear()
        scen_win.update(w["scen_win"])
        scen_mix.clear()
        scen_mix.update(w["scen_mix"])
        win_iters, win_T = int(w["win_iters"]), int(w["win_T"])
        win_start_elapsed = total_elapsed() - float(w["win_elapsed"])

    def _reset_window() -> None:
        nonlocal win_iters, win_T, win_start_elapsed
        for k in KEYS:
            acc[k] = 0.0
            acc_n[k] = 0
        win_iters = win_T = 0
        win_start_elapsed = total_elapsed()
        calib_turn[:] = 0.0
        for v in calib_bucket.values():
            v[:] = 0.0
        for k in OPP_CATS:
            opp_mix[k] = 0
        for k in AWIN_KINDS:
            awin[k] = [0, 0]
        for k in GW_KEYS:
            gwin[k] = 0.0
        scen_mix.clear()
        scen_win.clear()
        jwin["n"] = 0
        jwin["sum"] = 0.0
        jwin["hist"][:] = 0.0

    def emit(final: bool = False, roll: bool = True) -> None:
        """Close the report window: log + stats row over EVERY iteration since the
        last report, then reset the accumulators. `roll=False` is the shutdown flush
        (a stop must not drop the open window): no inline panel, the frozen anchor
        and league stay as they are, and the caller writes the checkpoint."""
        nonlocal frozen, frozen_it, last_report, last_ckpt, report_n
        nan = float("nan")
        mean = {k: (acc[k] / acc_n[k]) if acc_n[k] else nan for k in KEYS}
        t0 = time.perf_counter()
        # Win-rate panel: single-threaded and slow, so it BLOCKS this loop. With
        # report_winrate_games<=0 it is skipped entirely -- the long-running service runs
        # the parallel, out-of-band evaluator (fishrl.eval.parallel_panel) on a timer
        # instead, so training never stalls for win rates.
        wr = (panel_winrates(m, frozen=frozen, n_games=cfg.report_winrate_games,
                             max_decisions=cfg.max_decisions,
                             text_change_mode=cfg.text_change_mode)
              if roll and cfg.report_winrate_games > 0 else None)
        est = dict(last_pre_est)                         # pre-update (held-out) calibration
        est.pop("_calib_sums", None)
        est.pop("_jump_sums", None)
        # Window-pooled |dV| jump (same move as the calib headline): the per-batch
        # numbers stay as *_batch companions.
        win_jump = jump_from_sums(jwin["n"], jwin["sum"], jwin["hist"]) if jwin["n"] else None
        j_mean = (win_jump or est).get("critic_jump_mean", float("nan"))
        j_p90 = (win_jump or est).get("critic_jump_p90", float("nan"))
        j_n = (win_jump or est).get("critic_jump_n")
        # Window aggregate: the headline acc/brier, the per-turn bucket keys and
        # critic_turn_win fold every batch scored this window. critic_turn alone
        # stays last-batch (the streaky per-batch read for the by-turn graph), with
        # critic_acc_batch/critic_brier_batch as its headline companions.
        win_cal = (calib_from_sums(calib_turn, calib_bucket)
                   if calib_turn[0].sum() > 0 else None)
        c_acc = (win_cal or est).get("critic_acc", float("nan"))
        c_brier = (win_cal or est).get("critic_brier", float("nan"))
        cal = win_cal or est
        eval_s = time.perf_counter() - t0
        # window hours from the downtime-free elapsed clock: a window continued across
        # a restart (see _window_state) must not count the outage as training time
        dt_h = max(total_elapsed() - win_start_elapsed, 1e-9) / 3600.0
        tag = "final" if final else f"{total_elapsed() / 3600.0:.2f}h"
        wr_str = (
            f" | WR frozen@{frozen_it}={wr.get('frozen', nan):.2f} "
            f"random={wr['random']:.2f} attacker={wr['attacker']:.2f} "
            f"heuristic={wr['heuristic']:.2f} heuristic11={wr.get('heuristic11', float('nan')):.2f} "
            f"heuristic12={wr.get('heuristic12', float('nan')):.2f} "
            f"heuristic13={wr.get('heuristic13', float('nan')):.2f} "
            f"(n={cfg.report_winrate_games}, eval {eval_s:.1f}s)"
            if wr is not None else " | WR via eval timer"
        )
        # Proportion of this window's games played vs a TRAINED (neural) opponent --
        # the mirror self-play policy + frozen past-selves -- vs scripted/engine bots.
        mix_total = sum(opp_mix.values()) or 1
        scen_total = sum(scen_mix.values())
        grand_total = mix_total + scen_total             # all games this window, incl. scenarios
        trained_frac = (opp_mix["self"] + opp_mix["pastself"]) / mix_total
        # Learner wr vs PAST SELVES this window (decided pool games, PFSP-weighted:
        # the sampler deliberately overweights opponents the learner loses to, so
        # this reads training PRESSURE, not an anchor skill level) + the policy's
        # play-first choice rate over every PLAY_ORDER decision in the window.
        past_wr = (gwin["past_w"] / gwin["past_g"]) if gwin["past_g"] else nan
        cf_frac = (gwin["cf_first"] / gwin["cf_total"]) if gwin["cf_total"] else nan
        opp_str = (f" | opp trained={trained_frac:.2f}"
                   f" past={past_wr:.2f}({int(gwin['past_g'])}) cf={cf_frac:.2f}")
        # Window game telemetry (see GW_KEYS): episode lengths split full-game vs
        # scenario, ending mix, mirror seat balance, forced-decision dilution, and
        # the collect share of wall-clock.
        games = int(gwin["games"])
        scen_games = int(gwin["scen_games"])
        full_games = games - scen_games
        full_T = win_T - int(gwin["scen_T"])
        len_full = (full_T / full_games) if full_games else nan
        len_scen = (gwin["scen_T"] / scen_games) if scen_games else nan
        trunc_rate = (gwin["trunc"] / games) if games else nan
        draw_rate = (gwin["draw"] / games) if games else nan
        seat_p1 = (gwin["mirror_p1"] / gwin["mirror_dec"]) if gwin["mirror_dec"] else nan
        # Full-population per-window rates (2026-08-29): decided-game deckout share,
        # mean end turn, and the mirror on-the-play winrate (n ~= mirror_dec — the
        # panel's seat-diag n=48 was the only play/draw source before this).
        dec_games = games - int(gwin["trunc"]) - int(gwin["draw"])
        deckout_frac = (gwin["deck_g"] / dec_games) if dec_games else nan
        turns_mean = (gwin["turn_sum"] / games) if games else nan
        play_wr = (gwin["play_w"] / gwin["play_dec"]) if gwin["play_dec"] else nan
        fdec = (gwin["forced_steps"] / win_T) if win_T else nan
        wall = gwin["collect_s"] + gwin["update_s"] + gwin["book_s"]
        collect_frac = (gwin["collect_s"] / wall) if wall > 0 else nan
        book_frac = (gwin["book_s"] / wall) if wall > 0 else nan
        # ratio of the window MEANS (per-iteration g2 is a difference of two noisy
        # estimates and can hit zero/negative -> inf; the means are well-behaved)
        _g2 = mean["gns_g2"]
        gns_b = mean["gns_tr_sigma"] / _g2 if _g2 > 0 else nan
        wt = pcol.pop_timing() if pcol is not None else {}
        stackprof.report(log)
        game_str = (
            f" | games={games} len={len_full:.1f} slen={len_scen:.1f} "
            f"trunc={trunc_rate:.2f} draw={draw_rate:.2f} "
            f"deckout={deckout_frac:.2f} turns={turns_mean:.1f} "
            f"seat_p1={seat_p1:.2f} play={play_wr:.2f} fdec={fdec:.2f} | wall collect={collect_frac:.2f} book={book_frac:.2f} gns_b={gns_b:.0f}"
            + (f" worker gap/play={wt['worker_gap_s']:.2f}/{wt['worker_play_s']:.2f}s" if wt else "")
        )
        by_turn = "/".join(f"{cal.get(f'critic_brier_{lbl}', nan):.2f}"
                           for lbl, _lo, _hi in TURN_BUCKETS)
        calib_str = (
            f"calib critic(acc={c_acc:.2f},brier={c_brier:.2f}) "
            f"aux={mean.get('deckout_aux_loss', nan):.3f} brier/t={by_turn} "
            f"jump={j_mean:.3f}/{j_p90:.3f}"
        )
        log(
            f"[status {tag} it={done} (+{win_iters}, {win_iters / dt_h:.1f}/h) T={win_T}] "
            f"pi={mean['policy_loss']:.3f} V={mean['critic_loss']:.3f} "
            f"H={mean['entropy']:.3f} kl={mean['approx_kl']:.4f} "
            f"clip={mean['clip_frac']:.2f} gn={mean['grad_norm_actor']:.2f}/"
            f"{mean['grad_norm_critic']:.2f} lr={mean['lr_scale']:.2f} "
            "| " + calib_str + opp_str + game_str + wr_str
        )
        # Per-scenario curriculum members (carve-out league or the main league's
        # scenario anchors) — feeds both the stats.json report and the [scenario]
        # log line below.
        scen_members = (scen_league.members() if scen_league is not None
                        else [mm for mm in league.anchors if mm.kind == "scenario"])
        if checkpoint_path is not None:                  # dump this datapoint to stats.json
            ckpt_dir = os.path.dirname(os.path.abspath(checkpoint_path))
            # Reports are PURE trainer metrics (no win-rates) so every row has one schema;
            # win-rates -- whether from the inline panel here or the out-of-band eval service --
            # live only in the "evals" array.
            rec = {
                "it": done, "elapsed_h": total_elapsed() / 3600.0, "wall_time": time.time(),
                # cumulative games over the run: sum(report games) must equal the last
                # row's games_done (fishrl.eval.coverage checks this) -- no window dropped
                "games_done": games_done,
                **({"partial": True} if not roll else {}),   # shutdown flush, not cadence
                # Which machine trained this window: after a relay handoff the merged
                # stats interleave hosts, and per-device throughput (the dashboard's
                # last-1k it/h) needs to segment on this rather than guess.
                "host": platform.node(),
                # ...and on what device. Three PC sessions once ran CPU updates
                # unnoticed (launchers missing --gpu); the dashboard shows this.
                "device": str(cfg.device),
                # Regime marker for A/B analysis: rows trained with pipelined
                # (one-update-stale) collection must be distinguishable later.
                # Sparse on purpose -- absent means strictly on-policy.
                **({"pipeline": True} if pipeline else {}),
                **({"stream": True} if stream else {}),
                "iters": win_iters, "iters_per_h": win_iters / dt_h, "transitions": win_T,
                "policy_loss": mean["policy_loss"], "critic_loss": mean["critic_loss"],
                "entropy": mean["entropy"], "approx_kl": mean["approx_kl"],
                "grad_norm_actor": mean["grad_norm_actor"],
                "grad_norm_critic": mean["grad_norm_critic"],
                "lr_scale": mean["lr_scale"],
                "critic_acc": c_acc,                     # window-pooled
                "critic_brier": c_brier,
                "critic_calib_n": (win_cal or {}).get("n"),
                "critic_acc_batch": est.get("critic_acc"),
                "critic_brier_batch": est.get("critic_brier"),
                "deckout_aux_loss": mean.get("deckout_aux_loss"),
                # per-turn calibration buckets (pre-update, window-pooled)
                **{k: cal.get(k) for lbl, _lo, _hi in TURN_BUCKETS
                   for k in (f"critic_brier_{lbl}", f"critic_acc_{lbl}", f"critic_n_{lbl}")},
                "critic_turn": est.get("critic_turn"),
                "critic_turn_win": (win_cal or {}).get("critic_turn"),
                # mana-payment |dV|: mean / p90 / pair count (window-pooled; last
                # batch rides as *_batch)
                "critic_jump_mean": j_mean,
                "critic_jump_p90": j_p90,
                "critic_jump_n": j_n,
                "critic_jump_mean_batch": est.get("critic_jump_mean"),
                "critic_jump_p90_batch": est.get("critic_jump_p90"),
                "critic_consist_loss": mean.get("critic_consist_loss"),
                "clip_frac": mean["clip_frac"],
                # window game telemetry (NaN -> null via the sanitizer below)
                "games": games, "dec_per_game": len_full, "scen_dec_per_game": len_scen,
                "trunc_rate": trunc_rate, "draw_rate": draw_rate,
                "mirror_p1_wr": seat_p1, "forced_dec_frac": fdec,
                # full-population game telemetry (2026-08-29): counts ride along so
                # readers can block-aggregate across windows like wr_train
                "deckout_frac": deckout_frac, "turns_per_game": turns_mean,
                "play_wr_train": play_wr, "play_n": int(gwin["play_dec"]),
                "past_wr": past_wr, "past_n": int(gwin["past_g"]),
                "choose_first_frac_train": cf_frac, "choose_n": int(gwin["cf_total"]),
                "collect_s": gwin["collect_s"], "update_s": gwin["update_s"],
                "collect_frac": collect_frac, "book_s": gwin["book_s"], "book_frac": book_frac,
                # gradient noise scale (actor, epoch-0 minibatch grads): critical batch in
                # decisions; compare with T/iter to read the games/iter slack
                "gns_b": gns_b, "gns_tr_sigma": mean["gns_tr_sigma"],
                "gns_g2": mean["gns_g2"], "gns_n": acc_n["gns_g2"],
                **wt,
                # Window composition as shares of ALL games incl. scenario-seeded ones, so the
                # league slices + opp_scenario partition the window (~sum to 1) and the website's
                # stacked mix shows scenarios. opp_self+opp_past==opp_trained. NOTE: these use the
                # grand-total denominator (mix_total+scen_total); the human [status]/[league] log
                # lines stay league-normalized (share of self-play/PFSP games only). scenario_mix
                # breaks the opp_scenario slice down per manufactured scenario (same denominator).
                "opp_trained": (opp_mix["self"] + opp_mix["pastself"]) / grand_total,
                "opp_self": opp_mix["self"] / grand_total,
                "opp_past": opp_mix["pastself"] / grand_total,
                "opp_heuristic": opp_mix["heuristic"] / grand_total,        # v1.0 only
                "opp_heuristic11": opp_mix["heuristic_1_1"] / grand_total,  # v1.1 (frozen)
                "opp_heuristic12": opp_mix["heuristic_1_2"] / grand_total,  # testbench v1.2
                "opp_heuristic13": opp_mix["heuristic_1_3"] / grand_total,  # testbench v1.3
                "opp_attacker": opp_mix["attacker"] / grand_total,
                "opp_random": opp_mix["random"] / grand_total,
                "opp_scenario": scen_total / grand_total,
                "scenario_mix": {k: v / grand_total for k, v in sorted(scen_mix.items())},
                # scenario seat-mode split (sparse: only when scenario games ran).
                # wr_self = advantage-conversion in policy-vs-policy scenario games;
                # wr_script = vs the v1.3 engine seat (the legacy scenario_wr sense).
                **({"scenario_selfplay": {
                        "frac": gwin["scen_self_g"] / max(gwin["scen_self_g"] + gwin["scen_scr_g"], 1),
                        "n_self": int(gwin["scen_self_g"]),
                        "wr_self": (gwin["scen_self_w"] / gwin["scen_self_g"]) if gwin["scen_self_g"] else None,
                        "n_script": int(gwin["scen_scr_g"]),
                        "wr_script": (gwin["scen_scr_w"] / gwin["scen_scr_g"]) if gwin["scen_scr_g"] else None}}
                   if (gwin["scen_self_g"] or gwin["scen_scr_g"]) else {}),
                # PFSP curriculum win-rate EMA per scenario (the sampler's difficulty
                # signal, NOT a skill measure: alpha 0.1 == ~10-game memory).
                "scenario_wr": {mm.name: mm.wr for mm in scen_members},
                # TRUE per-scenario window rates as [wins, decided games] — the wide-
                # sample companion (2026-08-29); this is what the [scenario] wr table
                # prints now.
                "scenario_wr_win": {k: list(v) for k, v in sorted(scen_win.items())},
                # Same for the scripted league anchors, keyed by profile name —
                # mirrors the [league] line's wr table. Matters most for the
                # versioned heuristics (heuristic_1_1/_1_2/_1_3), which have
                # no eval anchor, so this EMA is their only win-rate signal.
                # Members that never played stay out (their 0.5 prior isn't data).
                "league_wr": {mm.name: mm.wr for mm in league.anchors
                              if mm.kind in SCRIPTED_KINDS and mm.games > 0},
                # Harvested anchor outcomes this window as [wins, games] under the eval
                # convention -- the eval service tops each anchor up to its target and
                # publishes the combined estimate. Keyed with the EVAL names.
                "wr_train": {"heuristic": list(awin["heuristic"]),
                             "heuristic11": list(awin["heuristic_1_1"]),
                             "heuristic12": list(awin["heuristic_1_2"]),
                             "heuristic13": list(awin["heuristic_1_3"]),
                             "attacker": list(awin["attacker"]),
                             "random": list(awin["random"])},
                "source": "live",
            }
            rec = {k: (None if isinstance(v, float) and not math.isfinite(v) else v)
                   for k, v in rec.items()}             # NaN/inf -> null (valid JSON)
            stats_io.append_report(ckpt_dir, rec)
            if wr is not None:                           # inline panel on -> an eval-array row
                stats_io.append_eval(ckpt_dir, {
                    "it": done, "frozen_at": frozen_it, "elapsed_h": total_elapsed() / 3600.0,
                    "wall_time": time.time(), "n": cfg.report_winrate_games, "workers": 1,
                    "took_s": eval_s, "frozen": wr.get("frozen"), "random": wr["random"],
                    "attacker": wr["attacker"], "heuristic": wr["heuristic"],
                    "heuristic11": wr.get("heuristic11"),
                    "heuristic12": wr.get("heuristic12"),
                    "heuristic13": wr.get("heuristic13"),
                    "new_best": False, "source": "inline",
                })
        if cfg.pool_frac > 0 and league.members():        # PFSP composition + win-rate table
            # The paren-count format is parsed by the website collector and by
            # backfill_stats with a STRICT 5-token sequence, so `heuristic=` prints the
            # MERGED v1.0+v1.1+v1.2+v1.3 count to keep the format stable. The
            # per-version split rides AFTER the closing paren as `h11=`/`h12=`/`h13=`
            # tokens (strict parsers stop at the paren and ignore them; split-aware
            # ones subtract them out), and also lives in stats.json (opp_heuristic /
            # opp_heuristic11 / opp_heuristic12 / opp_heuristic13) and the wr table
            # after the bar, which names each versioned profile separately.
            log(f"[league it={done}] games={mix_total} trained={trained_frac:.2f} "
                f"(self={opp_mix['self']} past={opp_mix['pastself']} "
                f"heuristic={opp_mix['heuristic'] + opp_mix['heuristic_1_1'] + opp_mix['heuristic_1_2'] + opp_mix['heuristic_1_3']} "
                f"attacker={opp_mix['attacker']} "
                f"random={opp_mix['random']}) "
                f"h11={opp_mix['heuristic_1_1']} h12={opp_mix['heuristic_1_2']} "
                f"h13={opp_mix['heuristic_1_3']} | "
                f"{league.summary(exclude_kinds=('scenario',))}")
        # Per-scenario games this window + the PFSP win-rate driving selection
        # (scen_members computed above, before the stats.json report). Every
        # registered scenario is listed (0 games shown too); win-rates are a
        # CURRICULUM signal (what to practise), not a success metric — judge real
        # progress on the vs-heuristic eval.
        if scen_members and (cfg.scenario_frac > 0 or cfg.scenarios_in_pool):
            counts = " ".join(f"{mm.name}={scen_mix.get(mm.name, 0)}"
                              for mm in scen_members)
            # WINDOW win-rates (wins/decided this report -- n in parens is the window
            # sample). The PFSP EMA (10-game memory) still drives sampling and rides
            # in stats scenario_wr; printing it here beside a cumulative count made
            # a sampler signal look like a noisy winrate (2026-08-29).
            wrs = " ".join(f"{k}={w / g:.2f}({g})"
                           for k, (w, g) in sorted(scen_win.items(),
                                                   key=lambda kv: kv[1][0] / kv[1][1])
                           if g)
            # per-seat-mode split (scenario_selfplay_frac): self-play wr = the
            # constructed seat's advantage-conversion rate, script wr = vs v1.3
            sg, ssg = int(gwin["scen_self_g"]), int(gwin["scen_scr_g"])
            mode_str = ""
            if sg or ssg:
                w_self = gwin["scen_self_w"] / sg if sg else nan
                w_scr = gwin["scen_scr_w"] / ssg if ssg else nan
                mode_str = (f" | selfplay {sg / max(sg + ssg, 1):.2f} "
                            f"wr self={w_self:.2f}({sg}) script={w_scr:.2f}({ssg})")
            log(f"[scenario it={done}] games={scen_total} ({counts}) | wr {wrs}" + mode_str)
        _reset_window()
        last_report = time.perf_counter()
        if not roll:
            return
        frozen = _snapshot(m)            # roll the anchor forward to the current policy
        # Past-self snapshot every league_every-th report: spacing widens the ring's
        # time horizon (8 x every-8th at a 15-min cadence spans ~16h instead of ~2h),
        # so PFSP hard-mode has genuinely older selves to hold the line against.
        # The counter is per-process; a restart just re-phases the spacing.
        report_n += 1
        if report_n % max(1, int(getattr(cfg, "league_every", 1))) == 0:
            league.add_snapshot(m, done)  # add this report's policy as a past-self member
        frozen_it = done
        _checkpoint(milestone=True)      # report-time save carries a numbered milestone
        last_ckpt = time.perf_counter()

    # graceful shutdown: only when checkpointing is active (so eval/test callers, which set
    # no checkpoint_path, never have their signal handlers touched). Installed BEFORE warmup
    # so a stop during the one-time fresh-start warmup is honoured once warmup returns. The
    # handler just flips a flag, checked at the iteration boundary.
    stop = {"v": False}
    prev_handlers: dict = {}
    # STOP-file protocol: dropping a file named STOP next to the checkpoint asks the
    # trainer to checkpoint-and-exit at the next iteration boundary -- the graceful
    # stop for processes you can't signal (another console on Windows; the fishrl.serve
    # "End session" button). The file is CONSUMED on trigger, so under systemd
    # (Restart=always) the restarted trainer doesn't immediately re-stop -- which is
    # also why the ODROID dashboard stops via systemctl, not this file.
    stop_file = (os.path.join(os.path.dirname(os.path.abspath(checkpoint_path)), "STOP")
                 if checkpoint_path is not None else None)
    if stop_file is not None and os.path.exists(stop_file):
        try:                                             # a STOP predating this process is not
            os.remove(stop_file)                         # ours to honor -- clearing it stops a
            log("[stop] cleared a stale STOP from a previous session")  # leftover from killing a
        except OSError:                                  # fresh --resume start dead on arrival
            pass
    if checkpoint_path is not None:
        def _on_signal(signum, frame):
            stop["v"] = True
        for sig in (signal.SIGTERM, signal.SIGINT):
            prev_handlers[sig] = signal.signal(sig, _on_signal)

    # Parallel local collection (opt-in): a persistent pool of collector worker
    # processes that plays each iteration's games with THIS iteration's weights.
    # 0 = the serial path below, unchanged (the ODROID service default).
    pcol = None
    if getattr(cfg, "collect_workers", 0) > 0:
        from fishrl.train.pcollect import CollectorStopped, ParallelCollector
        # A stop requested mid-collection (STOP file or a signal) must be seen even
        # while a recovery storm holds the collector -- not only at the loop boundary.
        _stop_now = (lambda: stop["v"] or (stop_file is not None and os.path.exists(stop_file)))
        if os.name == "posix" and int(getattr(cfg, "shm_pool_blocks", 0) or 0) == 0:
            depth = int(getattr(cfg, "stream_depth", 2)) if getattr(cfg, "collect_stream", False) else 1
            cfg.shm_pool_blocks = (depth + 1) * int(cfg.games_per_iter) + int(cfg.collect_workers)
        pcol = ParallelCollector(cfg, int(cfg.collect_workers), should_stop=_stop_now)
        log(f"[pcollect] {cfg.collect_workers} collector worker processes")
    pipeline = bool(getattr(cfg, "pipeline_collect", False))
    if pipeline and pcol is None:
        log("[pcollect] --pipeline-collect ignored: needs --collect-workers > 0 "
            "(a serial trainer has nothing to overlap the update with)")
        pipeline = False
    if pipeline:
        log("[pcollect] PIPELINED collection: iteration N+1's games play during "
            "N's update (behavior policy one update stale; see Config.pipeline_collect)")
    pipe_pending = None                # (specs, metas, futures) of the in-flight iteration
    stackprof.start()
    # A batch is ~100k Step objects; the default thresholds (700, 10, 10) made the cyclic
    # GC traverse them on every few hundred allocations (~20% of the iteration showed up
    # as dealloc/GC at the take() seam). Nothing here is cyclic: collect rarely, and
    # freeze the long-lived model/league graph out of the traversals entirely.
    gc.set_threshold(200_000, 50, 50)
    gc.freeze()
    stream = pipeline and bool(getattr(cfg, "collect_stream", False))
    if stream:
        log(f"[pcollect] STREAMED collection: one task per game, {cfg.stream_depth} "
            f"iteration-sized sets in flight, games consumed in completion order "
            f"(see Config.collect_stream)")
    stream_items: list = []            # in-flight (future, chunk, seed) single-game tasks
    stream_metas: list = []            # their bookkeeping metas, aligned with stream_items
    stream_it = 0                      # spec-set counter (seeds / league sampling streams)

    resuming = resume_path is not None and os.path.exists(resume_path)
    try:
        if resuming:
            payload = ckpt.load_checkpoint(resume_path, map_location=cfg.device)
            check_layout(payload.get("config", {}))
            _load_model_state(m, payload["models"])
            opt_actor.load_state_dict(payload["optim"]["actor"])
            opt_critic.load_state_dict(payload["optim"]["critic"])
            frozen = copy.deepcopy(m)
            _load_model_state(frozen, payload["frozen"])
            frozen = _snapshot(frozen)
            done = int(payload["done"])
            frozen_it = int(payload.get("frozen_it", done))
            elapsed_offset = float(payload.get("elapsed", 0.0))
            _set_rng_state(payload["rng"])
            # Restore league continuity (EMA win-rates + past-self ring). Older
            # checkpoints carry no league keys -> fresh leagues, the old behaviour.
            def _opponent_nets():
                return make_actor(cfg)
            if payload.get("league"):
                league.load_state_dict(payload["league"], make_nets=_opponent_nets)
            if scen_league is not None and payload.get("scen_league"):
                scen_league.load_state_dict(payload["scen_league"])
            elif cfg.scenarios_in_pool and payload.get("scen_league"):
                # A checkpoint from the carve-out era: its per-scenario EMAs seed the
                # matching scenario members of the MAIN league (matched by name), so
                # switching modes doesn't reset curriculum difficulty.
                league.load_state_dict(payload["scen_league"])
            games_done = int(payload.get("games_done", 0))
            if payload.get("window"):
                _load_window_state(payload["window"])
            else:
                win_start_elapsed = total_elapsed()
            n_selves = len(league.selves)
            log(f"[resume] from {resume_path} at it={done} (elapsed {elapsed_offset / 3600.0:.2f}h, "
                f"league selves={n_selves})")
        else:
            w = warmup(m.critic, cfg, seed=cfg.seed)
            log(f"[warmup] {w}")
            frozen = _snapshot(m)
            win_start_elapsed = total_elapsed()         # the window opens after warmup

        def _env():
            from fishrl.env.aec_env import FishAEC
            return FishAEC(max_decisions=cfg.max_decisions, text_change_mode=cfg.text_change_mode)

        def _scen_env(name):
            from fishrl.train.scenarios import ScenarioEnv, get_scenario
            return ScenarioEnv(get_scenario(name), max_decisions=cfg.max_decisions,
                               text_change_mode=cfg.text_change_mode)

        def _split_games() -> tuple:
            """(n_self, n_pool, n_scen) for one iteration -- pure cfg, shared by the
            serial branch and _pspecs so the two can never drift apart."""
            n_scen = (int(round(cfg.games_per_iter * cfg.scenario_frac))
                      if cfg.scenario_frac > 0 else 0)
            n_scen = max(0, min(n_scen, cfg.games_per_iter))
            if cfg.scenarios_in_pool:
                n_scen = 0                              # scenarios come out of the pool budget
            rest = cfg.games_per_iter - n_scen
            n_pool = int(round(rest * cfg.pool_frac))
            n_pool = max(0, min(n_pool, rest))
            return rest - n_pool, n_pool, n_scen

        def _pspecs(done_it: int) -> tuple:
            """Game specs + bookkeeping metas for PARALLEL collection of iteration
            `done_it`. Makes EXACTLY the same sampling decisions (same RNG streams,
            seeds and seat parity) as the serial branch in the loop below -- keep
            the two in lockstep when editing either. A function of the iteration
            counter so pipelined mode can build iteration N+1's specs before N's
            bookkeeping lands (league EMAs are then one iteration stale for
            sampling -- part of the disclosed staleness regime)."""
            n_self, n_pool, n_scen = _split_games()
            seed = cfg.seed + 1000 + done_it * cfg.games_per_iter
            specs, metas = [], []
            for gi in range(n_self):
                specs.append({"kind": "self", "seed": seed + gi})
                metas.append(("mirror", None, None))
            pool_rng = np.random.default_rng(cfg.seed + 900_000 + done_it)
            for pidx in range(n_pool):
                oseed = cfg.seed + 500_000 + done_it * cfg.games_per_iter + pidx * 17
                member = league.sample(pool_rng)
                if member is None:                      # empty league -> mirror fallback
                    specs.append({"kind": "self", "seed": oseed})
                    metas.append(("mirror", None, None))
                elif member.kind == "scenario":
                    specs.append({"kind": "scenario", "name": member.name, "seed": oseed})
                    # scen metas carry the GAME SEED in the seat slot: the learner
                    # seat is always p1, and the seed recomputes the self-play roll
                    metas.append(("pool_scen", member, oseed))
                elif member.kind.startswith("heuristic"):
                    specs.append({"kind": "heuristic", "profile": member.kind, "seed": oseed})
                    metas.append(("pool", member, "p1"))
                else:
                    lseat = "p1" if pidx % 2 == 0 else "p2"
                    spec = {"kind": "opponent", "okind": member.kind,
                            "seed": oseed, "lseat": lseat}
                    if member.kind == "self":           # frozen nets ride with the spec
                        spec["opp_state"] = pcol.opp_state_for(member)
                    specs.append(spec)
                    metas.append(("pool", member, lseat))
            if n_scen > 0 and scen_league is not None and scen_league.members():
                scn_rng = np.random.default_rng(cfg.seed + 700_000 + done_it)
                for sidx in range(n_scen):
                    smember = scen_league.sample(scn_rng)
                    sseed = cfg.seed + 300_000 + done_it * cfg.games_per_iter + sidx * 31
                    specs.append({"kind": "scenario", "name": smember.name, "seed": sseed})
                    metas.append(("carve_scen", smember, sseed))   # seed, not seat (see pool_scen)
            return specs, metas

        win_carry = total_elapsed() - win_start_elapsed   # restored window's elapsed so far
        run_start = time.perf_counter()         # exclude warmup/resume setup from elapsed
        last_report = last_ckpt = run_start
        win_start_elapsed = total_elapsed() - win_carry

        while cfg.iters <= 0 or done < cfg.iters:
            if max_seconds is not None and total_elapsed() > max_seconds:
                log(f"[stop] wall-clock budget {max_seconds:.0f}s reached at it={done}")
                break
            if stop_file is not None and os.path.exists(stop_file):
                try:
                    os.remove(stop_file)                 # consume: one stop per drop
                except OSError:
                    pass
                stop["v"] = True
                log(f"[stop] STOP file consumed at it={done}")
            if stop["v"]:
                break
            # Split the iteration into mirror self-play + PFSP pool games. Pool games
            # draw an opponent from the league (sampled by difficulty) and record only
            # the learner's transitions. Critic values are filled ONCE on the merged
            # buffer (each sub-collect runs critic=None). pool_frac<=0 -> pure self-play.
            # Carve scenario-seeded games out first; the rest splits self-play / PFSP pool
            # exactly as before. scenario_frac <= 0 -> n_scen 0 -> unchanged behaviour.
            n_self, n_pool, n_scen = _split_games()
            seed = cfg.seed + 1000 + done * cfg.games_per_iter
            t_collect = time.perf_counter()
            if pcol is not None:
                # ── Parallel path. Specs come from _pspecs (kept in lockstep with the
                # serial branch in the else:); buffers come back in spec order and every
                # piece of bookkeeping is applied here on the main thread.
                try:
                    if stream:
                        # Streamed: keep stream_depth sets in flight; consume the next
                        # games_per_iter FINISHED games whatever set they came from,
                        # then top up with one set on the current (pre-update) weights.
                        def _stream_fill(n_sets: int):
                            nonlocal stream_it
                            for _ in range(n_sets):
                                sspecs, smetas = _pspecs(stream_it)
                                stream_items.extend(pcol.submit(m, sspecs, stream_it, per_game=True))
                                stream_metas.extend(smetas)
                                stream_it += 1
                        if not stream_items:
                            stream_it = done
                            _stream_fill(int(cfg.stream_depth))
                        got, rest = pcol.take(stream_items, cfg.games_per_iter)   # noqa: F841
                        taken = {i for i, _b in got}
                        bufs = [b for _i, b in got]
                        metas = [stream_metas[i] for i, _b in got]
                        stream_metas = [mt for i, mt in enumerate(stream_metas) if i not in taken]
                        stream_items = rest
                        _stream_fill(1)
                    elif pipeline:
                        # This iteration's games were submitted during the previous one
                        # (first pass: submit now). Then start N+1's games BEFORE the
                        # update below, with the current -- pre-update -- weights: that is
                        # exactly the one-update staleness the flag buys throughput with.
                        # collect_s under pipeline therefore measures the STALL waiting
                        # for workers, not the games' wall-clock.
                        if pipe_pending is None:
                            specs, metas = _pspecs(done)
                            pipe_pending = (specs, metas, pcol.submit(m, specs, done))
                        specs, metas, futs = pipe_pending
                        bufs = pcol.gather(futs, len(specs))
                        nspecs, nmetas = _pspecs(done + 1)
                        pipe_pending = (nspecs, nmetas, pcol.submit(m, nspecs, done + 1))
                    else:
                        specs, metas = _pspecs(done)
                        bufs = pcol.collect(m, specs, done)   # strictly on-policy
                except CollectorStopped:
                    # A stop landed while a resource storm held the collector in
                    # recovery. Consume the STOP (the loop-top poll won't run now) and
                    # exit gracefully -- the checkpoint below the loop still fires.
                    if stop_file is not None and os.path.exists(stop_file):
                        try:
                            os.remove(stop_file)
                        except OSError:
                            pass
                    stop["v"] = True
                    log(f"[stop] stop requested during collection at it={done}")
                    break
                buf = RolloutBuffer()
                buf.device = cfg.device if str(cfg.device).startswith("cuda") else None
                for (tag, member, lseat), gbuf in zip(metas, bufs):
                    won = gbuf.games[-1] if gbuf.games else None
                    if tag == "mirror":
                        opp_mix["self"] += 1
                        gwin["mirror_dec"] += sum(1 for w in gbuf.games if w in ("p1", "p2"))
                        gwin["mirror_p1"] += sum(1 for w in gbuf.games if w == "p1")
                        # on-the-play winrate over the full mirror population
                        # (both seats the same policy -> first-mover edge, clean)
                        for w, gm in zip(gbuf.games, gbuf.meta):
                            fp = gm.get("first")
                            if w in ("p1", "p2") and fp:
                                gwin["play_dec"] += 1
                                gwin["play_w"] += w == fp
                    elif tag in ("pool_scen", "carve_scen"):
                        scen_mix[member.name] = scen_mix.get(member.name, 0) + 1
                        gwin["scen_games"] += 1
                        gwin["scen_T"] += len(gbuf)
                        if won in ("p1", "p2"):
                            (league if tag == "pool_scen" else scen_league).update(
                                member, won == "p1")
                            sw = scen_win.setdefault(member.name, [0, 0])
                            sw[0] += won == "p1"
                            sw[1] += 1
                            # lseat holds the GAME SEED for scen metas -> per-mode wr
                            mk = "scen_self" if selfplay_mode(lseat) else "scen_scr"
                            gwin[mk + "_g"] += 1
                            gwin[mk + "_w"] += won == "p1"
                    else:                                   # pool game vs a league member
                        opp_mix["pastself" if member.kind == "self" else member.kind] += 1
                        if won in ("p1", "p2"):
                            league.update(member, won == lseat)
                            if member.kind == "self":       # window wr vs past selves
                                gwin["past_g"] += 1         # (PFSP-weighted pressure gauge)
                                gwin["past_w"] += won == lseat
                        if member.kind in AWIN_KINDS:       # harvest: all games / strict wins
                            _harvest_count(awin[member.kind], gbuf.games, lseat)
                    buf.merge(gbuf)
            else:
                buf = collect_games(_env(), actor_act_fn(m.actor), n_self, seed,
                                    max_decisions=cfg.max_decisions)
                opp_mix["self"] += n_self                       # mirror self-play games this iter
                # Mirror seat balance: decided mirror games only (buf holds ONLY the
                # self-play games at this point). Drift from 0.5 = seat exploitation.
                gwin["mirror_dec"] += sum(1 for w in buf.games if w in ("p1", "p2"))
                gwin["mirror_p1"] += sum(1 for w in buf.games if w == "p1")
                for w, gm in zip(buf.games, buf.meta):          # on-the-play (mirror)
                    fp = gm.get("first")
                    if w in ("p1", "p2") and fp:
                        gwin["play_dec"] += 1
                        gwin["play_w"] += w == fp
                pool_rng = np.random.default_rng(cfg.seed + 900_000 + done)
                for pidx in range(n_pool):
                    oseed = cfg.seed + 500_000 + done * cfg.games_per_iter + pidx * 17
                    member = league.sample(pool_rng)
                    if member is None:                          # empty league -> mirror fallback
                        opp_mix["self"] += 1
                        gbuf = collect_games(_env(), actor_act_fn(m.actor), 1, oseed,
                                             max_decisions=cfg.max_decisions)
                        gwin["mirror_dec"] += sum(1 for w in gbuf.games if w in ("p1", "p2"))
                        gwin["mirror_p1"] += sum(1 for w in gbuf.games if w == "p1")
                        for w, gm in zip(gbuf.games, gbuf.meta):
                            fp = gm.get("first")
                            if w in ("p1", "p2") and fp:
                                gwin["play_dec"] += 1
                                gwin["play_w"] += w == fp
                        buf.merge(gbuf)
                        continue
                    if member.kind == "scenario":               # pool-mode curriculum game:
                        lseat = "p1"                            # learner is p1, p2 the engine bot
                        gbuf = collect_games(_scen_env(member.name), actor_act_fn(m.actor), 1,
                                             oseed, max_decisions=cfg.max_decisions)
                        # scenario accounting, NOT opp_mix: the [league] paren counts and
                        # mix_total stay scenario-free (same telemetry as carve-out mode)
                        scen_mix[member.name] = scen_mix.get(member.name, 0) + 1
                        gwin["scen_games"] += 1
                        gwin["scen_T"] += len(gbuf)
                        if gbuf.games and gbuf.games[-1] in ("p1", "p2"):
                            league.update(member, gbuf.games[-1] == "p1")
                            sw = scen_win.setdefault(member.name, [0, 0])
                            sw[0] += gbuf.games[-1] == "p1"
                            sw[1] += 1
                            mk = "scen_self" if selfplay_mode(oseed) else "scen_scr"
                            gwin[mk + "_g"] += 1
                            gwin[mk + "_w"] += gbuf.games[-1] == "p1"
                        buf.merge(gbuf)
                        continue
                    opp_mix["pastself" if member.kind == "self" else member.kind] += 1
                    if member.kind.startswith("heuristic"):     # engine-driven -> learner is p1
                        lseat = "p1"                            # (kind doubles as the ai_profile)
                        gbuf = collect_heuristic_games(m.actor, 1, oseed,
                                                       max_decisions=cfg.max_decisions,
                                                       profile=member.kind,
                                                       text_change_mode=cfg.text_change_mode)
                    else:                                       # scripted / past-self, seat-balanced
                        lseat = "p1" if pidx % 2 == 0 else "p2"
                        gbuf = collect_vs_opponent(m.actor, member, 1, oseed,
                                                   max_decisions=cfg.max_decisions,
                                                   learner_seat=lseat,
                                                   text_change_mode=cfg.text_change_mode)
                    # Update the member's learner win-rate from the recorded game result —
                    # buf.games counts a game even when the learner never got a decision
                    # (losing before your first priority is still a loss; skipping those
                    # biased the EMA upward exactly against fast-killing opponents).
                    if gbuf.games and gbuf.games[-1] in ("p1", "p2"):
                        league.update(member, gbuf.games[-1] == lseat)
                        if member.kind == "self":            # window wr vs past selves
                            gwin["past_g"] += 1
                            gwin["past_w"] += gbuf.games[-1] == lseat
                    if member.kind in AWIN_KINDS:            # harvest: all games / strict wins
                        _harvest_count(awin[member.kind], gbuf.games, lseat)
                    buf.merge(gbuf)
                # Scenario-seeded games: short, targeted start-states (terminal ±1 reward).
                # Reuses the self-play collector via a ScenarioEnv, so the
                # transitions are identical in shape and merge into the same PPO buffer.
                if n_scen > 0 and scen_league is not None and scen_league.members():
                    scn_rng = np.random.default_rng(cfg.seed + 700_000 + done)
                    for sidx in range(n_scen):
                        member = scen_league.sample(scn_rng)    # PFSP over scenarios by difficulty
                        sname = member.name
                        sseed = cfg.seed + 300_000 + done * cfg.games_per_iter + sidx * 31
                        sbuf = collect_games(_scen_env(sname), actor_act_fn(m.actor), 1, sseed,
                                             max_decisions=cfg.max_decisions)
                        gwin["scen_games"] += 1
                        gwin["scen_T"] += len(sbuf)       # scenario episode lengths
                        buf.merge(sbuf)
                        scen_mix[sname] = scen_mix.get(sname, 0) + 1
                        # the learner is p1 (p2 is the engine bot, or the policy when
                        # the game rolled self-play); count the game even if the
                        # learner never got a decision before it ended
                        if sbuf.games and sbuf.games[-1] in ("p1", "p2"):
                            scen_league.update(member, sbuf.games[-1] == "p1")
                            sw = scen_win.setdefault(sname, [0, 0])
                            sw[0] += sbuf.games[-1] == "p1"
                            sw[1] += 1
                            mk = "scen_self" if selfplay_mode(sseed) else "scen_scr"
                            gwin[mk + "_g"] += 1
                            gwin[mk + "_w"] += sbuf.games[-1] == "p1"
            fill_critic_values(buf, m.critic)
            # Window game telemetry from the merged buffer: how games ended (buf.meta),
            # forced-decision dilution (1-legal-action steps), collect wall-clock.
            gwin["games"] += len(buf.games)
            games_done += len(buf.games)
            for w, gm in zip(buf.games, buf.meta):
                if gm["truncated"]:
                    gwin["trunc"] += 1
                elif w is None:
                    gwin["draw"] += 1
                elif gm.get("deckout"):                    # decided by empty-library draw
                    gwin["deck_g"] += 1
                gwin["turn_sum"] += gm.get("turns", 0)     # game pace (end turn_number)
            if len(buf):
                # The policy's own PLAY_ORDER choices, full population (the eval-side
                # choose_first_frac reads the same decision from fresh diag games only).
                acts = buf.scalar("action")
                gwin["cf_first"] += int((acts == _CF_FIRST).sum())
                gwin["cf_total"] += int(((acts == _CF_FIRST) | (acts == _CF_SECOND)).sum())
            gwin["forced_steps"] += int((buf.column("mask").sum(axis=1) == 1).sum()) if len(buf) else 0
            iter_collect_s = time.perf_counter() - t_collect
            gwin["collect_s"] += iter_collect_s
            t_book = time.perf_counter()
            batch = buf.compute(cfg.gamma, cfg.lam, p1_adv_weight=cfg.p1_adv_weight)
            gwin["book_s"] += time.perf_counter() - t_book   # serial GAE + stacking (neither GPU nor workers)
            n_buf = len(buf)
            blk_ids = buf.release()             # views into shared memory die here (fd per block)
            bufs = got = None                   # the per-game buffers share those Step objects
            gc.collect(0)                       # reap ~100k Steps + 360 mappings now, off the seam
            if pcol is not None and blk_ids:
                pcol.recycle(blk_ids)           # pooled blocks back to the workers
            if max_seconds is not None:                  # anneal entropy over the budget
                frac = min(total_elapsed() / max_seconds, 1.0)
                ent = cfg.ent_start + frac * (cfg.ent_end - cfg.ent_start)
            else:
                ent = cfg.ent_coef(done)
            t_update = time.perf_counter()
            lr_s = set_lr(opt_actor, opt_critic, cfg, done)
            last_pre_est = critic_metrics(batch)         # score BEFORE fitting this batch
            cs = last_pre_est.get("_calib_sums")
            if cs:                                       # window by-turn calibration sums
                calib_turn += np.asarray(cs["turn"])
                for lbl, v in cs["bucket"].items():
                    calib_bucket[lbl] += v
            js = last_pre_est.get("_jump_sums")
            if js:                                       # window |dV| jump sums
                jwin["n"] += js[0]
                jwin["sum"] += js[1]
                jwin["hist"] += js[2]
            ppo_stats = ppo_update(batch, m.actor, m.critic, opt_actor, opt_critic, cfg, ent,
                                   it=done)
            ppo_stats["lr_scale"] = lr_s
            iter_update_s = time.perf_counter() - t_update
            gwin["update_s"] += iter_update_s
            for k in KEYS:
                v = ppo_stats.get(k, float("nan"))
                if math.isfinite(v):
                    acc[k] += v
                    acc_n[k] += 1
            win_iters += 1
            win_T += n_buf
            done += 1
            if checkpoint_path is not None and cfg.tick_every_seconds > 0:
                sysv = sysstats.latest()
                tick = {
                    "it": done, "wall_time": time.time(), "T": n_buf,
                    "games": len(buf.games),
                    "policy_loss": ppo_stats["policy_loss"],
                    "critic_loss": ppo_stats["critic_loss"],
                    "entropy": ppo_stats["entropy"], "approx_kl": ppo_stats["approx_kl"],
                    "clip_frac": ppo_stats["clip_frac"],
                    "deckout_aux_loss": ppo_stats["deckout_aux_loss"],
                    "grad_norm_actor": ppo_stats["grad_norm_actor"],
                    "grad_norm_critic": ppo_stats["grad_norm_critic"],
                    "lr_scale": lr_s,
                    "collect_s": round(iter_collect_s, 3), "update_s": round(iter_update_s, 3),
                    # machine utilization at the last sampler beat (%; None = unknown) --
                    # the dashboard's system panel plots these over iteration
                    "cpu": None if sysv["cpu"] is None else round(sysv["cpu"], 1),
                    "ram": None if sysv["ram"] is None else round(sysv["ram"], 1),
                    "gpu": None if sysv["gpu"] is None else round(sysv["gpu"], 1),
                }
                # NaN/inf -> null like the report rows: python's json would emit
                # BARE NaN, which is not JSON — the browser's
                # JSON.parse rejects the whole payload and the dashboard header
                # freezes while python-side consumers parse it fine.
                ticks.append({k: (None if isinstance(v, float) and not math.isfinite(v)
                                  else v) for k, v in tick.items()})
                tick_pending = True
                if time.perf_counter() - last_tick_flush >= cfg.tick_every_seconds:
                    _flush_ticks()
            if checkpoint_path is not None and cfg.archive_every_iters > 0 \
                    and done % cfg.archive_every_iters == 0:
                # permanent, never-pruned archive of the run every N iterations
                # (the rolling step_*.pt milestones keep only the last few)
                apath = ckpt.save_archive(
                    os.path.dirname(os.path.abspath(checkpoint_path)), done, _payload())
                log(f"[archive] saved {apath} at it={done}")
            if checkpoint_path is not None and \
                    time.perf_counter() - last_ckpt >= cfg.checkpoint_every_seconds:
                _checkpoint()                            # cheap state save, no eval
                last_ckpt = time.perf_counter()
            if time.perf_counter() - last_report >= cfg.report_every_seconds:
                emit()
        _flush_ticks()                                   # whatever is buffered, out to disk
        if stop["v"]:                                    # signal: cheap save, skip eval
            if win_iters > 0:
                emit(final=True, roll=False)             # never drop the open window
            _checkpoint()
            log(f"[stop] signal received; checkpointed at it={done}")
        elif win_iters > 0:                              # cap/budget reached: final report
            emit(final=True)
        elif checkpoint_path is not None:
            _checkpoint()
    finally:
        if pcol is not None:
            pcol.close()
        for sig, h in prev_handlers.items():
            signal.signal(sig, h)
    return m


def policy_callable(models: Models):
    """Sampled masked policy for evaluation."""
    dev = device_of(models.actor)

    def act(obs):
        x = torch.as_tensor(obs["observation"], dtype=torch.float32).unsqueeze(0).to(dev)
        m = torch.as_tensor(obs["action_mask"], dtype=torch.float32).unsqueeze(0).to(dev)
        with torch.no_grad():
            logp = models.actor.log_probs(x, m)[0]
        return int(torch.multinomial(logp.exp(), 1))     # sample (argmax is degenerate)
    return act
