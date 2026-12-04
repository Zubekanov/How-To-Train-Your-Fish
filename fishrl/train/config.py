"""Hyperparameters for the self-play training stack."""
from __future__ import annotations

from dataclasses import dataclass, field

import torch


def resolve_device(gpu: bool) -> str:
    """Map a --gpu flag to a torch device string, falling back to CPU (with a
    warning) when CUDA was requested but isn't available."""
    if gpu and torch.cuda.is_available():
        return "cuda"
    if gpu:
        print("[warn] --gpu requested but CUDA is not available; running on CPU", flush=True)
    return "cpu"


@dataclass
class Config:
    # rollout / credit
    gamma: float = 0.997
    lam: float = 0.95
    max_decisions: int = 2000
    games_per_iter: int = 8
    # Per-seat policy-gradient weight. The game is seat-SYMMETRIC (random & attacker
    # mirror both sit at ~0.50), but long self-play drifts into a seat-asymmetric
    # equilibrium -- at it~484k the shared policy won 0.625 as p2 but only 0.375 as p1.
    # That matters because the objective (beat the engine heuristic) is only ever measured
    # from p1: the engine resolves the heuristic on p2, so both training-vs-heuristic and
    # the vs-heuristic eval put the learner in p1. `p1_adv_weight` > 1 scales p1-seat
    # advantages up before normalization, steering the shared net's capacity toward the
    # seat that the metric actually reads (and counteracting the p2 drift). 1.0 = the
    # historic symmetric behaviour. See fishrl.eval.seat_report / selfplay_seat_diagnostics.
    p1_adv_weight: float = 1.0
    # Parallel local collection: fan each iteration's games across this many
    # persistent collector worker processes (fishrl.train.pcollect), shipping the
    # CURRENT weights every iteration -- wall-clock only, training semantics
    # unchanged (collection was 62% of iteration time at 20 cores). 0 = the
    # serial path, byte-identical: the ODROID service default.
    collect_workers: int = 0
    # CPU affinity for the collector workers: comma-separated LOGICAL-processor
    # indices every worker is restricted to (the scheduler distributes them
    # within the set). "" = unpinned, the default everywhere. Machine flag, not
    # regime: on hybrid Intel parts under Windows 10 (which is not
    # hybrid-scheduler-aware) unpinned workers drift onto E-cores measured
    # 2.3x slower per decision -- pin one LP per physical P-core (HT siblings
    # enumerate adjacently, so e.g. "0,2,4,6,8,10,12,14" on an 8P-core part).
    # Give at least as many LPs as workers or they queue inside the mask.
    collect_affinity: str = ""
    # Central batched inference for the collectors (fishrl.train.inference): one
    # server process on `device` answers all workers' learner actor
    # forwards in pending-batch order, replacing 8 processes each streaming the
    # full weights per batch-1 forward (measured DRAM-bound: 3.7 ms/decision
    # contended vs 0.8 ms batched 8-wide). Machine flag, wall-clock only: same
    # per-iteration weights (pushed + ACKed at submit), sampling RNG stays in
    # the workers, and any server failure falls back to the local nets.
    # Requires collect_workers > 0; default off (serial/ODROID byte-identical).
    infer_server: bool = False
    # Pipelined collection (REGIME, not machine: it changes training semantics).
    # When on, the workers play iteration N+1's games WHILE the GPU updates on
    # iteration N's batch, hiding the update under collection. The behavior
    # policy is then one update STALE relative to the policy being optimized --
    # PPO's importance ratio + clip absorb exactly this kind of lag (ratios
    # simply don't start at 1), visible as a higher approx_kl floor. Off by
    # default; requires collect_workers > 0 (a serial trainer cannot overlap).
    pipeline_collect: bool = False
    # Streamed collection (REGIME; implies pipeline_collect). Round-robin chunking
    # gives every worker ONE game per iteration, so the iteration waits on its
    # single longest game while the rest of the pool idles (measured 2026-08-22 on
    # the 128-core box: ~20 cores busy of 120 workers during collect). Streaming
    # submits every spec as its own task, keeps `stream_depth` iteration-sized sets
    # in flight, and each iteration consumes the next games_per_iter games in
    # COMPLETION order, then tops the pool up with one set on the current weights.
    # A game's behaviour policy is the weights at its submit time (local nets) or
    # the server's current weights (served forwards; old_logp always matches what
    # sampled) -- up to ~stream_depth updates stale for the local path. Short
    # (scenario) games are consumed sooner than long ones; the batch's game-length
    # mix is unchanged in expectation.
    collect_stream: bool = False
    stream_depth: int = 2
    # POSIX shared-memory result pool: workers write each game's arrays into a pooled
    # block (reused, pages stay resident) instead of a fresh create/unlink per game,
    # which cost the trainer ~1.5 s of munmap per 360 games. 0 = auto-size in the
    # trainer: (stream_depth + 1) * games_per_iter + workers. -1 = per-game blocks.
    # A block must fit one game (~44 KB/decision in fp16; 64 MB ~ 1,500 decisions,
    # else the per-game fallback).
    shm_pool_blocks: int = 0
    shm_block_mb: int = 64

    # ── Opponent pool / PFSP (prioritized fictitious self-play) ──────────────
    # Fraction of each iteration's games the learner plays against a POOL opponent
    # (sampled from the league below) instead of mirror self-play. 0.0 -> pure
    # self-play (original behaviour). Only the learner seat's transitions are
    # trained; the opponent's are off-policy and never buffered.
    pool_frac: float = 0.25
    # League = scripted anchors (also the eval anchors) + a ring of frozen past-self
    # snapshots (true fictitious self-play). league_size is the past-self ring length
    # (0 -> anchors only). A snapshot is appended every league_every-th status report:
    # at 1 (legacy) the ring spans league_size reports (~2h at a 15-min cadence), so
    # every "past self" is a near-clone; spacing the snapshots widens the population's
    # time horizon, letting PFSP hard-mode punish cycling (an old self that beats the
    # current policy gets upweighted until the regression is re-fixed).
    # "heuristic" is v1.0 — the eval anchor and the run's long-standing opponent;
    # "heuristic_1_1"/"heuristic_1_2" (frozen at their releases) and
    # "heuristic_1_3" (current testbench mainline, evaluator off) are POOL
    # opponents only (never the eval anchor, so the vs-heuristic baseline
    # stays comparable).
    pfsp_anchors: tuple = ("random", "attacker", "heuristic", "heuristic_1_1",
                           "heuristic_1_2", "heuristic_1_3")
    league_size: int = 8
    league_every: int = 1
    # Opponent sampling priority over the learner's per-opponent win-rate `x`:
    #   "hard" -> (1-x)^pfsp_p  : focus on opponents you LOSE to (default)
    #   "var"  -> x*(1-x)       : focus on EVEN matchups (AlphaStar main-agent style)
    # pfsp_eps floors every member's weight so nothing starves; pfsp_wr_ema is the
    # EMA rate for updating a member's win-rate from pool-game outcomes.
    pfsp_mode: str = "hard"
    pfsp_p: float = 2.0
    pfsp_eps: float = 0.05
    pfsp_wr_ema: float = 0.1

    # ── Scenario-based curriculum (opt-in; 0.0 -> no scenarios, behaviour unchanged) ──
    # Fraction of each iteration's games seeded from a short, targeted SCENARIO start-
    # state instead of a full game. Scenarios shape only the initial-state distribution
    # + termination; reward stays terminal ±1. The remaining (1 - scenario_frac) games
    # split into self-play / PFSP pool exactly as before. Judge progress on the full-game
    # vs-heuristic eval ONLY — scenario win-rates are debug, never a success metric.
    scenario_frac: float = 0.0
    # Fold the scenarios INTO the main PFSP opponent league instead of the fixed
    # scenario_frac carve-out: each registered scenario (positive weight) becomes a
    # league member competing with the anchors/past-selves for the pool_frac budget,
    # so its play rate floats with the learner's difficulty on it rather than being
    # pinned to a fixed combined share. Takes precedence over scenario_frac (which
    # is forced to 0 when this is set). Telemetry is unchanged: scenario games are
    # still reported on the [scenario] line / opp_scenario, never in the league's
    # paren counts.
    scenarios_in_pool: bool = False
    # relative sampling weights over registered scenarios (see fishrl.train.scenarios).
    # NOTE: every registered scenario must appear here — the legacy carve-out's
    # sample_scenario_name treats a MISSING name as weight 0 (excluded), while the
    # pool path defaults it to 1.0; listing them all keeps the two modes agreeing.
    scenario_weights: dict = field(
        default_factory=lambda: {"known_threat": 1.0, "known_threat_random": 1.0,
                                 "board_presence": 1.0, "deckout": 1.0,
                                 "survive_lethal": 1.0, "survive_lethal_vision": 1.0,
                                 "survive_lethal_single": 1.0,
                                 # envelope-constructed set (2026-08-21, scenarios/constructed.py)
                                 "fish_war": 1.0, "response_window": 1.0,
                                 "response_window_bend": 1.0, "protect_the_fish": 1.0,
                                 "removal_in_hand": 1.0, "deckout_short": 1.0,
                                 "deckout_with_fish": 1.0, "lethal_on_board": 1.0,
                                 "steer_the_top": 1.0, "undoing_call": 1.0,
                                 # FoF split/pick + opening race (2026-08-24)
                                 "fof_split": 1.0, "fof_pick": 1.0,
                                 "opening_race": 1.0,
                                 # plateau mine (2026-08-26)
                                 "hold_the_answer": 1.0, "deckout_stack": 1.0,
                                 # obs_ctx warm-up batch (2026-08-26)
                                 "read_the_target": 1.0, "tutor_fetch": 1.0,
                                 "arrange_the_top": 1.0})
    # scenarios_in_pool only: a flat multiplier on every scenario member's PFSP
    # sampling weight (composes with the per-scenario scenario_weights prior).
    # Scenario episodes are far shorter than full games (~1/4 the decisions), so
    # boosting their PLAY-COUNT share costs sub-proportional wall-clock — and the
    # pool_frac cap still bounds the whole pool slice, mirror self-play keeps the
    # rest. 1.0 restores the old behaviour.
    scenario_boost: float = 3.0
    # Probability that a scenario game rolls SELF-PLAY: both seats the current
    # policy (both seats' transitions train) instead of the v1.3 engine seat.
    # 2026-08-27: at ~0.64-0.70 vs the script, scenario reps risk
    # training script-exploits and only ever teach the responder side. Kept a
    # MIX (never 1.0) — the scripted seat is the curriculum's only external
    # pressure and the self-play-blind precedent (telegraphing) stands. The
    # roll is the episode rng's first draw: same seed -> same board either
    # mode, and the trainer recomputes the mode from the seed for per-mode
    # telemetry (scenarios.selfplay_mode). Runtime knob (resume-tunable).
    scenario_selfplay_frac: float = 0.0

    # PPO
    clip: float = 0.2
    ppo_epochs: int = 4
    # Passes of the CRITIC over each batch (independent of ppo_epochs, the actor's
    # passes). 1 = the critic fits each batch once: every held-out benchmark
    # (2026-08-21) peaked on the first pass, and the in-batch vs held-out Brier gap
    # (0.03-0.05 vs 0.21-0.23) is per-batch memorisation.
    critic_epochs: int = 1
    # Critic target blend: soft label (1-b)*y_p1 + b*(ret_p1+1)/2, where ret_p1 is the
    # seat-frame lambda-return in the p1 frame. 0 = pure terminal-outcome BCE.
    critic_td_mix: float = 0.0
    # Temporal-consistency penalty on the critic: lam * mean (p(s) - p(s'))^2 over
    # pairs where s' is the same seat's next decision in the same game and turn, with
    # no opponent decision between, AND s was a mana-payment step (the information-
    # free tap/allocate chain inside one cost). Strategic choices (targets, piles,
    # orderings, combat) are deliberately excluded: their advantage IS V(s') - V(s).
    critic_consistency: float = 0.0
    minibatch: int = 1024
    # Separate actor / critic optimizers (Adam), each with its own gradient clip, on a
    # shared schedule: linear warmup over lr_warmup_iters, then cosine decay to
    # lr_min_frac of the peak by lr_decay_iters (held there after; 0 = no decay).
    lr_actor: float = 3e-4
    lr_critic: float = 3e-4
    lr_warmup_iters: int = 200
    lr_decay_iters: int = 0
    lr_min_frac: float = 0.1
    grad_clip_actor: float = 1.0
    grad_clip_critic: float = 1.0
    ent_start: float = 0.02
    ent_end: float = 0.005
    # Gradient-noise-scale probe cadence (iterations); it costs one host sync per
    # actor minibatch of epoch 0 on the iterations it runs. 0 = off.
    gns_every: int = 100
    # bf16 autocast for the update and the inference server (CUDA only), and
    # torch.compile of the update forward.
    amp: bool = True
    compile: bool = False

    # schedule
    warmup_games: int = 64
    warmup_epochs: int = 3
    iters: int = 100            # <= 0 means UNBOUNDED (run until signal / max_seconds)
    ent_anneal_iters: int = 3000  # entropy-anneal horizon used when iters <= 0 (unbounded)
    # Cyclical entropy RE-HEATING for very long unbounded runs: AFTER the initial
    # anneal the coefficient follows a cosine sawtooth, jumping to ent_reheat_peak at
    # the start of each period and decaying back to ent_end over it. 0 = disabled.
    ent_reheat_period: int = 0
    ent_reheat_peak: float = 0.02

    # model (actor and critic share the architecture, not the weights)
    d_model: int = 128          # card-token width
    tf_layers: int = 2          # transformer blocks over the card tokens (0 = none)
    tf_heads: int = 4
    ctx_dim: int = 512          # context vector width (per-zone pools + [CLS] + globals)
    critic_hidden: tuple = (512, 256)

    # status reporting: train() consolidates per-iter logs into ONE status line emitted
    # every `report_every_seconds` of wall-clock (default hourly), plus a final line.
    # Each line carries window-mean losses, critic calibration on the latest batch,
    # and current win-rates vs the frozen-self / random / attacker /
    # heuristic anchors (`report_winrate_games` games each, fixed eval seeds so the
    # trend is comparable across reports). Lower the interval for finer-grained logs.
    # report_winrate_games <= 0 SKIPS the inline panel entirely (it is single-threaded and
    # blocks the loop) -- the long-running service does this and runs the parallel,
    # out-of-band evaluator (fishrl.eval.parallel_panel) on a systemd timer instead.
    report_every_seconds: float = 3600.0
    report_winrate_games: int = 30
    # crash-recovery checkpoint cadence -- decoupled from the (expensive) report cadence so
    # state is saved often (cheap, no eval) without running the win-rate panel each time.
    checkpoint_every_seconds: float = 900.0
    # near-live telemetry ticks: one lightweight row per ITERATION (losses, transitions,
    # collect/update seconds) flushed to <ckpt-dir>/ticks.json at most this often, ring-
    # capped (fishrl.serve streams them over SSE -- reports stay the hourly durable record).
    # <= 0 disables. Trainer-only, single writer, atomic replace: readers never lock.
    tick_every_seconds: float = 60.0
    keep_last_checkpoints: int = 3    # numbered step_*.pt milestones to retain
    # Permanent archive cadence: every N iterations write archive_{it}.pt, which is
    # NEVER pruned (unlike the rolling step_*.pt milestones) — the run's long-term
    # history for later comparison/rollback. <= 0 disables.
    archive_every_iters: int = 10_000
    # Weight of the critic's deckout-winner aux head loss (resume-tunable; 0 = off).
    critic_deckout_aux: float = 0.0
    # choose_text_change action treatment: "guided" / "full" / "auto" (spaces/masking.py).
    text_change_mode: str = "guided"
    device: str = "cpu"          # "cpu" | "cuda" (set via resolve_device / --gpu)
    seed: int = 0
    ckpt_dir: str = "checkpoints"

    def ent_at(self, it: int, horizon: int) -> float:
        """Linearly anneal entropy from ent_start -> ent_end over `horizon` iters, then
        hold at ent_end. `horizon` lets the unbounded loop (iters <= 0) anneal over a finite
        window (ent_anneal_iters) instead of dividing by a non-positive iter count."""
        if horizon <= 1:
            return self.ent_end
        frac = min(it / (horizon - 1), 1.0)
        return self.ent_start + frac * (self.ent_end - self.ent_start)

    def ent_coef(self, it: int) -> float:
        horizon = self.iters if self.iters > 0 else self.ent_anneal_iters
        if self.ent_reheat_period > 0 and it >= horizon:
            # past the initial anneal: cosine sawtooth from ent_reheat_peak down to ent_end,
            # restarting every ent_reheat_period iters. phase 0 -> peak, phase 1 -> floor.
            import math
            phase = ((it - horizon) % self.ent_reheat_period) / self.ent_reheat_period
            decay = 0.5 * (1.0 + math.cos(math.pi * phase))          # 1 -> 0 across a period
            return self.ent_end + decay * (self.ent_reheat_peak - self.ent_end)
        return self.ent_at(it, horizon)

    def lr_scale(self, it: int) -> float:
        """Multiplier on lr_actor / lr_critic at iteration `it`: linear warmup over
        lr_warmup_iters, then cosine decay to lr_min_frac by lr_decay_iters (held
        there after); lr_decay_iters <= 0 keeps the peak after warmup."""
        import math
        if self.lr_warmup_iters > 0 and it < self.lr_warmup_iters:
            return (it + 1) / self.lr_warmup_iters
        if self.lr_decay_iters <= self.lr_warmup_iters:
            return 1.0
        span = self.lr_decay_iters - self.lr_warmup_iters
        frac = min(max(it - self.lr_warmup_iters, 0) / span, 1.0)
        return self.lr_min_frac + (1.0 - self.lr_min_frac) * 0.5 * (1.0 + math.cos(math.pi * frac))
