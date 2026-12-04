"""Self-play training entry point.

    python -m fishrl.train --iters 200                              # bounded run
    python -m fishrl.train --resume --iters 0                       # resume + run forever
    python -m fishrl.train --gpu --iters 200                        # on CUDA

Runs warmup + PPO self-play with crash-safe checkpointing to `<ckpt-dir>/latest.pt`. On
`--resume` it restores the latest checkpoint (models + optimizers + RNG + iteration counter)
and continues; `--iters 0` runs indefinitely until SIGTERM/SIGINT (graceful checkpoint).
"""
from __future__ import annotations

import argparse
import os
import sys
import time

from fishrl.train.threads import DEFAULT_RESERVE, preconfigure

# BEFORE the imports below: BLAS/OpenMP read the *_NUM_THREADS env vars once,
# when torch loads its native libraries. fishrl.train.threads is torch-free.
_N_THREADS = preconfigure()

from fishrl.eval.metrics import collect_eval_batch, critic_metrics, panel_winrates     # noqa: E402
from fishrl.train import checkpoint as ckpt                                            # noqa: E402
from fishrl.train.config import Config, resolve_device                                 # noqa: E402
from fishrl.train.train_loop import (GAME_ERRORS_EXIT, NO_GPU_EXIT, TooManyGameErrors,  # noqa: E402
                                     build_models, config_from_checkpoint, train)

def main():
    ap = argparse.ArgumentParser(description="Self-play training for fishrl.")
    ap.add_argument("--gpu", action="store_true", help="train on CUDA if available")
    ap.add_argument("--iters", type=int, default=100, help="iteration cap; <=0 runs unbounded")
    ap.add_argument("--games-per-iter", type=int, default=8)
    ap.add_argument("--minibatch", type=int, default=Config.minibatch,
                    help="PPO minibatch size. The actor's minibatches cover choice steps "
                         "only; the critic's cover every step. Changes gradient noise: a "
                         "training-dynamics knob, not free.")
    ap.add_argument("--collect-workers", type=int, default=Config.collect_workers,
                    help="collector worker processes per iteration (0 = serial, the "
                         "historic path; parallelism is across processes, torch pinned "
                         "to 1 thread each -- see fishrl.train.pcollect)")
    ap.add_argument("--collect-affinity", default=Config.collect_affinity,
                    help="comma-separated logical-processor indices the collector "
                         "workers are restricted to (machine flag; keeps them off "
                         "slow E-cores on hybrid CPUs -- see Config.collect_affinity)")
    ap.add_argument("--infer-server", action="store_true",
                    default=Config.infer_server,
                    help="MACHINE: batch all collector workers' learner forwards on "
                         "one server process on the training device instead of "
                         "batch-1 per worker on CPU. Wall-clock only -- same weights "
                         "per iteration, worker-side sampling, local fallback on "
                         "failure. Requires --collect-workers > 0.")
    ap.add_argument("--pipeline-collect", action="store_true",
                    default=Config.pipeline_collect,
                    help="REGIME: collect iteration N+1's games while updating on N's "
                         "batch (one-update-stale behavior policy; PPO's ratio absorbs "
                         "it). Requires --collect-workers > 0.")
    ap.add_argument("--collect-stream", action="store_true", default=Config.collect_stream,
                    help="REGIME: one task per game, games consumed in completion order "
                         "(no per-iteration straggler wait); implies --pipeline-collect.")
    ap.add_argument("--stream-depth", type=int, default=Config.stream_depth,
                    help="iteration-sized game sets kept in flight under --collect-stream.")
    ap.add_argument("--warmup-games", type=int, default=64)
    ap.add_argument("--pool-frac", type=float, default=Config.pool_frac,
                    help="fraction of each iteration's games played vs a PFSP league "
                         "opponent (sampled by difficulty); 0 = pure self-play")
    ap.add_argument("--pfsp-mode", choices=["hard", "var"], default=Config.pfsp_mode,
                    help="opponent priority: 'hard' favours opponents you lose to, "
                         "'var' favours even matchups")
    ap.add_argument("--league-size", type=int, default=Config.league_size,
                    help="ring length of frozen past-self league members (0 = anchors only)")
    ap.add_argument("--league-every", type=int, default=Config.league_every,
                    help="take a past-self snapshot every Nth status report (default 1 = "
                         "every report). At 1 the ring spans league_size reports (~2h), so "
                         "past selves are near-clones; N>1 widens the population's time "
                         "horizon so PFSP hard-mode can punish cycling. Resume-tunable.")
    ap.add_argument("--scenario-pool", action="store_true", default=Config.scenarios_in_pool,
                    help="fold the scenarios into the main PFSP league (their play rate "
                         "floats with difficulty within --pool-frac)")
    ap.add_argument("--ent-end", type=float, default=Config.ent_end,
                    help="entropy-coefficient FLOOR held after the anneal horizon (the "
                         "sustained exploration level for an unbounded run)")
    ap.add_argument("--ent-anneal-iters", type=int, default=Config.ent_anneal_iters,
                    help="iters over which entropy anneals ent_start->ent_end when --iters<=0. "
                         "Scale to the run: 3000 (~2h) collapses exploration almost immediately "
                         "on a multi-100k-iter run.")
    ap.add_argument("--ent-reheat-period", type=int, default=Config.ent_reheat_period,
                    help="cyclical entropy RE-HEAT period in iters (0 = off). After the anneal, "
                         "the coefficient sawtooths ent_reheat_peak->ent_end every period, to "
                         "escape self-play local optima on a very long run.")
    ap.add_argument("--ent-reheat-peak", type=float, default=Config.ent_reheat_peak,
                    help="peak entropy coefficient at the start of each re-heat cycle")
    ap.add_argument("--scenario-weight", action="append", default=[], metavar="NAME=W",
                    help="override a scenario's PFSP prior weight (repeatable); e.g. "
                         "deckout=0.5 to stop a floored scenario from soaking the pool")
    ap.add_argument("--scenario-selfplay", type=float, default=Config.scenario_selfplay_frac,
                    help="probability a scenario game plays BOTH seats with the current "
                         "policy instead of the v1.3 engine seat (both seats' transitions "
                         "train; keep <1 — the script seat is the curriculum's external "
                         "pressure). Runtime knob, resume-tunable.")
    ap.add_argument("--scenario-boost", type=float, default=Config.scenario_boost,
                    help="scenario-pool mode: flat multiplier on every scenario member's "
                         "PFSP weight (scenario episodes are short, so a >1 boost raises "
                         "their game count at sub-proportional wall-clock cost; 1 = off)")
    # Architecture knobs. FRESH-only: on --resume the architecture is read from the
    # checkpoint (a resized model can't load old weights), so these are ignored there.
    ap.add_argument("--d-model", type=int, default=Config.d_model,
                    help="card-token width d (actor and critic backbones)")
    ap.add_argument("--tf-layers", type=int, default=Config.tf_layers,
                    help="transformer blocks over the card tokens (0 = pooled tokens only)")
    ap.add_argument("--tf-heads", type=int, default=Config.tf_heads)
    ap.add_argument("--ctx-dim", type=int, default=Config.ctx_dim,
                    help="width of the pooled context vector g_ctx")
    ap.add_argument("--critic-hidden", default=None, metavar="A,B",
                    help="critic trunk widths, comma-separated (default 512,256)")
    ap.add_argument("--text-change", choices=["full", "guided", "auto"],
                    default=Config.text_change_mode,
                    help="choose_text_change action space: full (every from/to pair), guided "
                         "{EFFECT, NO-OP}, or auto (EFFECT forced)")
    # runtime knobs (resume-tunable)
    ap.add_argument("--critic-deckout-aux", type=float, default=None,
                    help="weight of the critic's deckout-winner auxiliary loss "
                         "(parity credit; 0 disables the gradient, the head remains). "
                         "Resume-tunable; default = the checkpoint's value (fresh: 0).")
    ap.add_argument("--critic-epochs", type=int, default=Config.critic_epochs,
                    help="passes of the critic over each batch (the actor gets "
                         "--ppo-epochs); 1 = fit each batch once (curbs per-batch "
                         "memorisation). Resume-tunable.")
    ap.add_argument("--ppo-epochs", type=int, default=Config.ppo_epochs,
                    help="passes of the actor over each batch's choice steps")
    ap.add_argument("--critic-consistency", type=float, default=Config.critic_consistency,
                    help="critic temporal-consistency penalty weight on mana-payment "
                         "pairs (same seat, same turn, adjacent). Resume-tunable.")
    ap.add_argument("--ent-start", type=float, default=Config.ent_start,
                    help="entropy coefficient at the START of the anneal (default 0.02). "
                         "Lower it for a warm-started policy that must not be re-inflated.")
    ap.add_argument("--lr-actor", type=float, default=Config.lr_actor,
                    help="peak Adam LR of the actor optimizer. Resume-tunable: the "
                         "schedule re-asserts it every iteration.")
    ap.add_argument("--lr-critic", type=float, default=Config.lr_critic,
                    help="peak Adam LR of the critic optimizer. Resume-tunable.")
    ap.add_argument("--weight-decay", type=float, default=Config.weight_decay,
                    help="AdamW weight decay on weight matrices (resume-tunable)")
    ap.add_argument("--lr-warmup-iters", type=int, default=Config.lr_warmup_iters,
                    help="linear LR warmup from 0 over this many iterations")
    ap.add_argument("--lr-decay-iters", type=int, default=Config.lr_decay_iters,
                    help="cosine LR decay to --lr-min-frac of the peak by this iteration "
                         "(held after; <= warmup = no decay)")
    ap.add_argument("--lr-min-frac", type=float, default=Config.lr_min_frac)
    ap.add_argument("--grad-clip-actor", type=float, default=Config.grad_clip_actor)
    ap.add_argument("--grad-clip-critic", type=float, default=Config.grad_clip_critic)
    ap.add_argument("--amp", default=Config.amp, action=argparse.BooleanOptionalAction,
                    help="bf16 autocast for the CUDA forwards (logits and losses stay fp32)")
    ap.add_argument("--compile", action="store_true", default=Config.compile,
                    help="torch.compile the update forwards")
    ap.add_argument("--gns-every", type=int, default=Config.gns_every,
                    help="gradient-noise-scale probe every N iterations (0 = off)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpt-dir", default="checkpoints")
    ap.add_argument("--resume", action="store_true",
                    help="resume from <ckpt-dir>/latest.pt if it exists")
    ap.add_argument("--fresh", action="store_true",
                    help="start fresh, overwriting an existing checkpoint")
    ap.add_argument("--report-every-seconds", type=float, default=3600.0)
    ap.add_argument("--report-winrate-games", type=int, default=30,
                    help="games per opponent in each status-line win-rate panel")
    ap.add_argument("--checkpoint-every-seconds", type=float, default=900.0)
    ap.add_argument("--tick-every-seconds", type=float, default=Config.tick_every_seconds,
                    help="flush per-iteration telemetry ticks to <ckpt-dir>/ticks.json at "
                         "most this often (fishrl.serve streams them; <=0 disables)")
    ap.add_argument("--archive-every-iters", type=int, default=Config.archive_every_iters,
                    help="write a permanent archive_{it}.pt every N iterations "
                         "(never pruned, unlike step_*.pt milestones); <=0 disables")
    ap.add_argument("--max-hours", type=float, default=None,
                    help="optional wall-clock cap (across restarts); omit for indefinite")
    ap.add_argument("--reserve-cores", type=int, default=None,
                    help="keep this many PHYSICAL cores free of training threads "
                         f"(default {DEFAULT_RESERVE} unless *_NUM_THREADS is already set "
                         "in the environment). Applied before torch loads; parsed early.")
    ap.add_argument("--claim", action="store_true",
                    help="take relay ownership of --ckpt-dir even if owner.json says "
                         "another host owns it or the lineage was exported (see "
                         "fishrl.train.ownership; normal handoffs never need this)")
    args = ap.parse_args()

    if _N_THREADS is not None:
        import torch
        torch.set_num_threads(_N_THREADS)             # env caps BLAS; this caps torch's own pool

    if args.gpu:
        import torch
        if not torch.cuda.is_available():
            # A driver updated under a running system leaves CUDA unusable until the
            # next reboot. Training on the CPU instead would run the session at a
            # fraction of its speed for as long as nobody looked.
            print("[gpu] --gpu was given but CUDA is not available (after a driver "
                  "update: reboot); not training on the CPU instead", flush=True)
            sys.exit(NO_GPU_EXIT)
        # TF32 tensor-core matmul path on Ampere+ (the 3060): ~free for RL and faster for
        # the head GEMMs. Harmless on CPU / older GPUs (the flags are simply ignored).
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # Relay guards, both before any state is touched:
    #  * ownership stamp -- is it this host's turn to train this lineage?
    #  * trainer.lock -- is another trainer process live on this dir right now?
    # The lock handle is held (not closed) for the rest of the process; the OS
    # releases it on ANY exit, so `transfer export` can trust a held lock as
    # "trainer is running" and a free one as "safe to cut the zip".
    from fishrl.train import ownership
    from fishrl.train.locks import hold_lockfile
    if args.claim:
        ownership.claim(args.ckpt_dir)
        print(f"[owner] claimed {args.ckpt_dir} for '{ownership.this_host()}'", flush=True)
    refusal = ownership.check(args.ckpt_dir)
    if refusal is not None:
        raise SystemExit(f"[owner] refusing to train: {refusal}")
    # Retry briefly before refusing: is_locked() probes (the dashboard's 1 s
    # status poll, the eval panel's --follow wait) ACQUIRE the lock for a few
    # microseconds each -- a single attempt can land inside one and refuse with
    # no trainer anywhere (observed 2026-08-06: launcher starts dashboard+panel
    # first, trainer lost the race). A real trainer holds the lock CONTINUOUSLY
    # for its whole life, so retrying cannot false-pass; it only rides out probes.
    _trainer_lock = None                                  # noqa: F841 -- held for process life
    for _ in range(12):
        _trainer_lock = hold_lockfile(ownership.trainer_lock_path(args.ckpt_dir))
        if _trainer_lock is not None:
            break
        time.sleep(0.25)
    if _trainer_lock is None:
        raise SystemExit(f"[owner] refusing to train: another trainer is live on "
                         f"{args.ckpt_dir} (trainer.lock is held)")
    # A STOP that predates this trainer is not its to honour. Cleared the moment the
    # lock is held: the dashboard offers its stop button only while it is, so a STOP
    # that appears from here on is a request to this trainer, and a trainer refused
    # above has not touched the one meant for the trainer that holds the lock.
    try:
        os.remove(os.path.join(args.ckpt_dir, "STOP"))
        print("[stop] cleared a stale STOP from a previous session", flush=True)
    except OSError:
        pass

    latest = ckpt.latest_path(args.ckpt_dir)
    have_ckpt = os.path.exists(latest)
    if have_ckpt and not args.resume and not args.fresh:
        ap.error(f"{latest} exists; pass --resume to continue or --fresh to overwrite it")
    resume = args.resume and have_ckpt
    if args.resume and not have_ckpt:
        print(f"[resume] no checkpoint at {latest}; starting fresh", flush=True)

    # --scenario-weight NAME=W overrides, merged over the Config default weights.
    scen_w = dict(Config.__dataclass_fields__["scenario_weights"].default_factory())
    for spec in args.scenario_weight:
        name, _, val = spec.partition("=")
        if not _:
            ap.error(f"--scenario-weight expects NAME=W, got {spec!r}")
        scen_w[name.strip()] = float(val)

    common = dict(device=resolve_device(args.gpu), iters=args.iters,
                  games_per_iter=args.games_per_iter, minibatch=args.minibatch,
                  collect_workers=args.collect_workers,
                  collect_affinity=args.collect_affinity,
                  pipeline_collect=args.pipeline_collect or args.collect_stream,
                  collect_stream=args.collect_stream, stream_depth=args.stream_depth,
                  infer_server=args.infer_server,
                  warmup_games=args.warmup_games,
                  pool_frac=args.pool_frac, pfsp_mode=args.pfsp_mode,
                  league_size=args.league_size, league_every=args.league_every,
                  lr_actor=args.lr_actor, lr_critic=args.lr_critic,
                  weight_decay=args.weight_decay,
                  lr_warmup_iters=args.lr_warmup_iters, lr_decay_iters=args.lr_decay_iters,
                  lr_min_frac=args.lr_min_frac, grad_clip_actor=args.grad_clip_actor,
                  grad_clip_critic=args.grad_clip_critic, amp=args.amp,
                  compile=args.compile, gns_every=args.gns_every,
                  ppo_epochs=args.ppo_epochs,
                  scenarios_in_pool=args.scenario_pool, scenario_weights=scen_w,
                  scenario_boost=args.scenario_boost,
                  scenario_selfplay_frac=args.scenario_selfplay,
                  critic_epochs=args.critic_epochs,
                  critic_consistency=args.critic_consistency,
                  ent_start=args.ent_start,
                  ent_end=args.ent_end, ent_anneal_iters=args.ent_anneal_iters,
                  ent_reheat_period=args.ent_reheat_period, ent_reheat_peak=args.ent_reheat_peak,
                  # resume-tunable runtime knob; None = keep the checkpoint's value
                  **({"critic_deckout_aux": args.critic_deckout_aux}
                     if args.critic_deckout_aux is not None else {}),
                  ckpt_dir=args.ckpt_dir, report_every_seconds=args.report_every_seconds,
                  report_winrate_games=args.report_winrate_games,
                  checkpoint_every_seconds=args.checkpoint_every_seconds,
                  tick_every_seconds=args.tick_every_seconds,
                  archive_every_iters=args.archive_every_iters)
    if resume:
        # architecture + seed MUST match the saved weights -> take them from the checkpoint
        # (the architecture flags are FRESH-only, ignored here).
        saved = ckpt.load_checkpoint(latest, map_location="cpu")["config"]
        cfg = config_from_checkpoint(saved, **common)
    else:
        arch = dict(d_model=args.d_model, tf_layers=args.tf_layers, tf_heads=args.tf_heads,
                    ctx_dim=args.ctx_dim, text_change_mode=args.text_change)
        if args.critic_hidden:
            arch["critic_hidden"] = tuple(int(x) for x in args.critic_hidden.split(","))
        cfg = Config(seed=args.seed, **arch, **common)

    cap = "unbounded" if cfg.iters <= 0 else cfg.iters
    print(f"device: {cfg.device} | iters: {cap} | "
          f"d={cfg.d_model} layers={cfg.tf_layers} heads={cfg.tf_heads} ctx={cfg.ctx_dim} "
          f"critic={cfg.critic_hidden} amp={cfg.amp} compile={cfg.compile} | "
          f"epochs actor/critic={cfg.ppo_epochs}/{cfg.critic_epochs} "
          f"deckout_aux={cfg.critic_deckout_aux} "
          f"consist={cfg.critic_consistency} text_change={cfg.text_change_mode} | "
          f"pool: {cfg.pool_frac:.2f} (pfsp={cfg.pfsp_mode}, league={cfg.league_size}"
          f"x{cfg.league_every}) | ent_end={cfg.ent_end:.3f} "
          f"lr={cfg.lr_actor:g}/{cfg.lr_critic:g} warmup={cfg.lr_warmup_iters} "
          f"decay={cfg.lr_decay_iters} clip={cfg.grad_clip_actor:g}/{cfg.grad_clip_critic:g} | "
          f"resume: {resume} | ckpt: {latest}", flush=True)

    from fishrl.train.keepawake import keep_awake
    keep_awake("training")                            # Windows: no idle-sleep mid-run

    # Stamp each console line with the local time to the minute, so a long console
    # (or a scrollback after a resource-storm hiccup) can be read against the clock.
    # journald adds its own timestamp on the Linux service, so this is redundant-but-
    # harmless there and the [status]/[league] parsers match anywhere in the line.
    def _log(s):
        print(f"[{time.strftime('%m-%d %H:%M')}] {s}", flush=True)

    max_seconds = args.max_hours * 3600.0 if args.max_hours else None
    try:
        models = train(cfg, build_models(cfg), log=_log,
                       max_seconds=max_seconds,
                       resume_path=latest if resume else None, checkpoint_path=latest)
    except TooManyGameErrors as e:
        print(f"[collect] {e}; ending the session", flush=True)
        sys.exit(GAME_ERRORS_EXIT)
    print(f"saved checkpoint -> {latest}", flush=True)

    # higher-game-count final readout for bounded runs (the in-loop status lines use fewer
    # games each). Skipped for the unbounded service, which exits via signal and shouldn't
    # spend tens of seconds on eval during shutdown.
    if cfg.iters > 0:
        print("final win-rates:",
              panel_winrates(models, n_games=100, max_decisions=cfg.max_decisions,
                             text_change_mode=cfg.text_change_mode), flush=True)
        batch = collect_eval_batch(models, n_games=8, text_change_mode=cfg.text_change_mode)
        print("critic:", {k: v for k, v in critic_metrics(batch).items()
                          if not k.startswith("_")}, flush=True)


if __name__ == "__main__":
    main()
