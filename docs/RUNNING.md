# Running the stack

How to install, run, train, evaluate and deploy `fishrl`. The project overview, training history and results are in the [README](../README.md).

Adversarial machine learning agents for the game of Forgetful Fish aka Dandân.

> **Status: v4 (this branch).** A fresh-start architecture: packed card tokens,
> a transformer backbone and a pointer action head (see
> [`docs/DESIGN.md` Part 6](DESIGN.md#part-6)). The concluded v3 run
> (`checkpoints-v3/best.pt`, ~0.75 vs the v1.3 heuristic) and its story in
> [`docs/FINAL-REPORT.md`](FINAL-REPORT.md) load only from the `main` branch.

`fishrl` wraps a complete Forgetful Fish rules engine (vendored from the Website
project under `fishrl/forgetful_fish/`, logic unmodified) as a **PettingZoo AEC**
two-agent, imperfect-information self-play environment with a flat masked action
space and a fixed-size tensor observation.

This page covers **how to run** the stack. For **why it is built this way** — the RL
theory and techniques, the design decisions and the measurements behind them, and the
full telemetry field reference (plus the traps that bite anyone plotting the history) —
see [`docs/DESIGN.md`](DESIGN.md).

## Install

```bash
pip install -e .            # numpy, pettingzoo, gymnasium, torch  (+ .[dev] for pytest)
```

`requirements.txt` is the deploy lock (torch pinned to the running minor version);
`pyproject.toml` keeps loose floors for library use.

## Quickstart — random self-play

```python
import numpy as np
from fishrl.selfplay.pettingzoo_api import env

e = env()
e.reset(seed=0)
for agent in e.agent_iter():
    obs, reward, term, trunc, info = e.last()
    if term or trunc:
        e.step(None)
    else:
        legal = np.flatnonzero(obs["action_mask"])   # mask is the legality contract
        e.step(int(np.random.choice(legal)))
print(e.unwrapped.g.result)                          # {"status": "p1_wins", ...}
```

## Evaluate a policy vs the built-in heuristic AI

```python
from fishrl.opponents.heuristic import evaluate
from fishrl.opponents.random_masked import RandomMaskedPolicy
print(evaluate(RandomMaskedPolicy().act, n_games=20))   # win/loss record
```

## Ceiling study (GOAL.md 5.1)

A clairvoyant search player against each heuristic bot. It sees every hidden card and
the engine's random state, so a cloned game replays the future exactly. At each of its
decisions it tries every legal choice (a whole compound decision, or a cast with its
target and payment, counts as one), lets the bot answer, and rolls the rest of the
game out with each heuristic in the portfolio playing its seat. It plays the first
choice that wins and hands its seat to that heuristic; otherwise it plays the
best-scoring choice and searches again at the next decision.

```bash
python -m fishrl.eval.ceiling --pairs 20 --workers 8 --out ceiling-pilot.jsonl
```

```bash
python -m fishrl.eval.ceiling --pairs 1000 --workers 16 --out ceiling.jsonl --resume
```

```bash
python -m fishrl.eval.ceiling --seeds-from ceiling.jsonl --depth 2 --budget 100000 --workers 16 --out ceiling-deep.jsonl
```

Every game appends one JSON line, so a stopped study resumes with `--resume`. The summary
gives each bot's win rate with its paired 95% interval, endings, play/draw splits,
the heuristic each game committed to, seconds per game, the lost seeds, and the
study's own limits per game:
- `diverged`: a win found in a clone that the real game did not reproduce;
- `budget_exhausted`: the game ran out of rollouts (`--budget`) and committed to its
  best line so far;
- `capped`: a decision with more choices than `--compound-cap`, sampled at random;
- `rollout_errors`, `truncated`, and game errors.

Seeds start at 900,000,000, a band of the study's own; never train or eval on it.
Before it commits, the searcher plays through the learner's own windows and masks, so
the limits in DESIGN.md 6.1 apply to it too. After it commits, the heuristic plays at
engine level.

## Self-play training stack

Adversarial self-play with masked PPO over a shared actor and a separate critic:

- **Actor** (`models/policy.py`): the card-token backbone (`models/backbone.py`)
  over the seat's fair observation, then a **pointer head** -- every slot action
  (play hand card i, tap/activate permanent i, pick candidate k) is scored from the
  contextualised token of the card it refers to; the remaining actions from the
  pooled context vector.
- **Critic** (`models/estimators.py`): the same backbone architecture (own weights)
  over the critic observation -- p1-oriented, both hands visible, exact per-name
  library counts -- giving **P(p1 wins)** plus a deckout-winner auxiliary head.
- **Belief**: the actor's observation carries the analytic bookkeeper
  (`obs/belief.py`): per-name expected counts of the opponent's hand and the unseen
  pool, a pure function of public information.

```python
from fishrl.train.config import Config
from fishrl.train.train_loop import train, build_models
cfg = Config(iters=50, games_per_iter=8)       # CPU-friendly defaults
models = train(cfg, build_models(cfg))          # critic warmup -> PPO self-play

from fishrl.eval.metrics import winrate_vs_random, winrate_vs_heuristic, critic_metrics, collect_eval_batch
print(winrate_vs_random(models), winrate_vs_heuristic(models))
print(critic_metrics(collect_eval_batch(models)))
```

Or run the end-to-end demo: `python -m fishrl.eval.smoke`.

### Running (CPU by default, `--gpu` to use CUDA)

The runnable entry points take a `--gpu` flag (falls back to CPU with a warning if
CUDA isn't available). The engine is pure Python, so collection runs in CPU worker
processes (`--collect-workers N`); `--infer-server` batches every worker's actor
forwards on the GPU (CUDA graphs, bf16), and the PPO update runs there too.

```bash
python -m fishrl.train --iters 200                           # bounded run
python -m fishrl.train --gpu --collect-workers 16 --infer-server --compile
python -m fishrl.eval.smoke --gpu                            # short demo + metrics
```

Architecture flags (`--d-model`, `--tf-layers`, `--tf-heads`, `--ctx-dim`,
`--critic-hidden`, `--text-change`) apply to a fresh run only; a resume reads them
from the checkpoint and refuses weights trained against a different observation
layout (`encoder.LAYOUT_ID`).

### Opponent pool / PFSP league

By default a fraction of each iteration's games is played against a **league**
opponent instead of mirror self-play: the scripted anchors (random / attacker /
heuristic / heuristic_1_1) plus a ring of frozen past-self snapshots (one appended
per status report). Only the learner seat's transitions are trained. Opponents are
sampled by prioritized fictitious self-play over the learner's per-opponent
win-rate. Two heuristic versions exist: `heuristic` is **v1.0**
(`forgetful_fish/ai.py`) — the long-standing training opponent, the vs-heuristic
eval anchor, and the scenario bot; `heuristic_1_1` is **v1.1**
(`forgetful_fish/ai_v1_1.py`, the stronger testbench line, ~65% vs v1.0) and is a
POOL opponent only, so the eval baseline stays comparable across the run.

- `--pool-frac` (default 0.25) — fraction of games vs a league opponent; 0 = pure self-play
- `--pfsp-mode` (`hard` default | `var`) — `hard` favours opponents you lose to; `var` favours even matchups
- `--league-size` (default 8) — length of the frozen past-self ring; 0 = anchors only

### Scenario curriculum (`--scenario-pool`)

`--scenario-pool` makes each registered scenario (with a positive
`--scenario-weight`) a member of the PFSP league, so scenario games come out of the
`--pool-frac` budget and each scenario's play rate floats with the learner's
difficulty on it. A scenario game starts from a short, targeted start-state
instead of a full game. Scenarios shape only the initial state + termination;
reward stays terminal ±1. The registry (`fishrl/train/scenarios/`) includes:

- `known_threat` — a card-advantage spell sits on top of the shared library; deny it (counter it or manipulate a dud on top) before the empty-handed bot draws it. Curated counter+manipulation grip.
- `known_threat_random` — same denial test with a random 7-card grip: answer the threat (or recognise you can't) with whatever you hold.
- `board_presence` — both seats at 4 life, one creature each, all other creatures stripped: a tight stack fight over the pivotal creature.
- `deckout` — creatures exiled, 40-card shared library: a pure card-advantage / deckout race.
- `survive_lethal` — agent at 4 life facing untapped Dandâns with a random grip; survive the swing back.
- `survive_lethal_vision` — same, but a Vision Charm is guaranteed in grip (its land mode turns off the Islands the Dandâns need) — measures whether the agent finds and casts the clean answer.

Scenario win-rates are logged per scenario but are a **curriculum signal only** —
judge progress on the full-game vs-heuristic eval.

### Long offline runs: checkpointing, resume, and the systemd service

`python -m fishrl.train` checkpoints to `<ckpt-dir>/latest.pt` (atomically) every
`--checkpoint-every-seconds` (default 900) and on SIGTERM/SIGINT, and writes a numbered
milestone at each status report. The checkpoint carries everything needed to resume
seamlessly — all four model state_dicts, the frozen-self anchor, the three optimizers, RNG
state, the iteration counter, and cumulative wall-clock — so a crash/restart loses at most the
in-flight iteration (and never re-runs warmup).

```bash
python -m fishrl.train --resume --iters 0       # resume latest.pt; run forever until stopped
python -m fishrl.train --resume --iters 0 --max-hours 48
```

`--iters 0` runs unbounded; `--resume` continues `latest.pt` if present (a fresh start over an
existing checkpoint requires `--fresh`). On resume the architecture/seed are taken from the
checkpoint (the `--encoder*` flags are ignored, and a mismatch is rejected).

On the training PC (Linux, i7-14700KF, RTX 3060) a session is one command:

```bash
deploy/fishrl-pc.sh                  # resume checkpoints-v4/latest.pt, or fresh-start from train-v4.args
deploy/fishrl-pc.sh --max-hours 12   # extra trainer flags pass through
```

It starts the `fishrl.serve` dashboard (with the "End training session" button) and the
15-minute win-rate panel on the E-cores, then trains in the terminal with 16 P-core collector
workers, the GPU inference server and `--compile`. Ctrl-C checkpoints and keeps the dashboard
up until Enter; the dashboard button closes everything. Closing the terminal also checkpoints
and ends the session, so a run meant to last is started inside tmux
(`tmux new -s fish deploy/fishrl-pc.sh`). The trainer's output is appended to
`<ckpt-dir>/train.log`. A trainer that dies any other way is resumed from `latest.pt` after
30 s, each restart is appended to `<ckpt-dir>/restarts.log`, and three deaths in a row that
saved nothing new end the session. The trainer's own exit codes: 3 (too many games raised in
the workers) and 4 (`--gpu` given and CUDA not available, which is what a graphics driver
updated under a running system looks like until the next reboot) are not resumed; 5 (no
iteration finished in 30 minutes, so the process ended itself) is. The launcher does not
start on a directory whose trainer is running. `FISHRL_PY` and
`FISHRL_CKPT` override the interpreter (`~/.venv/bin/python`) and the lineage dir.

A `Restart=always` systemd **system** service (`/etc/systemd/system/fishrl-selfplay.service`,
running as the user via `User=`) drives this offline and auto-resumes on crash/reboot
(not after the trainer's exit codes 3 and 4).
The unit files and launcher scripts are committed under [`deploy/`](../deploy/) (see its
README for install paths and the stale `--user` unit to ignore). Windows is also
supported — see [`deploy/WINDOWS.md`](../deploy/WINDOWS.md) for setup, `--reserve-cores`,
`--collect-workers`, the `fishrl.serve` dashboard, relay training, and
`fishrl.transfer` (zip export/import of a run between machines):

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now fishrl-selfplay
journalctl -u fishrl-selfplay -f                 # follow the hourly status lines
```

The unit caps BLAS/torch threads (`OMP_NUM_THREADS` etc.) to share the box politely and sets
`TimeoutStopSec=150` so the graceful checkpoint finishes before SIGKILL on stop/restart.

**Win rates run out-of-band.** The inline panel is single-threaded and blocks the loop, so the
service passes `--report-winrate-games 0` (skip it) and a separate timer evaluates instead.
`fishrl.eval.parallel_panel` reads `latest.pt` and fans the games for each anchor across worker
processes (one BLAS thread each — parallelism is across processes), so a 100-game panel finishes
in a few minutes on the spare cores *without* pausing training. torch is seeded per chunk, so the
panel is reproducible for a fixed checkpoint + worker count (hour-over-hour deltas reflect the
policy, not sampling noise).

```bash
python -m fishrl.eval.parallel_panel --ckpt-dir checkpoints --n-games 100   # one-off
sudo systemctl enable --now fishrl-eval.timer                               # hourly, logs [eval ...]
journalctl -u fishrl-eval.service -f
```

**Best checkpoint.** Each panel also rolls `<ckpt-dir>/best.pt` (a full, resume-able snapshot; the
winning panel is recorded in `best.json`). A panel's score is its lowest win-rate over the scripted
anchors, counted on the games the panel played itself. Each panel also has the stored best play as
many games again on seeds of their own and scores that replay the same way; the mean of the replay
scores is the bar (`best_score` in `best.json`, with the scores in `replay_scores`), and the new
checkpoint replaces the stored best when its score is higher than the bar by more than two standard
errors of the difference. It is saved from the in-memory payload that was just evaluated, so it always
matches the reported rate even though the trainer overwrites `latest.pt` mid-eval. Pass
`--no-best` to skip it.

**Machine-readable history: `stats.json`.** Both processes also append to
`<ckpt-dir>/stats.json` (flock + atomic write, see `fishrl/train/stats.py`): the trainer
adds a `"reports"` record at each status report, the eval service an `"evals"` record at
each panel — the plottable companion to the journald lines. History from before
`stats.json` existed can be recovered from journald with
`python -m fishrl.eval.backfill_stats --ckpt-dir checkpoints` (idempotent; live rows win).

Key design points: one shared policy plays both seats; each env step (including
compound-decision sub-steps) is one PPO transition; per-seat GAE uses a single
zero-sum sign convention (`V_p1 = -V_p2`, guarded by `tests/test_perspective.py`).
The actor and critic have separate optimizers and gradient clips on a shared
warmup/cosine LR schedule (`--lr-actor`, `--lr-critic`, `--lr-warmup-iters`,
`--lr-decay-iters`); the actor trains on choice steps only (a forced step carries no
gradient), the critic on every step.

### Observation (`obs/encoder.py`)

The observation is ``[95 card tokens x CARD_F] [globals] [index map]``, packed on
the CPU: only occupied cards, zone by zone, each token carrying its zone as a
one-hot field. A token holds the card's identity (name one-hot, or "unknown" for a
hidden card), its effective and text-referenced basic land types (text changes are
fully visible, permanent vs until-end-of-turn separately), stats and status
(tapped, summoning-sick, controller, phased out), and relational fields: attacker
link ids with matching ids on blockers, a depth id on each stack object with the
matching "targeted by" bit on its target, stack kind and chosen mode, true depth
for known library cards, and the acting seat's in-progress compound arrangement.
The index map tells the pointer head which token each slot action refers to.
Visibility is enforced in the encoder: the opponent's unseen hand cards are
identity-free tokens, unknown library cards are absent, and the opponent's
decision context is hidden (`tests/test_obs_aliasing.py`).

### Model (`models/backbone.py`)

A shared card encoder (name embedding + feature MLP, LayerNorm), a [CLS] token
projected from the globals, `--tf-layers` Pre-LN transformer blocks whose attention
carries a learned relational bias on the stack-target and blocker-attacker links,
then per-zone masked mean and max pooling into a context vector. Shapes are static
throughout, so the forward is CUDA-graph and `torch.compile` friendly.

## Layout

```
fishrl/
  forgetful_fish/   vendored rules engine (state, engine, cards, ai) - do not edit
  data/             fish_cards.json (the 80-card decklist), buffer.py (rollout buffer)
  env/              aec_env.py (FishAEC), driver.py, apply.py
  spaces/           action_space.py, masking.py, compound.py, candidates.py
  obs/              encoder.py, belief.py, vocab.py
  models/           backbone.py, policy.py, estimators.py
  opponents/        random_masked.py, attacker.py, heuristic.py
  selfplay/         pettingzoo_api.py (env / raw_env factory)
  train/            config.py, train_loop.py, ppo.py, collector.py, pcollect.py,
                    inference.py, pfsp.py, scenarios/, checkpoint.py, stats.py, ...
  eval/             metrics.py, parallel_panel.py, seat_report.py, smoke.py,
                    backfill_stats.py, heuristic_duel.py, ceiling.py
  tests/            pytest suite
deploy/             systemd units + launchers for the offline service (see deploy/README.md)
```

## Design notes

- **Agent-as-human-seat.** The engine is run as a two-human game
  (`new_multiplayer_game`, both seats `is_ai=False`); it pauses at every decision
  by setting `g.pending`. The env treats each learning agent as such a seat — no
  edits to the rules core. `g.pending.player` is the sole turn authority (turn
  order is *not* strictly alternating).
- **Masked action space** (`Discrete`, see `fishrl/spaces/action_space.py`): cards
  are addressed by zone-slot index; combinatorial decisions (scry, blocks,
  Fact-or-Fiction split, ...) are accumulated by an env-side builder and only sent
  to the engine once well-formed. Every unmasked action is guaranteed accepted.
- **Observations** enforce hidden-information legality in the encoder (no
  opponent-hand / unknown-library / opponent-decision leakage), guarded by
  `tests/test_obs_aliasing.py`.
- **Reward**: sparse terminal ±1 (zero-sum). `stops_mode="default"` gives priority at
  a seat's own upkeep, mains and combat and at the opponent's upkeep, combat and end step;
  `"full"` gives it at every step. Either way the env passes a grant where PASS is
  the only legal action.

## Test

pytest is the only dev dependency (`pip install -e .[dev]`):

```bash
python -m pytest -q
```
