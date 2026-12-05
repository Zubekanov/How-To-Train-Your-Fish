# The goal, and the standard it sets

This document fixes what the project is trying to achieve and how we will know.
[DESIGN.md](DESIGN.md) explains the mechanism and [RUNNING.md](RUNNING.md) how to run
it; where they conflict with this document about what counts as success, this document
wins.

## 1. The target

One fresh run, from randomly initialised networks, within a budget of 48 million
training games, ending with an agent that wins at least 95% of games against **every**
heuristic bot.

The budget is in games, not time. The run goes on whichever rented machine has the
lowest measured cost per game, among offers available for the whole run with margin
to spare; a slower, cheaper machine is preferred to a faster one, whatever the wall
time.

"At least 95%" means the lower end of the 95% confidence interval is at or above 95%,
measured by the protocol in section 4. A point estimate of 95.3% with a margin of 0.4
points does not pass.

The bots, as committed on 2026-12-05 (`engine._HEURISTIC_PROFILES`):

| Profile | Module | Character |
|---|---|---|
| `heuristic` | `ai.py` | v1.0, the long-standing eval anchor |
| `heuristic_1_1` | `ai_v1_1.py` | frozen testbench line |
| `heuristic_1_2` | `ai_v1_2.py` | frozen testbench line, plays deckout |
| `heuristic_1_3` | `ai_v1_3.py` | testbench mainline, combat with rollouts |
| `heuristic_1_3_1` | `ai_v1_3_1.py` | islandless: never plays an Island, wins by decking |
| `heuristic_1_3_2` | `ai_v1_3_2.py` | islandless unless opening an Island pays; combat once both players control one |
| `heuristic_1_4` | `ai_v1_4.py` | v1.3 with trees distilled from v3's best.pt |

These versions are frozen for the purpose of this target. A bot added later joins the
target only by an edit to this document, made before a run starts, never during one.

## 2. Where we stand

The strongest learned agent so far is v3's `best.pt` (iteration 196,263). v3 trained
for 347 hours and 54.6 million games, its actor warm-started from v2, which trained for
382 hours after v1's 622 ([FINAL-REPORT.md](FINAL-REPORT.md)): about 1,350 hours of
training in the lineage. Against each bot, 4,000 games, network in seat p1
(DESIGN.md, Part 1.8):

| | v1.0 | v1.1 | v1.2 | v1.3 | v1.3.1 | v1.3.2 | v1.4 |
|---|---|---|---|---|---|---|---|
| v3 best.pt, % | 92.8 | 88.7 | 82.2 | 75.9 | 39.8 | 38.8 | 63.9 |
| Gap to 95, points | 2.2 | 6.3 | 12.8 | 19.1 | 55.2 | 56.2 | 31.1 |

The bots against each other (10,000 paired games each, `fishrl.eval.heuristic_duel`):
v1.4 beats v1.3 68.5%, v1.3.1 65.5% and v1.3.2 62.8%; v1.3.1 beats v1.3 82.0%.

So the target asks for a far stronger agent than any we have trained, from scratch,
in 48 million games (slightly fewer than v3 alone and far fewer than its lineage),
against bots that include two v3 never beat. The islandless bots are the largest gap: every game against v1.3.1 ends on the library, a line v3 met
only through v1.2.

The v4 calibration run (2,000 iterations at actor LR 3e-4, 2026-12-04) reached 57%
against v1.0 and 20% against v1.3, but it was trained before the opponent-turn
priority windows existed, so it is not a baseline for the target.

## 3. The standard of rigour

95% against every bot leaves a 5% budget for all losses: variance from shuffles and
mulligans, and every systematic weakness. A weakness that costs one game in fifty uses
two fifths of that budget. So:

1. **Rare is not negligible.** A shortcut justified by "it matters in under 1% of games"
   is a cost, not a free simplification. Every limit on what the learner can do or see,
   compared with the rules or the bots, is listed in the register in DESIGN.md (6.1,
   "Deliberate limits on the learner") with what it loses and why it stays. A limit not
   in the register is a bug. Anyone who finds or adds one records it there and says so.
2. **Averages are not enough.** A win rate is reported with its confidence interval and
   broken down by seat (play or draw), by how games end (life total or library), and by
   game length. A metric that can hide a losing class of games behind a winning
   majority is never the only evidence for a claim.
3. **Every claim names its evidence.** A number in a design document or a report says
   how many games, which seeds, which code and which bot produced it. "In practice" and
   "never happens" need a measurement behind them, with the method stated.
4. **Measure before spending.** Anything that costs days of rented GPU time is preceded
   by a cheap check that it can work: the ceiling study (section 5), a calibration run,
   a throughput measurement on the rented machine.
5. **Failures are reported as failures.** A run that misses the target says by how much
   and against which bots. A tripwire that fires stops or changes the run; it is not
   explained away after the fact.

## 4. How success is measured

The final evaluation, run once on the checkpoint the run nominates:

- **Opponents:** each bot in section 1, separately.
- **Games:** 5,000 seed pairs per bot (10,000 games), each seed played once with the
  agent in each seat. Seeds come from a band never used in training or in any eval
  during the run, so best-checkpoint selection cannot have fitted them.
- **Conditions:** the same environment as training (default stops, guided text change,
  decision cap), the agent sampling from its policy as the eval panel does. Greedy
  (arg-max) play is reported alongside, but the headline is the sampled policy.
- **Pass:** for every bot, the lower end of the paired 95% interval is at least 95%.
  If a bot's point estimate passes but its lower bound does not, that bot gets another
  15,000 seed pairs (40,000 games in all, a margin of about 0.2 points) and is judged on
  the total.
- **Reported, not part of the bar:** win rate by seat, endings by life total and by
  library, mean and 95th-percentile game length, truncation rate, and the games lost,
  kept for review.

During the run, evals against every bot use their own fixed seed band, so the curves
are comparable across the run and separate from the final band.

## 5. Gates before launch

The run starts only when all of these hold:

1. **Ceiling study** (`fishrl.eval.ceiling`, see RUNNING.md). For each bot, a
   clairvoyant search player plays 1,000 seed pairs (2,000 games) on the study's own
   seed band. It sees the bot's hand, the library order and the engine's random state,
   so a cloned game replays the future exactly and every win it finds is a real win.
   Its losses prove nothing on their own: it has more information than any legal
   player, but its search is bounded, so a loss is a loss for this search, not a
   forced loss. Hence:
   - If the lower end of its 95% interval is at or above 95%, the study shows no sign
     that the target is out of reach against that bot.
   - Otherwise its lost games are re-searched deeper (`--seeds-from`, `--depth 2`, a
     larger budget), and the games still lost are reviewed by hand (all of them, or a
     random 50 if there are more). Only losses the review judges forced, where no
     line wins even with everything visible, count against the target. If forced
     losses alone put 95% out of reach against a bot (the lower end of their rate's
     95% interval above 5%), the target for that bot is revised in this document
     before launch.
   - Results are used only with zero game errors and zero divergences. A divergence
     is a win found in a clone that the real game did not reproduce; it breaks the
     study's premise and is fixed first.

   **Result (2026-12-05, commit 1e44de8, seeds 900,000,000-900,000,999, depth 1, all
   seven heuristics in the portfolio):** 2,000 of 2,000 games won against every bot,
   lower 95% bound 99.81% (Wilson; the paired interval has zero width on a perfect
   score). Zero game errors, divergences, exhausted budgets, capped decisions, rollout
   errors and truncations. The gate passes for every bot. Most games needed no search:
   choosing, with hindsight, which heuristic plays the whole game won 1,681 (v1.4) to
   2,000 (v1.0, v1.1) of them, and the deepest search covered 23 decisions (against
   v1.4). So the study shows that a winning line exists in every seed sampled; it
   says nothing about how hard those lines are to find without seeing the hidden
   cards. 14,000 games took 48 CPU-minutes.
2. **Limits register reviewed.** Every row of the register in DESIGN.md has been
   re-read against the code, and no open "fix before launch" item remains. The one open
   design decision at the time of writing is in section 7.
3. **Tests.** The full suite passes on the commit that launches.
4. **Calibration on the launch code.** A short run on the training PC, on the exact
   launch commit, shows learning against the bots, healthy KL, clip fraction and
   entropy, and a game-error rate of zero. Its curve sets the expected trajectory used
   by the tripwires in section 6.
5. **Machine chosen on measured cost per game.** The best two or three candidates each
   run an hour of training; the cheapest measured cost per game wins, provided its
   offer outlasts the projected run by at least 15% and it has the memory the run
   needs. The LR decay and entropy schedules are then set to 48 million games at that
   machine's games per iteration (`deploy/train-v4.args` is sized for 32), and the
   machine flags match its cores.
6. **Eval harness checked.** A bot against itself scores 50% within its margin, and the
   duel numbers in section 2 reproduce.

## 6. During the run

- **Every report:** win rate against every bot with its interval, by seat; KL, clip
  fraction, entropy, critic Brier; game-error count; truncation rate.
- **Tripwires** (each stops the run for a decision rather than letting it continue):
  - a game error of any kind (the run already exits on an error-rate limit; the target
    tolerates none);
  - entropy falling well below the calibrated trajectory, or KL persistently outside
    the calibrated range;
  - win rate against any bot falling by more than its margin across two consecutive
    evals after it had risen;
  - progress behind the calibrated trajectory at 7 million and 17 million games, by an
    amount fixed from the calibration before launch.
- **Checkpoints** are kept so that a decision at a tripwire can resume, branch or stop
  without losing the run.

## 7. Open decisions

- **Memory of past public events.** The actor sees the current state, knowledge flags,
  the bookkeeper belief and graveyard recency, but nothing else from the past: not the
  mana an opponent held up and did not use, nor the counters they declined. Against the
  5% budget this is a real cost. The choice is between public-history features in the
  observation and a recurrent component, and it should be made, built and calibrated
  before launch.
- **Brainstorm knowledge.** The engine wipes the opponent's knowledge of the caster's
  whole hand after Brainstorm, where the rules leave "X is in hand or in the top two".
  It hurts the bots equally, so it stays unless the ceiling study or game review shows
  it matters.

## 8. Risks

- **The ceiling is below 95%** against some bot. The gate in section 5 exists for this.
- **Sample efficiency.** The v1-v3 lineage needed about 1,350 hours to reach 75.9%
  against v1.3; the target asks for 95% against every bot from scratch in 48 million
  games, fewer than v3 alone used. v4's changes (card tokens, transformer, pointer head,
  opponent-turn windows, the league with every bot in it) are the bet that this is
  possible. The calibration run and the checks at 7 million and 17 million games are
  where the bet is tested early.
- **Islandless play.** Two bots win by decking out with no combat at all, the line v3
  was weakest against. The agent must learn deckout control and the anti-islandless
  response from league games against them.
- **Exploiting the bots versus playing well.** 95% against fixed bots can be reached in
  part by exploiting their fixed patterns. That counts for this target, but self-play
  strength against past selves must be tracked alongside so a narrow exploit is
  visible.
