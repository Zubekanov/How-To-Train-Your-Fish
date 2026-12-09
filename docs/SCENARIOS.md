# Scenario design guide

How scenarios for the fresh run are chosen, built, scheduled and judged. Anyone adding or
changing a scenario works from this document. It sits under [GOAL.md](GOAL.md) (the
target and the standard of rigour) and beside [DESIGN.md](DESIGN.md) 1.9 (how the
scenario mechanism is wired into training).

Agreed with the owner on 2026-12-09. Section 10 lists what the code does not yet do.

Terms: a **spot** is a start state together with the seat the learner takes in it. A
**family** is a set of spots with one lesson; each family is one scenario in the league.
A **reference** is a player whose win rate from a spot is known: `best.pt` (v3's best
network) or one of the seven bots.

## 1. What a scenario is

1. A scenario changes where a game starts. The game then runs under the ordinary rules,
   observation and action mask, and ends on its natural result. Reward is the terminal
   win or loss.
2. Scenarios are league members inside the pool slice of each iteration, sampled by
   difficulty (`pfsp.priority`, weight rising as the learner's win rate falls), with a
   per-scenario prior weight and a global boost.
3. Every scenario game is one game of the 48-million-game budget, however short.
4. A share of scenario games is played with the policy in both seats
   (`--scenario-selfplay`); both seats train. The difficulty average uses only the games
   against a scripted seat.
5. A scenario's win rate is a difficulty signal for sampling. It is never evidence of
   skill; that comes from full games against the bots (GOAL.md section 4).

## 2. What scenarios are for

Two goals, in this order through the run:

1. **Catch-up.** Bring a randomly initialised learner to `best.pt`'s level of play in as
   few games as possible. `best.pt` took a lineage of about 1,350 training hours to
   reach 92.8 / 88.7 / 82.2 / 75.9 / 63.9% against v1.0 / v1.1 / v1.2 / v1.3 / v1.4.
2. **Beyond.** Give the learner hard positions that `best.pt` and the bots lose, towards
   95% against every bot. The largest part of that gap is islandless play: `best.pt`
   wins 39.8% against v1.3.1 and 38.8% against v1.3.2.

A scenario earns its place by making the learner visit states it would reach too rarely
or too late from full games, so that the terminal result lands close to the decisions
that caused it.

## 3. Rules

- **R1. Start state only.** No scenario changes reward, rules, observation, the action
  mask or the end of the game.
- **R2. Starts come from real games.** A spot is a state recorded from a played game.
  Starts assembled from distributions (the envelope sampler) are the second choice,
  used where a recorded pool cannot supply the position. No start is built from
  hand-picked constants.
- **R3. Hidden cards are dealt again at every reset.** The cards the learner's seat
  cannot see (the opponent's unknown hand cards and the library cards neither player
  knows) are pooled and dealt again, and the engine's random stream is reseeded. A
  lesson that depends on the one true order of hidden cards is luck.
- **R4. The learner is placed before the decision.** Timing, targets and the option to
  do nothing stay the learner's. No authored piles or library tops, and no knowledge
  the seat could not have in a real game.
- **R5. Seats and bots.** The learner sits as p1. The seat label carries nothing: a die
  roll decides who plays first, and the observation is relative to the viewer (section
  9, row 9). The other seat is a league bot chosen for the lesson. A family of recorded
  spots plays against the bot its spots were recorded against and at least one other.
  The policy-in-both-seats share stays strictly between 0 and 1.
- **R6. Admission needs evidence.** A new family states: the gap (what the learner or
  the reference does, how often, what it costs in full-game win rate), the games, seeds
  and code behind it, and why league games alone will not close it soon enough.
  Accepted reasons: the state is too rare from a fresh start; self-play does not punish
  the mistake; the line pays only if held for many turns.
- **R7. A mined spot is confirmed on fresh seeds.** Selection on one set of rollouts
  overstates every gap. A spot enters a pool only if its gap holds on rollouts with
  unused seeds, and against a second opponent. The share that survives is reported.
- **R8. Pools resist memorisation.** A family has at least 100 spots from at least 50
  source games, at most two spots per game. One fifth of each family's spots are never
  trained on; the learner's win rate on them is reported beside the trained spots.
- **R9. Every family names its verdict.** The full-game number it should move (a bot,
  an ending type, a behaviour rate), and the check at which it is judged: 7 million and
  17 million games. A family that has not moved its number by the second check is
  reported as a failure, and the owner decides whether it keeps its share.
- **R10. Limits are registered.** Anything a scenario does that narrows what the learner
  sees or does compared with a full game goes in the register in DESIGN.md
  ("Deliberate limits on the learner"). Section 8 lists the ones known now.
- **R11. The set is fixed at launch.** The families, their pools and their schedule are
  settled before the run starts and nothing is added during it. No scenario is switched
  off, removed or added without the owner's say; a weight of 0 in a launch file is a
  decision and is listed as one.

## 4. Where spots come from

| Source | What it supplies | Cost |
|---|---|---|
| Bot against bot, current engine, either seat | The broad distribution of real positions, including seats `best.pt` never takes (the islandless seat, the draw seat) | About 19 ms of CPU per rollout; nearly free |
| `best.pt` against each bot, v3 code | Positions `best.pt` steers into, and its win rate from them | About 1.2 CPU-seconds per game, 0.75 per rollout |
| The envelope sampler (`scenarios/envelope.py`) | Positions with a required feature (a named card in hand, a spell on the stack), drawn from tables measured on bot games by `fishrl.eval.envelope_census` | Free at reset |

States recorded on the v3 engine load into the current engine once each library slot is
given empty `run` and `loose_by` fields (section 9, row 1).

`best.pt` is the grader as well as a source: for any spot, its win rate under R3's
re-deal is the mark the learner is measured against. The bots are graded the same way.

## 5. The mining procedure

1. **Record.** Play source games. At decisions of the learner's seat with more than one
   legal action, keep the game state; ten random states per game.
2. **Grade with the bots.** From each state, each of the seven bots plays the learner's
   seat to the end, K times, hidden cards dealt again each time (R3).
3. **Grade with `best.pt`.** The same rollouts with `best.pt` in the seat.
4. **Select.**
   - *Catch-up spots:* `best.pt` wins at least 5 in 6 and beats the bots' mean by 0.5 or
     more. The position is winnable, the result depends on play, and the winning play is
     `best.pt`'s.
   - *Beyond spots:* some bot wins at least 7 in 8 and beats `best.pt` by 0.5 or more.
     That bot is recorded as the spot's teacher.
   - *Decided spots* (every reference wins, or every reference loses) are dropped. In
     the pilot 7% of recorded states were decided.
5. **Confirm (R7).** Re-grade the selected spots on unused seeds (`best.pt` 24 rollouts,
   each bot 16) and against a second opponent. Keep a spot only if the gap is still at
   least 0.25.
6. **Group.** A family is defined by goal, teacher, which seats control an Island, stage
   of the game (turn 8 or earlier; library above 20; later), whose turn it is and the
   source opponent.

The full run, pools of about 2,000 confirmed spots, is 3 to 4 hours of the training PC's
compute, nearly all of it `best.pt`'s rollouts. It is done on the rented machine before
launch, and needs `best.pt` and the v3 code at `4d55fe8` with the three later bots added.

Single-decision puzzles (one choice that beats every reference's own play) are not a
source. The pilot searched 54 spots: five choices passed the screen with a mean gain of
0.38, which fell to 0.06 on fresh seeds, and one survived.

## 6. Families for the fresh run

| Family | Goal | Lesson | Spots | Other seat | Verdict number |
|---|---|---|---|---|---|
| `harvest` | 1 | Converting real positions; the start moves earlier as the learner converts as often as the reference | Recorded bot and `best.pt` games, late positions first | The bot of the source game, and a second | Games taken to reach `best.pt`'s win rate against each bot |
| `islandless_control` | 2 | Deckout control over a long library with no Island: parity, counters as library control, draw timing | Recorded games with v1.3.1 or v1.3.2 in the learner's seat, one or both seats without an Island, library 20 to 60 | v1.3, v1.4, v1.3.1, v1.3.2 | Win rate against v1.3.1 and v1.3.2; wins by library |
| `island_choice` | 2 | Whether to open an Island at all, given the opponent | Turns 1 to 5, Islands and other lands in hand, none forced into play | All four of v1.3, v1.3.1, v1.3.2, v1.4 | Island-opening rate by opponent; win rate against v1.3.2 |
| `teacher_spots` | 2 | Positions a bot wins and `best.pt` loses | Mined (section 5), confirmed | The source bot and its pair | Losses against the teacher's source bot |
| The 18 constructed scenarios | 1 | Named in `scenarios/constructed.py`, each from a measured v3 weakness | Envelope sampler | v1.4 | As recorded per scenario in DESIGN.md 1.9 |

`islandless_control` takes the place of `deckout` as the long-library deckout scenario.
`lethal_on_board` has a variant with Vision Charm in the learner's hand, so that changing
the Island type off the board is practised and the game still plays to its natural result.

`harvest` schedule: spots are bucketed by distance from the end of the game. An earlier
bucket opens when the learner's win rate on the bucket that follows it in the game
reaches the reference's win rate from the same spots. The family tapers once the learner's full-game win rate
passes `best.pt`'s against that bot, because the spots carry the bots' habits.

## 7. Schedule and budget

| Games | Scenario share | Emphasis |
|---|---|---|
| 0 to 1 million | about 30% | `harvest` late buckets, deckout endgame, `lethal_on_board`, response windows |
| 1 to 7 million | about 25% | `harvest` moving earlier; `islandless_control`, `island_choice`, the rest of the constructed set |
| 7 to 17 million | about 20% | Islandless families at their largest; `teacher_spots` |
| 17 to 48 million | 10 to 15% | Islandless families, `teacher_spots` |

The shares are a starting point from judgement. They are tuned before launch from the
speed-up test: two short runs from random initialisation, with and without `harvest`,
compared on games taken to reach a set win rate against v1.0 and v1.3. The schedule is
carried in code, keyed on games played, and saved in the checkpoint; it is never applied
by editing a launch file during the run.

## 8. Limits

Each of these goes in the DESIGN.md register when the family it belongs to is built.

- **Re-dealt hidden cards ignore what earlier play revealed.** The re-deal is uniform,
  which puts the opponent in hands its own recorded play made unlikely. Lessons of the
  "read the opponent" kind are noise inside scenarios. This matches the actor's lack of
  memory of past public events and is revisited with that decision (GOAL.md section 7).
- **Spots from bot games carry the bots' state distribution and blind spots.**
- **A bot grading a position it would never have built plays it badly.** v1.3.1
  continuing from `best.pt`'s boards scores 0.32. A low bot grade can be an artefact;
  the second-opponent check in R7 is the guard.
- **`best.pt`'s grade is a lower bound for the v4 learner.** It was measured through
  v3's actions, which lack the opponent-turn priority windows.
- **Islandless practice can over-generalise.** Islandless play is right against v1.3
  (v1.3.1 wins 82.0%) and wrong against v1.4 (which beats v1.3.1 65.5%). Every
  islandless family therefore includes v1.4.
- **The constructed set has no islandless seat.** Its tables come from games of v1.3
  and v1.4 against v1.4, and every seat is dealt an Island. With v1.3.1 or v1.3.2 in the
  learner's seat the game is a different regime (section 9, row 2); those positions come
  from the recorded-game families.
- **No measurement yet shows that harvested starts speed learning in this project.** The
  speed-up test in section 7 is that measurement.

## 9. Evidence

| # | Claim | Measurement |
|---|---|---|
| 1 | v3 states play identically on the current engine | 28 states, 8 rollouts each with v1.3 continuing, run in both code trees: 224 of 224 outcomes equal. Play seeds 5,000,000 to 5,000,003, rollout seeds 5,100,000+. v3 code at `4d55fe8`, current code as of 2026-12-09. |
| 2 | The constructed set's tables are measured, by seat, on games against v1.4 | `python -m fishrl.eval.envelope_census --games 3000`: v1.3 and v1.4 in p1 against v1.4 in p2, 6,000 games, 185,806 turns, seeds 6,500,000 to 6,502,999. A census of all 49 bot pairings (500 games each, seeds 6,300,000 to 6,300,499) shows a second regime the tables leave out: with v1.3.1 or v1.3.2 in p1 against v1.4, that seat has life 20 on 99% of turns or more, no Island on 94 to 100%, 6 to 8 cards in hand and no fish. Old tables against new on the same seeds (v1.3 in the learner's seat against v1.4, 400 starts per scenario, seeds 6,700,000 to 6,700,399, no errors in 14,400 starts; a difference has a standard error near 3.5 points): `opening_race` went from 3.5 lands a seat to 1.5 and from 27.3% to 32.2%; 16 scenarios fell by 2 to 12 points; `fof_split` did not move. `lethal_on_board` has lethal damage on the board in 100% of starts, from 96.5%. No seat holds more lands than turns it has begun. |
| 3 | `best.pt` has no islandless game | 2,000 games per bot against v1.0, v1.3, v1.3.1, v1.4, seeds 4,200,000+, v3 code at `4d55fe8`, sampled actions, seat p1: an Island in play in all 8,000 games, median first Island on turn 3. With Island plays masked on the same seeds: 55.8 / 39.9 / 16.9 / 13.0% against 92.4 / 74.5 / 39.8 / 64.0% as played. |
| 4 | Most recorded states are decided by play | 400 `best.pt` games (80 per bot against v1.0, v1.3, v1.3.1, v1.3.2, v1.4), seeds 5,001,000 to 5,001,399; 4,000 states, 7 bots, 8 rollouts each (224,000 rollouts, seeds 5,200,000+): 7% decided the same way for every bot, median spread across bots 0.75. |
| 5 | Catch-up spots survive confirmation | 600 of those states graded with `best.pt` (6 rollouts, seeds 5,300,000+); 61 selected; on fresh seeds (5,400,000+ and 5,500,000+) the mean gap fell from 0.62 to 0.41, 44 kept, 38 also against a second opponent. |
| 6 | Beyond spots survive less often and are one class | 34 selected; gap 0.68 to 0.32 on fresh seeds; 17 kept, 10 also against a second opponent. Of the kept spots, 21 of 22 on the looser criterion have `best.pt` controlling an Island against an opponent with none. |
| 7 | Single-decision puzzles are rare | 54 spots, every complete first choice, v1.4 and v1.3.2 continuing, 8 re-deals (seeds 5,700,000+); 5 selected, re-tested on 24 (5,800,000+): gain 0.38 to 0.06, 1 kept. |
| 8 | Mining cost | Per 400 source games on 20 workers: record 35 s, bot grades 213 s, `best.pt` grades about 15 minutes, confirmation about 2 minutes. Extrapolated yield about 290 catch-up and 110 beyond spots; a pool of 2,000 confirmed spots is 3 to 4 hours on the training PC. |
| 9 | The seat label is neutral | 5,000 v1.3 mirror games, seeds 6,000,000 to 6,004,999, `fishrl.eval.heuristic_duel`: p1 wins 50.2% (+-1.4) and plays first in 50.1%. `_roll_to_start` in the engine; the encoder takes the viewer as its argument. |
| 10 | v1.4 is the harder scripted seat in every constructed scenario | v1.3 in the learner's seat, 300 scripted starts per scenario and bot, seeds 6,100,000 to 6,100,299 (the same boards for both bots), 10,800 games, no errors: the seat wins 21 to 71% against v1.3 and 20 to 59% against v1.4, lower against v1.4 in all 18 by 2 to 16 points. |

Rows 4 to 8 are one pilot run on 2026-12-09; its scripts and shortlist are kept in
`.claude/scenario-mining-pilot/`. Thresholds and rollout counts were set once and not
tuned. The yield figures could be out by a factor of 1.5.

## 10. The code against this guide

What has to change before launch, in the order it is needed:

1. **The original seven.** `known_threat`, `known_threat_random`, `board_presence`,
   `survive_lethal` and `survive_lethal_single` are removed. `deckout` is replaced by
   `islandless_control`, and `survive_lethal_vision` by the Vision Charm variant of
   `lethal_on_board`.
2. **Mining (section 5).** The pilot's scripts become code in the repository with tests:
   record, grade, select, confirm, and the re-deal of R3 at reset.
3. **`harvest` and the schedule (sections 6 and 7),** with the held-out fifth of R8 in
   telemetry.
4. **The speed-up test,** on the training PC with a pool mined there in under an hour,
   started by the owner. The shares in section 7 are set from its result.
5. **The full mining run** on the rented machine, then `islandless_control`,
   `island_choice` and `teacher_spots` from its pools.
6. **The limits of section 8** entered in the DESIGN.md register.
