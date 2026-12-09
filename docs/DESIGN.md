# How To Train Your Fish — Design, Theory, and Telemetry

What the project is aiming for, and the standard of evidence that follows from it, is in
[`GOAL.md`](GOAL.md).

An explanatory companion to [`RUNNING.md`](RUNNING.md), which tells you **how to run** the stack; this
document explains **what it is doing and why**, and specifies the **telemetry contract** that
downstream consumers (the dashboard, the website collector, the grapher agent, `backfill_stats`)
depend on.

Everything below is stated against the code as of `02ac079`. File:line references are given so
claims stay checkable — if this doc and the code disagree, the code wins and this doc is a bug.

> **2026-09-02 — the run is over.** Training concluded at iteration 204,225
> (~0.75 vs heuristic 1.3; final agent `checkpoints-v3/best.pt` @196,263). The
> end-of-run record — full timeline, final benchmarks, the plateau playbook,
> and the lessons ledger — is [`FINAL-REPORT.md`](FINAL-REPORT.md); it
> supersedes this document's "current run" framing (Part 5) and any
> status-flavoured statements below. Post-`02ac079` additions not described
> here: window-pooled calibration/jump/scenario telemetry and full-population
> game telemetry (2026-08-29), resume-tunable `--lr-ppo`, spaced past-self
> snapshots (`--league-every`), `--ent-start` (the "no CLI flag" trap below is
> fixed), and the PAY_KINDS-only `critic_consistency` era (lam 10→25).

> **v4 (branch `v4`).** A fresh-start rebuild replaces the observation (1.11), the
> front-end encoders (1.12), the critic's view (1.5), the belief channel (1.7: the
> bookkeeper stays, the guesser and the public estimator are gone), the optimizer
> setup and the checkpoint payload (3.6). [Part 6](#part-6) describes v4; Parts 1-5
> remain the record of v1-v3, which load only from `main`.

**Contents**
- [Part 0 — The game, and why it is an interesting RL problem](#part-0)
- [Part 1 — Theory and techniques](#part-1)
- [Part 2 — Design decisions and the evidence behind them](#part-2)
- [Part 3 — Telemetry reference](#part-3)
- [Part 4 — Traps for telemetry consumers](#part-4)
- [Part 5 — The current run](#part-5)
- [Part 6 — v4: card tokens, transformer backbone, pointer head](#part-6)

---

<a name="part-0"></a>
## Part 0 — The game, and why it is an interesting RL problem

**Forgetful Fish** (aka *Dandân*) is a two-player mono-blue Magic: the Gathering format. Its
defining structural feature, and the reason it is worth training on, is that **both players share
a single ordered hidden library** (`fishrl/forgetful_fish/state.py:5-7`). There is one 80-card
deck, one graveyard, one exile. Cards are communal (`CardInstance.owner = None`,
`state.py:52`), and each player carries a *separate* record of which cards they personally know
(`known_by`, `state.py:56`).

The 80-card deck (`fishrl/data/fish_cards.json`, 21 entries): 20 Island, 8 Memory Lapse, 10 Dandân
(two printings collapsing to one name), 4 Accumulated Knowledge, 4 Lonely Sandbar, 3 each
Brainstorm / Crystal Spray / Ponder / Predict, 2 each Day's Undoing, Fact or Fiction, Halimar
Depths, Metamorphose, Mind Bend, Mystic Sanctuary, Mystical Tutor, Svyelunite Temple, Temple of
Epiphany, The Surgical Bay, Vision Charm.

Two win conditions (`engine.py`): an opponent's life hits 0 (`_lose`, `engine.py:2290`), or a
player **draws from an empty library** (`engine.py:61-71`, for *any* draw including spell draws,
per CR 104.3c/120.3). Starting life is 20.

Three properties make it a genuinely hard learning problem rather than a toy:

1. **Asymmetric, divergent knowledge of a shared secret.** Both players are drawing from the same
   hidden library, and their beliefs about it diverge based on what each has seen. Brainstorm,
   Ponder, and Halimar Depths let you learn — and rearrange — the top of a deck your *opponent*
   also draws from. `shuffle_library` clears all knowledge (`state.py:373`);
   `forget_rearranged` (`state.py:387`) models partial forgetting.
2. **Card identity is mutable.** Mind Bend, Crystal Spray, and Vision Charm rewrite type lines and
   oracle text mid-game. Because Dandân has a state trigger — *"when you control no Islands,
   sacrifice it"* (`_check_state_triggers`, `engine.py:2301`) — turning an Island into a Swamp is
   **removal**. The observation therefore encodes the *rewritten* type line and the basic types
   named in the *current* oracle text, not the printed card.
3. **The deckout race is the real game.** Because the library is shared and finite, every extra
   draw is not merely card advantage — it advances a shared clock toward a loss condition, and
   *parity* decides who hits the empty library first. This is the strategic core the agent has
   most struggled with (see [the deckout clock](#deckout-clock)).

The engine under `fishrl/forgetful_fish/` is **vendored** from the Website project. Its logic is
treated as read-only; genuine engine fixes found here must be mirrored upstream to the
`heuristic-testbench` repo.

Awaiting mirroring: library-knowledge tracking (`state.py`: `LibrarySlot.run` and
`loose_by`, `forget_rearranged`, `forget_scried`, `drop_run`, `settle_runs`, and the
`draw_card` / `mark_library_known` / `shuffle_library` hooks; `engine.py`:
`complete_scry`, `_mill`, `start_fof_split`). A scry that keeps its one card on top
no longer erases the other player's knowledge of it, and a private rearrangement
leaves the other player knowing which cards are in the run ([6.1](#part-6)). Also
`engine.py` `activate_ability(..., hold=False)`: with `hold` the activating player
keeps priority after the ability goes on the stack, as a caster does after a cast.

---

<a name="part-1"></a>
## Part 1 — Theory and techniques

### 1.1 The formulation

A two-player, zero-sum, imperfect-information game, framed as a **PettingZoo AEC** environment
(`fishrl/env/aec_env.py:25`) with two seats `p1`/`p2`. Formally each seat faces a POMDP whose
hidden state includes the opponent's hand and the library order.

**Agent-as-human-seat.** The engine is run as a two-*human* game (both seats `is_ai=False`); it
pauses at every decision by setting `g.pending`. The env presents each learning agent as such a
seat, so **no edits to the rules core are needed** to make the game controllable.
`g.pending.player` is the sole turn authority — turn order is *not* strictly alternating, and the
env never assumes it is (`aec_env.py:3-5, 144`).

**Reward is sparse and terminal only**: ±1 zero-sum at game end, 0 everywhere else
(`aec_env.py:140`). There is no reward shaping anywhere in the stack. This is a deliberate
commitment: shaped rewards change the optimal policy unless carefully constructed, and the whole
point is to learn what actually wins.

**Observations come strictly from `state.current_view`**, which enforces hidden-information
legality at the engine level — the actor physically cannot see the opponent's hand or unknown
library cards. This is what makes the privileged critic (below) sound rather than cheating.

### 1.2 Masked action space

A single flat `Discrete(301)` head (`fishrl/spaces/action_space.py`), with a legality mask
supplied per decision. Illegal logits are set to `-1e9` before log-softmax
(`models/policy.py:25-29`), so illegal actions receive zero probability and contribute no gradient.

Cards are addressed by **zone-slot index** — the ordinal position in the engine's ordered zone
list — and resolved to a per-game UUID only at apply time (`action_space.py:9-14`). This gives the
key invariant: **observation row *k* and action slot *k* always refer to the same card.**

Capacities: `HAND=16`, `BF=34`, `PICK_K=64`, `CMP_K=20`, `ABIL_SLOTS=2`. Blocks: `PASS`,
`PLAY_HAND`, `PLAY_HAND_ALT`, `CYCLE_HAND`, `TAP_LAND`, `ACTIVATE`, `ALLOC_MANA`,
`CANCEL_PAY`, `PLAY_ORDER`, `MULLIGAN`, `FOF_CHOOSE`, `TEXT_CHANGE`, `PICK_SINGLE`, `PICK_NONE`,
`TARGET_CANCEL`, `PICK_A`, `PICK_B`, `COMMIT`, `SHUFFLE`.

**Compound decisions.** Genuinely combinatorial choices — scry, reorder, discard, declare
attackers, declare blockers, Fact-or-Fiction split (`spaces/compound.py:23-26`) — are not
expressible as one flat pick. A `CompoundBuilder` accumulates them **env-side** through a shared
sub-alphabet (`PICK_A`/`PICK_B`/`COMMIT`/`SHUFFLE`) and calls the engine's completion function
only once the decision is well-formed. The engine never sees a partial or illegal call, and the
policy keeps one flat head plus one mask. The builder deliberately lives in the env, **not** in
the serialized game state (`compound.py:13-14`).

Two anti-stall invariants are worth knowing, because both were learned the hard way: declaring
attackers is **add-only** (a reversible toggle lets the agent oscillate forever,
`compound.py:87-88`), and blocker focus moves **forward only** (`compound.py:92-94`).

**Every unmasked action is guaranteed accepted** — `apply_atomic` raises
`AssertionError("mask contract violated")` otherwise. Two empty-mask guards exist in `_refresh`,
because an empty mask makes the masked softmax uniform and would let an illegal action be sampled:
an empty compound builder auto-finalizes (`aec_env.py:148-151`), and a payment decision with an
empty mask cancels payment (`aec_env.py:159-165`, debuggable via `FISH_DEBUG_STRAND`).

### 1.3 Self-play with a shared policy

**One policy plays both seats.** Combined with seat-equivariant observations and masks, this has a
strong theoretical consequence that we lean on repeatedly:

> If the observation is seat-equivariant, the mask is seat-equivariant, the policy is shared, and
> the game is symmetric under the seat-swap involution σ, then the mirror win-rate **must** be
> 50/50. A persistent deviation is *proof* that one of those premises is false.

That syllogism is what turned a vague "the agent prefers p2" observation into a located engine
bug — see [§2.3](#seat-symmetry).

Each env step — **including each compound sub-step** — is one PPO transition.

### 1.4 Masked PPO

Standard clipped-surrogate PPO (`train/ppo.py`, `train/losses.py`):

```
loss = policy_loss  -  ent_coef * entropy  +  critic_coef * critic_loss     # ppo.py:41
```

- **Policy**: `-min(ratio*adv, clamp(ratio, 1-clip, 1+clip)*adv).mean()`, `clip=0.2`
  (`losses.py:14-18`). Entropy is computed over **legal actions only** (`policy.py:47-51`).
- **Critic**: **binary cross-entropy, not MSE** (`losses.py:25-29`). The critic predicts
  *P(p1 wins)* against the terminal winner, masked to decided games. This is the natural
  parameterization when the only reward is a ±1 terminal outcome: the value function *is* a win
  probability, so a classification loss is better conditioned than regressing a discounted return.
  There is no value clipping and no return regression.
- 4 epochs × minibatch 256, grad-clipped at 1.0 over actor+critic jointly, single Adam over both
  (`train_loop.py:171`), shuffle seeded per-iteration for reproducibility (`ppo.py:29`).
- `gamma=0.997` — near 1 because reward is terminal-only and episodes run ~200+ decisions.
  `lam=0.95`.

### 1.5 Asymmetric actor-critic (the privileged critic)

| Net | Input | Dim | Output | Trained by |
|---|---|---|---|---|
| `MaskedActor` | perspective ⊕ belief | 6517 | 285 logits, **no value head** | PPO clip |
| `PrivilegedCritic` | god state | 8920 | 1 logit = P(p1 wins) | BCE |
| `HandGuesser` | perspective ⊕ prev guess | 6517 | 20 softplus counts | Poisson NLL |
| `PublicEstimator` | public state | 6456 | 1 logit = P(p1 wins) | BCE, **diagnostic only** |

The critic sees **everything**: both hands and the full ordered 64-slot library
(`GOD_SLOTS`, `features.py:25-28`), with no visibility filter. The actor sees only its legal view.

This is sound because **the critic is only ever a training-time baseline**. It never selects an
action and is not shipped. Centralized-critic / decentralized-actor is the standard resolution
(the CTDE family, à la MADDPG/OpenAI Five): a value function conditioned on the true state has
dramatically lower variance than one that must average over the opponent's possible hands, and
lower-variance advantages mean a better-directed policy gradient — without leaking a single bit
into the deployed policy.

The **`PublicEstimator` is a firewalled diagnostic** (`estimators.py:5-11`). It predicts the same
quantity from mutual knowledge only. It is never in the advantage loop; its sole job is to make
`brier_gap = pub_brier − priv_brier` a *measurement of how much hidden information is worth* at
this point in the run. It can be disabled with `--train-public 0` to buy back collection time,
at the cost of that telemetry.

Both heads are **p1-oriented and seat-agnostic**. A seat's value is derived by a sign convention
rather than by re-encoding the state — see next.

### 1.6 The zero-sum sign convention and per-seat GAE

```python
SEAT_SIGN = {"p1": +1.0, "p2": -1.0}                        # advantages.py:19
V_seat   = SEAT_SIGN[seat] * (2*P(p1 wins) - 1)             # advantages.py:23
z_seat   = +1 if winner == seat, -1 if winner == opp, 0 if draw/truncated
```

Both seats read the **same** `P(p1 wins)` with opposite sign, which enforces `V_p1 ≡ −V_p2`
exactly, by construction rather than by hope (`advantages.py:11-13`, guarded by
`tests/test_perspective.py`). One critic, one calibration, no drift between two heads.

**GAE runs per `(game_id, seat)` segment** (`buffer.py:70-71`) — each seat's own ordered
subsequence of decisions within one game. The reward vector is all zeros except the last element
(`buffer.py:76`). The bootstrap is `values[-1]` if the game was **truncated** by the decision cap
and `0.0` if it genuinely ended (`buffer.py:77`) — a cap hit is an unknown outcome, not a draw,
and scoring it as one would teach the agent that stalling is safe.

Advantages are normalized **jointly across both seats** after the per-segment `p1_adv_weight`
scaling (`buffer.py:79-86`). Since normalization is a global affine map, any intentional p1:p2
magnitude ratio survives it. (`p1_adv_weight` is currently 1.0 — see [§2.3](#seat-symmetry) for
why it was reverted.)

Critic values are filled **after** collection in one batched forward (`fill_critic_values`,
`collector.py:69-90`), not per-decision. This is numerically identical — the critic is frozen
during collection — and reclaims ~14% of collection wall-clock.

### 1.7 Belief modeling

The `HandGuesser` predicts the **opponent's hand as per-name expected counts** (a length-20
non-negative vector, softplus output), trained with **Poisson NLL** against the true counts
(`losses.py:32-34`). Poisson is the right likelihood here: the target is a vector of small
non-negative *counts*, not a distribution over one card.

The label `opponent_hand_counts` is a god-state quantity used **only as a supervised target** —
never as an input (`features.py:49-57`).

Three design commitments make this honest:

1. **Supervised-only, never end-to-end.** The guess is computed under `no_grad` and baked into the
   stored observation, so the only gradient reaching the guesser is its own Poisson NLL
   (`guesser.py:9-13`). Were it trained through the policy, it would stop being a posterior over
   the opponent's hand and become "whatever scalar helps the actor" — an unfalsifiable extra layer
   rather than an interpretable belief.
2. **Per-seat carry.** The guesser is recurrent through its own previous guess, and each seat
   carries its **own** previous guess (`belief_env.py:4-7`). The seats interleave, so a shared
   belief buffer would leak one seat's guess into the other's input — a real information leak
   masquerading as memory.
3. **Frozen within an update, slow-refreshed between.** This keeps the actor's input distribution
   stationary across a PPO update (`train_loop.py:3-4`).

The actor's input is `concat([perspective, guess])` → 6497 + 20 = 6517. With `use_belief=False`
the channel is zeroed and no guesser forward runs.

### 1.8 The PFSP league

Pure self-play is prone to cycling and to forgetting how to beat styles it no longer plays.
The league is **prioritized fictitious self-play** (`train/pfsp.py`), following the AlphaStar
line:

```
hard -> (1 - wr)^p      # p = 2.0; focus on opponents you LOSE to     (pfsp.py:73-82)
var  -> wr * (1 - wr)   # focus on even matchups
weights = (priority(wr) + eps) * member.weight    # eps = 0.05 floors starvation
```

Win-rates are tracked as an EMA over decided games (`wr_ema=0.1`, prior 0.5).

**Members** = scripted anchors + a ring of frozen past selves:

| Anchor | Role |
|---|---|
| `random` | masked-uniform floor |
| `attacker` | barely above random — *not* a skill test |
| `heuristic` (v1.0) | **the eval anchor**, held fixed for run-long comparability |
| `heuristic_1_1` | stronger testbench line — pool and panel yardstick |
| `heuristic_1_2` | testbench line frozen at release, plays deckout — pool and panel yardstick |
| `heuristic_1_3` | testbench mainline (evaluator off) — pool and panel yardstick, and the scripted seat of the seven original scenarios |
| `heuristic_1_3_1` | islandless: never plays an Island, wins by decking — pool and panel yardstick |
| `heuristic_1_3_2` | v1.3.1, which also plays its Islands once they cannot let opposing fish win: against an opponent seen discarding an Island, or with four to eight library cards left. Once both players control an Island it plays combat until the last eight draws (v1.4's game above twenty library cards, v1.3's below) — pool and panel yardstick |
| `heuristic_1_4` | v1.3 with decision trees distilled from v3's best.pt, and v1.3.1-style control against an islandless opponent — pool and panel yardstick, and the scripted seat of the constructed scenarios |

Every engine profile (`engine._HEURISTIC_PROFILES`) is a league anchor: `pfsp.HEURISTIC_KINDS`
is that tuple, and the training report, the eval panel, the dashboard and the log parser take
their list of heuristics from it (`pfsp.stat_key`: `heuristic_1_3_1` is `heuristic131` in
stats.json and `h131` on the `[league]` line).

Round-robin of the seven profiles, 10,000 games per pairing (5,000 seeds, each played in both
seats; `fishrl.eval.heuristic_duel`). Win rate of the row against the column, in percent; the
largest paired 95% margin is 0.9 points:

| | v1.0 | v1.1 | v1.2 | v1.3 | v1.3.1 | v1.3.2 | v1.4 | mean |
|---|---|---|---|---|---|---|---|---|
| v1.0 | - | 32.7 | 21.1 | 15.0 | 3.0 | 3.0 | 7.8 | 13.8 |
| v1.1 | 67.3 | - | 31.1 | 20.1 | 5.5 | 5.5 | 12.5 | 23.7 |
| v1.2 | 78.9 | 68.9 | - | 32.4 | 11.5 | 11.5 | 22.4 | 37.6 |
| v1.3 | 85.0 | 79.9 | 67.6 | - | 17.9 | 17.9 | 31.5 | 50.0 |
| v1.3.1 | 97.0 | 94.5 | 88.5 | 82.0 | - | 37.0 | 34.5 | 72.2 |
| v1.3.2 | 97.0 | 94.5 | 88.5 | 82.1 | 63.0 | - | 37.2 | 77.0 |
| v1.4 | 92.2 | 87.5 | 77.6 | 68.5 | 65.5 | 62.8 | - | 75.7 |

v1.4 beats every other profile head to head; the two islandless bots do more damage to the
older ones than v1.4 does but lose to it, and v1.3.2 has the highest mean. v1.3.2 matches
v1.3.1 against v1.0 to v1.3 (on fresh seeds the paired difference is within 0.07 points
either way) and gains nearly three points on it against v1.4. With `--islands` (both seats
start with an Island) v1.4 keeps its edge over v1.3 (67.7%) and v1.3.2 plays combat and wins
63.5%; v1.3.1 has no combat play and loses almost every game from that start (0.1%).

v1.3.2's Island rules were measured against scripted opponents built to exploit them (4,000
games each, v1.3.1 on the same seeds). Against opponents that play v1.3.1 until v1.3.2 controls
an Island and then attack, it wins 65% where the attack is v1.3's and 51% where it is
v1.4's; v1.3.1, which never opens, wins 50%. Against opponents that hold their Islands and
never show the discard tell it wins 88 to 92% and v1.3.1 90 to 95%: opening at all costs
two to four points there.

v3's `best.pt` (iteration 196,263) against each profile, 4,000 games per bot on fresh seeds,
network in seat p1 and sampling its actions as the eval panel does, played with the v3 code
it was trained under (commit `4d55fe8`) plus the three newer bot modules:

| | v1.0 | v1.1 | v1.2 | v1.3 | v1.3.1 | v1.3.2 | v1.4 |
|---|---|---|---|---|---|---|---|
| best.pt win rate, % | 92.8 | 88.7 | 82.2 | 75.9 | 39.8 | 38.8 | 63.9 |
| 95% margin, points | 0.8 | 1.0 | 1.2 | 1.3 | 1.5 | 1.5 | 1.5 |
| mean turns | 25 | 27 | 29 | 30 | 48 | 48 | 31 |

It beats v1.4, which was distilled from it, and loses to v1.3.1 and v1.3.2 alike (on the
same seeds the two are 0.05 points apart): every game against them ends on the library, a
line v3 met only through v1.2. The network
costs about 2 ms per decision on one CPU thread (150 to 190 decisions and 0.3 s a game),
against the bots' 3 to 10 ms per game.

A bot's own thinking is a small part of a game: 3 to 10 ms per game (v1.0 3.0, v1.1 5.4,
v1.2 6.6, v1.3 8.5, v1.3.1 3.7, v1.3.2 6.6, v1.4 9.3; v1.3.2 takes about 14 ms in games that are combat
throughout) against 16 to 42 ms of engine time. In
the collector the learner's network dominates (about 2.4 ms per learner decision on one CPU
thread against any of them), so what a pool game costs is its length: the islandless bots
do not attack and win on the library, and games against them run to about 45 turns against
25 to 30 for the others. An untrained learner makes about 50 decisions a game against v1.0
to v1.3 and v1.4, and about 150 against v1.3.1 and v1.3.2.

The versioning discipline matters: **only v1.0 is ever the eval anchor**, so the headline
vs-heuristic curve remains comparable across the entire run even as better opponents enter the
pool (`pfsp.py:36-38`).

The **past-self ring** (`deque(maxlen=league_size=8)`) deep-copies actor+guesser at each status
report (`pfsp.py:61-70`). A frozen self acts through **its own** actor *and its own guesser* —
i.e. its own belief channel — so it is a faithful snapshot of a past agent, not a hybrid.

League state **is checkpointed** (member EMAs, game counts, and the ring's weights), matched by
name on load so membership changes are safe (`pfsp.py:147-185`). Without this, every restart reset
all EMAs to 0.5 and emptied the ring for ~8 reports — a self-inflicted amnesia that made long
runs strictly worse than short ones.

Seat assignment by kind (`train_loop.py:620-634`): scenarios and `heuristic*` force the learner to
p1 (the engine resolves the heuristic on p2 — the sandbox convention); `random`/`attacker`/`self`
alternate seats by parity.

### 1.9 The scenario curriculum

How scenarios are chosen, built, scheduled and judged for the fresh run is set out in
[SCENARIOS.md](SCENARIOS.md); this section describes the mechanism as the code has it.

Sparse terminal reward over 200-decision games is a brutal credit-assignment problem, and some
strategic situations (a tight deckout race) essentially never arise from a random start. Scenarios
address **exploration**, not reward.

> **A scenario shapes only the initial state distribution and the termination condition. Reward
> stays terminal ±1** (`scenarios/base.py:3-6`).

This is the crucial discipline: it is *not* reward shaping, so it cannot change what the optimal
policy is — it only changes which states the agent practises. `ScenarioEnv` overrides `reset` to
sample a deep-copied legal start state and `_terminal_override` to return an early verdict
(`scenarios/env.py:17-45`). The verdict is cached and **wins over** the engine result.

Seven are registered: `known_threat`, `known_threat_random`, `board_presence`, `deckout`,
`survive_lethal`, `survive_lethal_vision`, `survive_lethal_single` (one Dandân, one
guaranteed answer from Metamorphose/Mind Bend/Crystal Spray, Vision Charm excluded from
the filler — targets the text-change/removal surfaces the 2026-08-07 weakness probe
measured at ~0 exemplar agreement). All run the engine bot on p2 at profile
`heuristic_1_3` (the current testbench mainline; v1.2 until 2026-08-06, v1.0 before
2026-07-10 — `scenario_wr` steps down at each upgrade).

Two modes, mutually exclusive:
- **`--scenario-pool`** (current): each scenario becomes a league member competing for the
  `pool_frac` budget, so **its play rate floats with its difficulty** — PFSP automatically
  practises what the agent is losing.
- **`--scenario-frac`** (legacy): a fixed carve-out of each iteration.

`--scenario-weight NAME=W` sets a fixed prior multiplier (and `W=0` is the off switch).
In pool mode `--scenario-boost B` (default 3.0) additionally multiplies **every** scenario
member's weight: scenario episodes are far shorter than full games, so boosting their
play-count share costs sub-proportional wall-clock, and `pool_frac` still caps the whole
pool slice (mirror self-play keeps the rest). `B=1` restores the unboosted behaviour.

**2026-08-21 — the hands critic (`critic_view="hands"`, swapped in place on the v3 lineage).** A supervised
benchmark on 88.7k v1.3-mirror states (same MLP head, 3 split seeds) ranked the critic's
possible inputs: public Brier .190, **public + both hands .183**, + each player's known top-8
.184, god .188. The hands carry the value the full library order drowns (god is *worse* than
hands with strictly more information), and known-top slots add nothing. Encode cost is 18–33 µs
for every view with the C fast path, so the old omniscient-critic throughput argument no longer
applies. `HANDS_SLOTS` = the public layout minus the library rows, both hands fully visible
(`features.encode_hands`, `HandsCritic`, same aux head and gates as public; `set_public_view`
selects the pub_feat encoding). Installed IN PLACE on the v3 lineage with
`fishrl.train.swap_critic` at it 47,538: only the critic and its slice of the Adam state are
fresh; actor, league, scenario EMAs, counters and elapsed continue. The checkpoint's
`handoff_start` makes `--freeze-actor-iters` / `--kl-teacher-*` count from the swap (a
1,500-iteration critic-only freeze, KL-to-teacher 0.1 annealed over 10k) without resetting
`done`. (A first attempt bootstrapped a separate `checkpoints-v4` lineage with `done=0`; that
was unnecessary and was discarded after ~1 h of critic warmup.)

**2026-08-21 — envelope-constructed curriculum** (`scenarios/envelope.py`, `scenarios/constructed.py`).
The seven original scenarios were *complete manufactures from hand constants* (both players at
4 life, every other Dandân exiled, ten lands on turn 2) — legal states in corners no real game
visits, four of them ending on proxy terminators. They stay registered at weight 0. The
replacement set is built by one shared sampler, `envelope_sample`, which randomises inside a
measured envelope of real game states (per turn bucket and seat: life / lands / non-Island lands
/ hand / fish; per bucket: library / graveyard / how often an Undoing sits in exile; the graveyard
drawn from the real card mix; zone conservation; no seat with more lands than turns it has
begun) and each scenario adds only a few `Overrides`, which condition the fish and life tables
or fix a value outright. The tables are printed by `python -m fishrl.eval.envelope_census`
from games of v1.3 and v1.4 in the learner's seat against v1.4 in the scripted seat. All end by the
natural game result. Members: `fish_war`, `response_window` (+`_bend`), `protect_the_fish`,
`removal_in_hand`, `deckout_short`, `deckout_with_fish`, `lethal_on_board`, `steer_the_top`,
`undoing_call` — each aimed at a gap measured by the 13k-game trace / 700-game critic ledger
(first-blood race, passing with an instant up, removal aimed at lands, the parity endgame).
v3-best starting win rates 0.15–0.57.

Added 2026-08-24 (weakness mine at it=80k, re-measured flat at it=98.5k): `fof_split` — p2's
Fact or Fiction on the stack; the revealed five are the actual top of the envelope-built
library (fully random, no authored pile), p1 splits, the v1.3 seat picks. ~20% of the agent's
splits were the degenerate 0–5 at BOTH checkpoints (game wr .27 vs .51 for 2–3 splits) while
overall wr climbed .41→.53 — the split is 5–6 `PICK` toggles whose payoff routes through the
opponent's choice, and general training demonstrably doesn't reach it. `fof_pick` — the same
resolution from the caster's seat (FoF + 4 untapped in hand; cast timing stays a free
decision). `opening_race` — the `"1-5"` envelope bucket (turns 3–5, life 20, one or two lands,
hand 5–8, lib 61–64); half the starts behind on fish, for the 26% of losses decided before
v ever reaches 0.5.

Added 2026-08-26 (plateau mine at it=122.7k; journal `2026-08-26-weakness-mine-122k.md`):
`hold_the_answer` — the agent at its own main, empty stack, a text-change instant in hand and
NO opposing fish to aim it at: the measured habit is to cast it anyway at sorcery speed
(Vision Charm err +0.083 / 22.5% catastrophic, Crystal Spray +0.054, Mind Bend +0.053 vs
v1.3, stable it=107k→122k) — and the same casts are ~free in MIRROR games, so self-play
supplies no pressure; only the v1.3 seat punishes the telegraph. `deckout_stack` — library
4–14 with a draw spell seeded in hand: v1.3's aggro-deckout mode chains on top of draw spells
committed to the stack at a small library (52/140 of its deckout kills), so the stack-timing
skill is trained by natural punishment. (`opening_race` verdict at 122.7k: worked — losses
decided before v reached 0.5 fell 16.9% → 3.6% of losses.)

The scripted seat's bot is a property of the scenario (`Scenario.engine_profiles`) and is
drawn per episode when there is more than one: the episode's first random draw decides
self-play or scripted and, if scripted, which bot, so the constructed board for a seed does
not depend on either and the trainer recomputes both from the game seed. The constructed
scenarios face v1.4. Scripted games are counted by bot in `scenario_bot_wr_win` and on the
`[scenario]` line.

**Scenario win-rates are a curriculum signal, never a success metric** (`config.py:90-91`). Judge
progress on the full-game vs-heuristic eval only.

### 1.10 The entropy schedule

Linear anneal from `ent_start=0.02` to `ent_end=0.005` over a horizon, then hold at the floor
(`config.py:226-244`). The horizon is `iters` when bounded, else `ent_anneal_iters`.

The **cosine sawtooth re-heat** (`ent_reheat_period`, default 0 = off) exists because the plain
anneal was shaped for a ~3k-iteration run. On a multi-100k-iteration run it pins exploration at
the floor for essentially the whole run — fine for sharpening a nearly-converged policy, bad for
escaping a self-play local optimum. The re-heat fires only *after* the initial anneal and replays
the range on a cosine sawtooth (LR warm restarts, applied to entropy). It costs a mild win-rate
wobble at each re-heat, so the standing guidance is **enable it when a run stalls, not
preemptively**.

### 1.11 Observation encoding

Three encodings, all built from a shared 44-float **card row** (`CARD_F=44`,
`obs/encoder.py:52`):

```
name one-hot (20) | unknown (1) | type flags (4) | effective basic type from type_line (5)
| basic types named in oracle_text (5) | text_variant (1) | P/T/damage/counters (4)
| tapped / summoning-sick / controller-is-self (3) | known (1)
```

Note what rows 21–31 buy: the **effective** basic type is read from the *rewritten* type line, so a
Mind-Bended Island reads as a Swamp, and the basic types named in the *current* oracle text are
encoded separately. Text changes are therefore fully visible to the agent — which they must be,
since text-changing *is* the removal suite.

| Encoding | Dim | Zones | Consumer |
|---|---|---|---|
| perspective | **6497** | own/opp hand 12, own/opp bf 34, gy 32, exile 8, stack 6, **library 8** | actor, guesser |
| god | **8920** | p1/p2 hand 12, p1/p2 bf 34, gy 32, exile 8, stack 6, **library 64** | critic |
| public | **6456** | as god but **library 8**, hands filtered to what the non-owner knows | public estimator |

A library slot is public iff **both** players know it (`features.py:220-222`).

The globals tail (73 for perspective; 32 for god/public) carries per-player scalars (life/20,
hand count, lands, untapped lands, mana pool by colour, mulligans, has_lost), game scalars
(turn/40, active_is_self, priority_is_self, **len(library)/80**, stack size), and for perspective
also the step one-hot, combat state, pending type, payment state, and compound-builder progress.

`set_public_encoding(False)` short-circuits `encode_public` to a shared zero vector
(`features.py:182-201`), skipping ~40µs/decision on the collection hot path.

### 1.12 Front-end encoders: flat vs entity

- **`flat`** — an MLP straight over the raw vector. The input projection alone dominates the
  parameter count (the 1.81M-param flat actor spent 6517×256 = 1.67M — **92%** — on its first
  layer); it must learn "a card in hand slot 3" and "the same card in hand slot 7" as unrelated
  inputs.
- **`entity`** — reshapes the same flat vector into per-card rows and applies a **shared
  `CardEncoder`** (name embedding + feature MLP, learned once and reused for every row in every
  zone), plus zone and positional embeddings, then **masked mean+max pooling per zone**
  (`models/entity_encoder.py`). `enc_dim = n_zones * 2 * d + globals_dim`.
- **`attention`** — adds cross-zone self-attention and a learned attention pool. Implemented,
  **shelved** (no measured win).

The entity encoder is the right inductive bias for this domain: cards are exchangeable within a
zone, and the same card means the same thing wherever it sits. It reaches a comparable
representation with a fraction of the parameters.

Encoders are resolved **per net** (`--encoder` is the base; `--actor-encoder`, `--critic-encoder`,
`--guesser-encoder`, `--public-encoder` override).

---

<a name="part-2"></a>
## Part 2 — Design decisions and the evidence behind them

This section records decisions that are *not* derivable from the code — the ones where the
reasoning, and especially the measurement that settled it, is the valuable part.

### 2.1 The privileged critic is entity; the actor was flat until it wasn't

An on-policy A/B of the critic front-end measured **entity Brier 0.261 vs flat 0.342** — a large
calibration win. Entity became the critic default (`config.py:213`). It is safe to spend
capacity/complexity here precisely because the critic is off the deployment path.

The actor stayed `flat` far longer, on the principle that the actor is the thing that ships and a
change there needs a **win-rate** head-to-head, not a proxy metric. A 2-seed 60-minute
head-to-head came back genuinely ambiguous: entity won against learned-opponent anchors and lost
against the scripted attacker. That was not sufficient evidence, so the actor stayed flat.

What eventually moved it was **shape analysis, not the A/B**: the 1.81M-parameter flat actor had
**92% of its parameters in the input projection**. It was almost entirely a linear map of a
sparse one-hot vector, with very little left for reasoning. That, plus a hard plateau, motivated
the restart (§2.5).

### 2.2 Belief is used, but weakly

A probe at 25 iterations found the actor uses the belief channel only weakly (per-dimension
sensitivity ~0.85× the perspective channels, small absolute sway). The honest conclusion recorded
at the time: settle it with a **win-rate on/off ablation**, which has not been run. The channel is
cheap and theoretically sound, so it stays on pending that measurement.

<a name="seat-symmetry"></a>
### 2.3 The seat asymmetry — a worked example of the method

**Symptom:** mirror self-play settled at **p1 0.37 / p2 0.63**. With a shared policy on a
symmetric game this is impossible, so one premise had to be false.

The investigation is worth recording because the method generalizes:

1. **Prove the premises one at a time.** Observations and masks were verified seat-equivariant
   over 11,743 states — 0 violations. So the obs weren't it.
2. **Rule out the plausible-but-wrong explanation.** Belief was a natural suspect (per-seat carry,
   asymmetric information). Turning belief **off** made it *worse* (0.35/0.65) — ruling it out.
3. **Therefore: the engine.** By elimination, the σ-symmetry premise itself was false.
4. **Build the instrument the hypothesis demands.** An obs-only audit found nothing, because the
   shared library's *hidden order* is not observable. A **lockstep full-hidden-state σ-mirror
   audit** (no re-syncing between steps — an early version re-synced each step and silently
   absorbed the divergence) localized it.

**Root causes found**, all the same bug in different clothes — *p1-first iteration over a shared
resource*:
- Day's Undoing shuffled and dealt p1-first over the shared library/RNG.
- `_check_sba` resolved creature deaths into the shared graveyard, and checked life loss, p1-first.
- `_check_state_triggers` (Dandân sacrifice) ran p1-first.

Fixed by resolving in **APNAP order** (active player first, CR 101.4) — `243325a`. Mirror was
**unchanged** at 0.366. The APNAP fixes were correct but not the dominant term.

**The dominant cause** was subtler and is the most transferable lesson here. `Crystal Spray` /
`Mind Bend` built their target list as `[iid for pl in g.players.values() for iid in pl.battlefield]`
— always p1-first. The action mask is `PICK_SINGLE k` = *index into that list*. Under seat swap
**the mask bits matched perfectly** — the equivariance check passed — while the *meaning* of index
`k` differed. Making the list **caster-first** (`51e69da`) fixed it:

```
mirror p1 win-rate:  0.366  ->  0.480 / 0.520
lockstep audit:      23/40  ->  0/200 violations
```

> **The lesson:** an equivariance check on mask *bits* is not a check on action *semantics*. When
> an action is an index into a list, the list order is part of the action space contract.

**Two honest corrections came out of this**, both recorded because they were mistakes:

- **`p1_adv_weight` was built on a wrong model** and reverted (`b3438c5`). It was designed to
  counteract the seat drift by up-weighting p1 advantages — but with equivariant obs and masks, a
  *shared* policy **cannot** seat-specialize in the first place. The knob was treating a symptom
  that the premises said couldn't exist. It survives at 1.0 as a no-op.
- **The seat bug was not the plateau.** After the fix the baseline was unchanged (h1.0 0.375,
  h1.2 0.225, deckout 0.042). Two real problems had been conflated. The plateau is a genuine
  strategic gap: the agent is strong at defence and tempo (`survive_lethal` 0.61, `known_threat`
  0.99) and loses the deckout race.

Mirrored upstream (testbench `522e9c5`).

<a name="deckout-clock"></a>
### 2.4 The deckout clock — shipping a feature, then proving it is ignored

**The problem.** Who decks out first is a **parity** question: given the shared library size and
who draws next, the loser is determined. But the observation carries library size as the smooth
float `len(g.library)/80.0`. A ReLU network cannot extract `n % 2` from that in any useful way —
parity is maximally non-smooth.

**The evidence** (`cee4c88`, `bf6474d`):
- `board_presence` **is** the deckout game — 81% of those games are decided by decking.
- Probing the 592h checkpoint's trunk for the deckout winner: **0.525** accuracy vs a 0.514 base
  rate. With a direct supervised label from the raw observation: 0.508. An oracle: 1.000.
  The information is *present* but *inaccessible*.
- A control probe: the opponent-library-knowledge channel does **not** predict the winner (tight
  null). We did not migrate for it. Negative results are cheap here and worth running.

**The fix** (`eb4d683`): `deckout_clock(g, viewer)` (`encoder.py:89-103`) emits 3 bits —
`(library_parity, next_drawer_is_viewer, viewer_decks_first)` — appended to all three encodings.
It is a **re-encoding of information already present**, not new information, which is why it is
legal for the actor as well as the critic. It is zeroed in pregame so the two seats cannot
disagree.

**The outcome, honestly:** an ablation showed the actor's behavior changes by **Δ0.000** with the
clock on vs off. The feature is shipped, provably computable, and **provably ignored**. This is an
*information-vs-signal* gap: the clock tells the agent the state, but nothing in a sparse terminal
reward tells it that the state *matters* 200 decisions before the payoff.

The designed-but-**unimplemented** lever is potential-based reward shaping (Ng et al. 1999):
`F = γΦ(s′) − Φ(s)` with `Φ = ±c/decksize`, antisymmetric across seats. Potential-based shaping is
the one shaping form that is provably **policy-invariant** — it changes the credit-assignment
gradient without moving the optimum. This has been repeatedly proposed and **never approved**; it
remains the most promising lever on the plateau.

### 2.5 The v2 restart: bigger entity actor

Given the 92%-in-input-projection finding and a hard plateau, the flat 622h run was preserved and
a fresh run started in `checkpoints-v2` with an **entity actor at 768/768/384, d=128** (`9bf5766`).

The prerequisite was making architecture **fully resizable and persisted** (`eba07f3`), because
the shapes had previously been implicit — a resized model would silently fail to load.
`config_from_checkpoint` (`train_loop.py:69-91`) is now documented as **the one place** that maps
checkpoint → architecture, with historic defaults so pre-resize checkpoints still reconstruct.
`tests/test_architecture_roundtrip.py` guards the contract, including backward compatibility.

### 2.6 Removing `enforce_free_attack`

A legacy rule (added early, when training was slow) forfeited a seat that declared no attackers
when attacking was strictly free. The intent was to teach the *agent* a strictly-correct move.

The bug: it fired on **whichever seat declared attackers, including scripted AI opponents**. A
random opponent that failed to swing simply lost — random went 20/20 in one harvest window.

Removed entirely in `02ac079`. Scope of the distortion, which matters for reading historical
telemetry:

| Game type | Driver | Rule fired? |
|---|---|---|
| random / attacker / past-self pool | `FishAEC` | **yes** — opponent could forfeit ⇒ **inflated** |
| mirror self-play, scenarios | `FishAEC` / `ScenarioEnv` | yes — learner was spoon-fed |
| **heuristic (all versions)** | `HeuristicMatch` | **no** — different driver |

So the headline `heuristic`/`heuristic11`/`heuristic12` curves were **never affected**. Only
`random` and `attacker` were inflated. See [Part 4](#part-4).

### 2.7 Throughput decisions

Measured, not assumed:

- **Entity ≈ flat end-to-end** (~1670–1820 vs ~1800 it/h). The encoder is not the bottleneck.
- **Encoder vectorization 1.9×** (`0edc42c`): the 8-zone Python pooling loop became a
  `scatter_add`/`scatter_reduce` (666→344 µs, maxdiff 2e-7). `jit.script` was tried and rejected —
  it failed on module-global ints and would have risked deepcopy/pickle for frozen anchors and
  worker shipping.
- **Weak worker scaling** (8→16 workers = **+6%**). Hence the resource policy: 8–12 P-core workers
  and a generous E-core reserve, which is nearly free. E-core drift was measured at **2.3× slower
  per decision**, so affinity pinning is not cosmetic.
- **Pipelining** (`--pipeline-collect`, +51% transitions/h): overlaps iteration N+1's collection
  with N's GPU update, making the behavior policy **one update stale**. This is theoretically fine
  — PPO's importance ratio and clip absorb exactly this lag; it shows up as a higher `approx_kl`
  floor. Rows are marked `"pipeline": true` so A/B comparisons stay honest.
- **Collection is CPU-bound regardless of trainer device** — the engine is pure Python. CUDA
  accelerates the *update*, not collection.
- Batched critic values + regex memoization sped collection **2.44×**. Entity's collection cost is
  a ~1.4× tax, not 6×; `engine.step` is only 1.9% of wall-clock and feature encoding is 41%.

A **benchmark methodology trap** worth recording: fresh short runs have rapidly-growing game
length (134→210 decisions), so `it/h` between two fresh runs is **not comparable**. Tier-3
throughput changes (`--games-per-iter 24-32`, `--minibatch 1024`) therefore need a settled-policy
A/B and remain unmeasured offline.

---

<a name="part-3"></a>
## Part 3 — Telemetry reference

### 3.1 Artifacts on disk

All live in `<ckpt-dir>`; all writes are atomic (tmp + `os.replace`).

| File | Writer | Contents |
|---|---|---|
| `stats.json` | trainer + eval service | `{schema:1, reports:[…], evals:[…]}` — **the plottable history** |
| `ticks.json` | trainer | `{schema:1, ticks:[…]}`, ring capped at **2000** |
| `best.pt` / `best.json` | eval panel | best-measured checkpoint + the winning panel |
| `latest.pt` | trainer | resume point (every 900s and on SIGTERM/SIGINT) |
| `step_%08d.pt` / `archive_%08d.pt` | trainer | milestone / per-10k archives |
| `owner.json`, `peer.json`, `trainer.lock`, `STOP` | trainer/serve | ownership + control plane |

Two processes write `stats.json`; they coordinate with `flock` on `stats.json.lock`
(`train/stats.py:36-45`).

### 3.2 The report row — `stats.json → reports[]`

Emitted every `report_every_seconds` (default 3600). **Deliberately pure trainer metrics — no
win-rates from a blocking panel.**

**Identity / regime**

| Field | Meaning |
|---|---|
| `it` | global iteration counter |
| `elapsed_h` | cumulative training hours **across restarts** |
| `wall_time` | epoch seconds |
| `host` | `platform.node()` — relay handoffs interleave hosts in one history |
| `device` | `cpu`/`cuda` — added after 3 sessions silently ran on CPU |
| `pipeline` | **sparse**; present (`true`) only under `--pipeline-collect`. Absent ⇒ strictly on-policy |
| `source` | `"live"` |

**Throughput**: `iters` (this window), `iters_per_h`, `transitions`, `collect_s`, `update_s`,
`collect_frac` = `collect_s/(collect_s+update_s)`.

**Losses** (window means): `policy_loss`, `critic_loss`, `entropy`, `approx_kl`, `clip_frac`,
`guesser_loss`, `public_loss`.

**Calibration** (on the last batch only):

| Field | Meaning |
|---|---|
| `priv_acc`, `priv_brier` | privileged critic — accuracy `(p>0.5)==y`, Brier `mean((p−y)²)` |
| `pub_acc`, `pub_brier` | public estimator, same |
| `brier_gap` | `pub_brier − priv_brier` — **the value of hidden information** |
| `gmae` | guesser mean-absolute-error on hand counts |

`pub_*` keys are **stripped** when `--train-public 0`.

**Game telemetry**

| Field | Meaning |
|---|---|
| `games` | games this window |
| `dec_per_game` | episode length, **full games only** |
| `scen_dec_per_game` | episode length, scenario games |
| `trunc_rate` | fraction hitting the decision cap |
| `draw_rate` | fraction drawn |
| `mirror_p1_wr` | p1 share of **decided mirror self-play** — drift from 0.5 = seat exploitation |
| `forced_dec_frac` | fraction of steps with exactly 1 legal action — decision dilution |

**Opponent mix** — `opp_trained` (= self+past), `opp_self`, `opp_past`, `opp_heuristic` (v1.0
**only**), one share per versioned heuristic (`opp_heuristic11`, `opp_heuristic12`,
`opp_heuristic13`, `opp_heuristic131`, `opp_heuristic132`, `opp_heuristic14`), `opp_attacker`,
`opp_random`, `opp_scenario`.
**Denominator = grand total (league + scenario games).**

**Nested**

- `scenario_mix` — `{name: share}`, same denominator.
- `scenario_wr` — `{name: PFSP EMA}`. **Curriculum difficulty, not skill.**
- `scenario_bot_wr_win` - `{name: {bot: [wins, decided games]}}`, scripted scenario games
  this window by the bot faced.
- `league_wr` — `{name: EMA}` for scripted anchors with games > 0: the sampler's difficulty
  signal (alpha 0.1, about a 10-game memory).
- `league_wr_win` — `{name: [wins, decided games]}` for every league member played this
  window, past selves included. Window-scoped; what the `[league]` wr table prints.
- `wr_train` — `{anchor: [wins, games]}` — **the harvest** (§3.4). Window-scoped, reset each report.

NaN/inf are sanitized to `null`.

**`critic_acc` / `critic_brier` semantics changed 2026-08-21 (cloud it≈48,600):** scored on each
batch *before* the PPO update (an online held-out estimate) instead of after. Post-update they
measured the fit to the batch just trained on, which the hands critic drives to ~0.03 Brier by
fingerprinting games while generalising worse than the old public critic (held-out probe .28 vs
.21). Expect a step *up* in `critic_brier` at the seam; that is the honest number appearing.

**`critic_epochs` (2026-08-21, cloud it≈52,600):** the critic (and aux head) take gradient only on
the first `critic_epochs` of the `ppo_epochs` passes (0 = all, legacy); the actor keeps every pass.
Motivation: in-batch Brier 0.03–0.05 vs online held-out 0.21–0.23 with four passes per batch, and
every held-out view benchmark peaked on its first epoch. The mainline runs `--critic-epochs 1`
(resume-tunable launcher flag). `critic_loss` / `deckout_aux_loss` (`V`, `aux`) are averaged over
the critic's passes only, so expect both to read *higher* at this seam (one pass, no memorisation).

**`collect_stream` (2026-08-22, cloud it≈71.5k):** profiling the 128-core box showed ~20 cores
busy of 120 collect workers during collection: `ParallelCollector.submit` round-robins the
iteration's specs over the workers, so with games_per_iter == workers every worker plays ONE
game and the iteration waits on its single longest game while the rest idle. The gradient
noise scale (`gns_b` ≈ 900k decisions vs 24.5k per batch) says the slope is set by games per
HOUR, not by the games/iteration split, so the fix is throughput at unchanged batch. Streaming
submits every spec as its own task (`submit(..., per_game=True)`), keeps `stream_depth`
iteration-sized sets in flight, and each iteration `take()`s the next games_per_iter finished
games in completion order, then tops up with one set on the current weights. Staleness: served
forwards always use the server's latest weights (old_logp matches what sampled); local-fallback
nets are the submit-time weights, ≤ stream_depth updates old. Report rows carry `stream: true`.
Bookkeeping (`buf.compute`, ~0.6 s/iter, now timed as `book=`) is the next serial cost.

**Throughput ceiling = the trainer's per-game serial cost (2026-08-22, cloud it≈74k):** the
gradient noise scale (`gns_b`, epoch-0 actor minibatch grads, status `gns_b=`) reads 160k–300k
decisions against 24.5k per 120-game batch — noise-dominated, so progress/hour is set by games
per HOUR, not by the games/iteration split. Worker telemetry (`worker gap/play`) showed a game
takes 0.35 s and the worker then waits ~4 s; the in-process stack sampler
(`FISHRL_STACKPROF=1`, `fishrl/train/stackprof.py`) showed the executor's manager thread idle
and the main thread spending ~half of each iteration on transport and bookkeeping: pickle
decode of Step objects (21%), `np.stack` in `buf.compute` and `fill_critic_values` (14%), a
duplicate full-batch critic forward in `estimator_metrics` (11%), `feat[keep]` and
`np.abs(feat).sum()` over the 2.4 GB pub tensor. Fixes: POSIX shared-memory array transport
(`_shm_pack`/`_decode`, decode = memcpy in a thread pool), columnar `RolloutBuffer.cols` with
`column()` (threaded `_pconcat`) replacing both stacks, `estimator_metrics` scoring from
`batch["value"]`/`["seat_sign"]` (the same pre-update forward), slice-first turn index, guard on
256 rows, learner weights via a shm ring instead of a 10 MB blob per task, CUDA-graph buckets
to 128, worker OMP/OPENBLAS pinned to 1 (the Vast image exports 62). games/iter raised
120 → 360. Zero-copy decode then needed three more things: the soft fd limit raised in-process
(one fd per mapped block; the 1024 default crashed the trainer), `buffer.release()` right after
`compute()`, and a pooled block set (`fishrl_<pid>_pool_<i>`, free-list `mp.Queue`,
`ParallelCollector.recycle()`), because unlinking 360 fresh tmpfs blocks per iteration cost ~1.5 s
of munmap on the main thread. Result: 93k → 168k games/h (1.8×) at 468 it/h × 360. The Step-free
columnar `RolloutBuffer` followed (2026-08-23: `compute`/`fill_critic_values`/`merge` on per-game
column dicts, `steps` a lazy view-materialising property for per-step consumers; batch pinned
bit-identical by test): 502 it/h × 360 = 181k games/h. Winrate confirms the games/h thesis — same
7.5 h of wall, h1.3 moved +.021 under the old regime vs +.051 at 360 games. Remaining main-thread
time is the PPO update itself (backward ~20%, Adam ~8%); the only lever left is minibatch size.

**`critic_td_mix` + jump telemetry (2026-08-22, cloud it≈70k):** the critic loss was pure BCE
against the terminal winner, one row at a time — no TD/bootstrap term anywhere, so nothing tied
`V(main 1)`, `V(declare attackers)`, `V(two lands tapped, mana floating)` and `V(spell cast)`
together even though those transitions are deterministic. Observed: ±8% swings across tap→cast
with the *second* action collecting the swing as advantage (the tap's own δ telescopes away under
λ=.95, the cast's does not) — a systematic cast-step bonus, invisible to Brier (a ±8% flicker
costs .006). The buffer now emits `ret_p1` (seat-frame λ-return `adv + V` in the p1 frame, before
the p1 weight / normalisation) and `det_next` (next decision of the same seat in the same game with
no opponent decision between). `critic_td_mix = b` trains the critic on the soft label
`(1−b)·y_p1 + b·(ret_p1+1)/2` — pulling `V(s)` toward `γV(s')` on deterministic chains and
propagating resolved endings backwards (the pooled per-turn Brier was flat .175–.185 from turn
12 to 40+, i.e. no sharpening as games resolve). Held-out `critic_acc`/`critic_brier` still score
the true outcome, the guardrail against target drift. Telemetry `critic_jump_mean`/`_p90`/`_n`
(status `jump=m/p90`): |ΔP(p1)| over `det_next` pairs on the same turn, off the same pre-update
forward — the number that should fall when `b > 0`. Resume-tunable launcher flag
`--critic-td-mix`; deployed telemetry-first for a baseline row, then `b` = 0.5. **Verdict
(2026-08-23, 30 rows):** jump back at 0.018, Brier +.007, acc −2pp, no late-turn sharpening —
reverted to 0. Replaced by **`critic_consistency`**: `λ·(p(s)−p(s′))²` on same-turn `det_next`
pairs (both ends are the critic's own output, so it cannot move calibration). λ = 1 was inert;
λ = 50 cut the jump to 0.011 / 0.032 (−40%) on its first row with Brier/acc inside the band —
and then **stalled the h1.3 climb** (.413 → .39 plateau from it≈78.7k). The `det_next` pairs had
included PLAY_HAND/PASS/END_TURN first actions: the opponent's forced pass is not a recorded
decision, so "no opponent decision between" spanned a spell *resolving*, and λ = 50 flattened the
legitimate cast value. The batch itself was verified bit-identical (Step-free vs Step-backed on
real games). `det_next` is now restricted to `PAY_KINDS` bookkeeping actions (tap / mana /
target pick / text-change choice / commit / play order, ~31% of decisions); the jump telemetry
shares the definition. Deployed with λ = 0 for a clean recovery read; re-enable on the restricted
pairs afterwards.

**`obs_counts` (2026-08-22, cloud it≈64k):** a COUNT_DIM=22 block on the globals tail of the actor
input (after the bookkeeper belief: per-name cards the viewer cannot see + graveyard/40 + exile/8)
and of the hands critic (per-name library counts + the same scalars). Motivation: the entity
encoder's mean/max pooling yields per-name fractions and presence, never absolute counts, and the
tail carried no graveyard/exile count — so "Dandâns left in the deck" was not linearly
recoverable (the parity-bug class). Added to the live run by `fishrl/train/widen_counts.py`:
zero-initialised input columns on the heads' first Linear (+ aux head), Adam moments padded,
league selves widened — function-identical at the seam, no reset, KL anchor untouched. Bench
(88.7k v1.3-mirror states, entity encoder, 3 seeds): critic Brier .1715 → .1714, a null; the
expected value is actor-side (deckout-window decisions), unmeasurable offline. Same day, the
graveyard overflow fill became value-first (AK, one per instant/sorcery name, newest of the
rest) — `encoder.graveyard_order`, bit-identical below 32 cards.

**`obs_split` (2026-08-26, cloud it≈122.7k):** a SPLIT_DIM=64 block after the count block on the
same two tails (actor input + hands critic): 4 who-acts flags + per-name counts of pile 1 /
pile 2 / still-unassigned during a Fact-or-Fiction resolution. Motivation: the five revealed
cards leave the library and live only in `pending.context`, and the splitter's in-progress
arrangement lived only in the env-side `CompoundBuilder` — NEITHER net could see the split being
made. Measured at it=122.7k: critic V exactly flat across the five `PICK` toggles (mean |dV|
0.0000, n=1,587) with the whole ~0.14 swing landing after the opponent's pile choice, so GAE
handed every toggle identical advantage and could not localize the wrong pick — the mechanism
behind the 0–5 degenerate-split rate sitting frozen (17% vs h1.3 / 44% mirror) across three
checkpoints of training and 330k `fof_split` scenario games while the critic's PRICING of the
outcome sharpened (−0.086 → −0.171). The builder now mirrors its live arrangement into the
pending context (the engine's own `update_fof_split` + an env-owned `assigned` key), the block
is filled from `g` alone (`features.split_context_block`; viewer-oriented flags on the actor
tail, p1-oriented for the critic), and the collectors' compound-substep encode dedupe re-encodes
while `features.split_live(g)` (the one pending whose context changes within a `decision_id`).
Added to the live run by `fishrl/train/widen_split.py` — the same zero-column in-place widening
as `widen_counts` (the block is all-zero outside a FoF resolution, so the seam is
function-identical everywhere else).

**`obs_ctx` (2026-08-26, the observability audit's fix pack):** the audit
(journal `2026-08-26-observability-audit.md`) aliasing-proved four more blind spots. The pack
appends CTX_DIM=133 to the actor tail (viewer-oriented) and CTX_DIM+CRITIC_CTX_EXTRA to the
hands critic: (a) the top-two stack objects' TARGETS (name + owner + creature/land/on-stack
flags — an opponent Spray at my fish vs my land was bit-identical before, incl. the mask;
28.9 response rows/game); (b) `search_library` eligible per-name counts (searcher-only — the
library is hidden from the other seat); (c) builder ARRANGEMENTS mirrored into
`pending.context` by the CompoundBuilder for scry/reorder/putback/bottom/discard/attackers
(pile counts + last-placed; a Ponder reorder previously had only its first pick informed);
(d) the blocker focus. The critic extra carries step/pending one-hots + p1-oriented combat +
pay — context the actor always had in its perspective globals but the hands view lacked
(mid-combat states were aliased for V). The same flag gates `masking.pick_list`: the
`search_library` / `choose_graveyard` PICK_SINGLE order becomes NAME-SORTED (stable index
semantics; the engine order was blind — Mystical Tutor's fetches were provably uninformed,
which explains the old "Tutor value-negative" result — and the graveyard order desynced from
the value-first encoded rows at gy>32). An action-semantics change that costs nothing: the
replaced behaviour was aliased. In-place migration: `fishrl/train/widen_ctx.py` (per-net K:
actor +133, critic +174).

### 3.3 The eval row — `stats.json → evals[]`

Written by `fishrl.eval.parallel_panel`, out-of-band on a timer, reading `latest.pt` so it never
pauses training.

| Field | Meaning |
|---|---|
| `it`, `frozen_at` | policy iteration evaluated |
| `elapsed_h`, `wall_time`, `took_s`, `n`, `workers` | run metadata |
| `random`, `attacker`, `heuristic`, `heuristic11`, `heuristic12` | anchor win-rates |
| `frozen` | vs the frozen self, wins over all games |
| `anchor_n` | `{anchor: {train, topup}}` — the sample provenance |
| `fresh` | `{anchor: [wins, games]}` over the games this panel played itself |
| `harvest_from` | high-water report `it` consumed |
| `new_best` | did this panel roll `best.pt` |
| `source` | `"eval"` (or `"inline"`, `"journald-inline"`) |
| `seat_p1_wr`, `seat_p2_wr` | same shared policy in each seat — any gap is learned asymmetry |
| `play_wr`, `draw_wr` | win-rate on the play vs on the draw — **a separate axis from seat** |
| `choose_first_frac` | how often the policy chooses to play first |
| `seat_diag_n` | decided games behind the seat diagnostics |

**The draw convention** (`metrics.py:8-11`, module-wide): **denominator = ALL games including
draws and truncations; numerator = strict wins only.** This holds for every anchor, and it is what
makes harvested and freshly-played games poolable into one estimate.

Anchors are seeded per-chunk, so a panel is **reproducible for a fixed checkpoint + worker count**
— hour-over-hour deltas reflect the policy, not sampling noise.

`best.pt` is ratcheted on the **maximin over the scripted anchors, counted on the panel's fresh
games** (harvested games were played by earlier policies, so they stay in the reported curve
only): a panel's score is its *lowest* fresh anchor win-rate — the wr vs its hardest
opponent, in practice the newest testbench heuristic. The stored best is scored the same way
on games it did not win its place with: every panel has `best.pt` play as many anchor games
again, on a seed band of their own per replay (a panel's seeds are fixed, so its own games
would only reproduce the winning score). Each replay is scored as a panel is, by its lowest
anchor rate, and `best_score` is the mean of those scores (`replay_scores` in `best.json`,
with the pooled per-anchor counts in `remeasured` and the number of replays in `replays`);
`best_n` is the games behind it. The minimum of several noisy rates reads below the true
weakest rate, by more the fewer games each rate has, so both sides of the comparison take
their minimum over rates of one panel's size: the minimum of the pooled rates would sit
higher than any single panel is expected to score, and a challenger that is really better
by six points would be promoted about one time in a hundred. The bar is the stored
checkpoint's measured strength, which sharpens with every panel, and not the highest of
many ~100-game panels. best.pt rolls when a panel's score beats `best_score` by more than
two standard errors of the difference between the two rates. The replay doubles a panel's
anchor games. A `best.pt` that is not the checkpoint
`best.json` names (`it`; a panel killed between its two writes) keeps its place and starts
a pool of its own from that replay. A `best.json` written without `best_n`, or a `best.pt`
that is missing or of another observation layout, is superseded by the next panel.

### 3.4 The harvest — why win-rates are "out of more than 100"

Every iteration, training plays real games against the very anchors we want to measure. Throwing
those outcomes away and re-playing 100 fresh games would be wasteful.

So the trainer counts them (`wr_train`, under the **eval convention** — all games in the
denominator, strict wins in the numerator) and the panel pools them with its own games:

```
combined[anchor] = (harvested_wins + topup_wins) / (harvested_games + topup_games)
```

`anchor_n` records the split, e.g. `{"heuristic": {"train": 281, "topup": 100}}` → that 0.189 is
out of **381 games**, not 100. This is why panel win-rates have denominators above the nominal
`--n-games`.

> **Note — this changed.** `plan_topup` **used to** play only each anchor's *deficit*
> (`max(0, target − n_train)`), capping the combined sample at `target` — a *cheaper* panel with
> the same noise. It now plays the **full target unconditionally** and harvested games are **extra
> samples on top** (`parallel_panel.py:165-176`). **Harvest now buys precision, not cheapness.**

`find_harvest` uses a **high-water mark**: each eval records the highest report `it` it consumed,
and the next takes everything strictly above it. This replaced a "newest unconsumed row only" rule
that silently dropped reports landing while an eval was in flight. Rows older than
`--harvest-max-age-seconds` (7200) are skipped as a stalled-trainer guard. **Any harvest miss
degrades to a full panel, never a thinner one.**

Harvestable anchors: `heuristic`, `heuristic11`, `heuristic12`, `attacker`, `random`. The frozen
self is **not** harvestable (league past-selves are ring members, not the eval's snapshot).

### 3.5 The tick row — `ticks.json → ticks[]`

Per iteration, flushed at most every 60s, ring-capped at 2000:
`it`, `wall_time`, `T`, `games`, `policy_loss`, `critic_loss`, `entropy`, `approx_kl`,
`guesser_loss`, `public_loss`, `collect_s`, `update_s`, `cpu`, `ram`, `gpu`.

`cpu`/`ram`/`gpu` are percentages sampled by a daemon thread every 5s; **`null` where unavailable**
(the ODROID has no GPU). Ticks are re-seeded from disk on resume so the ring is continuous.

### 3.6 The checkpoint payload

`format: 1`. Carries everything needed to resume **seamlessly** — a crash loses at most the
in-flight iteration and never re-runs warmup:

- `config` — the architecture record: `seed`, `encoders{actor,critic,guesser,public}`,
  `use_belief`, `hidden`, `actor_hidden`, `critic_hidden`, `card_dim`
- `done` (iteration), `elapsed` (cumulative seconds), `frozen_it`, `warmup_done`
- `models` + `frozen` — four state_dicts each
- `optim` — all three optimizers (`ppo`, `g`, `p`)
- `rng` — torch/numpy (+ CUDA). Restored via `.cpu()` because a `--gpu` resume maps everything to
  CUDA and torch demands CPU ByteTensors — a real bug that was fixed (`2b87d37`)
- `league` / `scen_league` — member EMAs, game counts, and the past-self ring weights

**Not** in the checkpoint: `wr_train`, `opp_mix`, `gwin` — all window-scoped and durable only via
`stats.json`. An encoder mismatch on resume is a hard `ValueError`.

### 3.7 Log lines (a parsed contract)

The journald/stdout lines are **parsed** by `backfill_stats` and the website collector, so their
format is a contract, not cosmetics:

- `[status …]` — the per-report human line; the float class in the parser is `[-\d.naif]+`
  specifically so it matches `nan` **and** `inf`. A float class that can't match them makes the
  **whole line** unparseable and drops the entire row, not just one field.
- `[league it=] games= trained= (self= past= heuristic= attacker= random=) h11= h12=` — the paren
  block is a **strict 5-token sequence** for parsers, so `heuristic=` there is the **merged**
  v1.0+v1.1+v1.2 count; the split rides *after* the paren. After the bar, `name=rate(n)` per
  member: this window's wins over its `n` decided games, hardest first (`nan(0)` unplayed).
- `[scenario …]`, `[eval …]`, `[warmup]`, `[resume]`, `[stop]`, `[archive]`, `[pcollect]`.

`fishrl.eval.backfill_stats` recovers history from journald into the exact live schemas
(idempotent; live rows win). Dedupe keys: reports on `it`; **evals on `(it, wall_time)`** — the
eval service can legitimately re-score the same iteration later, and both points are wanted.

### 3.8 The dashboard (`fishrl.serve`)

Four panels: **win-rates** (5000-it running mean, faint raw dots), **system utilization** (250-tick
mean), **throughput**, **opponent mix** (stacked). SSE first for no gap, then a full range fetch,
`/api/summary` polled every 5s.

Endpoints: `/api/summary` (never redirected — this machine's state), `/api/reports|evals|ticks?since_it=N`
(responses carry `run` = ckpt-dir basename, since iteration counters reset across runs),
`/api/stream` (SSE), `/api/archives` + `/archives/<file>` (local only), `/api/action` (gated by
`--allow-actions`).

Plotted series: `heuristic`, `heuristic11`, `heuristic12`, `random`, `attacker`, `frozen`,
`seat_p1_wr`. **★ stars mark `new_best`, and only on the `heuristic` series.**

---

<a name="part-4"></a>
## Part 4 — Traps for telemetry consumers

Read this section before plotting anything.

1. **`random` and `attacker` are inflated before `02ac079`.** The `enforce_free_attack` rule
   forfeited *scripted opponents* that declined a free attack (§2.6). It applies to every row
   written before the next trainer restart after that commit. **`heuristic*` was never affected**
   (different driver). Expect `random`/`attacker` to **drop** to honest values at the restart —
   that is the fix landing, not a regression.
2. **`scenario_wr` has a step DOWN on 2026-07-10.** The scenario engine seat was upgraded from
   heuristic v1.0 to v1.2 (`a8f7151`). Stronger opponent, not an agent regression
   (`scenarios/base.py:34-37`).
3. **`heuristic=` means two different things.** Merged all-versions inside the `[league]` paren
   block; **v1.0 only** in `stats.json`'s `opp_heuristic` and in every WR field.
4. **Two denominators for the opponent mix.** `stats.json`'s `opp_*` uses the grand total
   (including scenarios); the human `[status]`/`[league]` log lines stay league-normalized.
5. **Win-rate denominators exceed `n`.** See the harvest (§3.4) — use `anchor_n`, not `n`, to know
   the real sample size.
6. **`scenario_wr` is not a skill metric.** It is a PFSP difficulty EMA. Judge progress on the
   full-game vs-heuristic eval only.
7. **`pipeline` is sparse.** Absent means strictly on-policy; don't read absence as `false` from a
   schema that never had the key.
8. **`elapsed_h` is cumulative across restarts**, and `it` **resets across runs** — segment by
   `run` (ckpt-dir basename), not by `it`. Merged relay histories also interleave `host`.
9. **Persisted but never plotted**: `seat_p2_wr`, `play_wr`, `draw_wr`, `choose_first_frac`,
   `seat_diag_n`. Available to any consumer that wants them.
10. **Computed but never persisted**: `first_player_p1_frac`, `n_games` from `seat_diag_rates`.
11. **Seat diagnostics are off by default** (`--seat-diag-games 0`); the PC launcher passes 48.
12. **`pub_*` and `brier_gap` vanish** under `--train-public 0`.
13. **`gpu` is `null` on the ODROID.** Absent series ≠ zero.

---

<a name="part-5"></a>
## Part 5 — The current run

> **v3 addendum (2026-08-17).** The run described below (`checkpoints-v2`) is now the
> PRESERVED previous lineage; the active run is **`checkpoints-v3`**, restarted after two
> independent audits ("The Dandân Audit", "The Guesser Deposition") measured both
> privileged-information consumers as no longer paying for themselves. What changed:
>
> - **`belief_mode="bookkeeper"`** — the HandGuesser is GONE (no net). The actor's 20-dim
>   belief slot carries the analytic hand bookkeeper (`features.bookkeeper_counts`): known
>   opponent cards + unseen-pool proportions × public hand size. Measured: the guesser's
>   learned edge over this was 0.026 nats (11% of headroom), decaying to ~0.005 by the
>   endgame, while its forward cost ~32% of collection.
> - **`critic_view="public"`** — the PPO critic (`PublicCritic`) reads the PUBLIC encoding;
>   the god encode is off the hot path and the separate PublicEstimator no longer exists.
>   §1.5's asymmetric-critic rationale and §3.2's `brier_gap` therefore describe the
>   pre-v3 stack; measured 2026-08-17, the privileged head's Brier edge had depreciated
>   to ~0 (0.202 vs 0.197 on fresh mirror play).
> - **`critic_deckout_aux`** — the public critic carries a deckout-winner auxiliary head
>   trained on empty-library-draw-ended games (the parity-credit lever; §2.4's PBRS
>   proposal re-scoped: the 2026-08-17 ablation showed the ACTOR now uses the clock —
>   deckout-scenario wr 0.380 with it / 0.164 zeroed / 0.080 inverted — while the critic
>   still underweighted parity).
> - **`text_change_mode="guided"`** — the 5×5 `choose_text_change` block is masked down to
>   {EFFECT, NO-OP} (`spaces.masking`): the type written on the targeted card → a type
>   absent from its controller's permanents, plus one provably-inert pair. `auto` masks to
>   {EFFECT} alone (played by the forced-decision fast path). `A.N` is unchanged.
> - **Warm start** — the v3 actor initializes from `checkpoints-v2/best.pt` via
>   `fishrl.train.bootstrap_v3` (shapes identical; the belief slot keeps its width), with
>   a freeze-actor phase + KL-to-teacher anneal + lowered `--ent-start` in `train.args`.
> - **Telemetry**: v3 report rows carry `critic_acc`/`critic_brier`/`deckout_aux_loss`
>   instead of `guesser_loss`/`public_loss`/`priv_*`/`pub_*`/`brier_gap`/`gmae`; the
>   `[status]` line prints `calib critic(acc=…,brier=…) aux=…`; `backfill_stats` parses
>   both eras. Historical NOTE: `gmae` was never anchored (an all-zeros predictor scores
>   0.203 vs the guesser's 0.207) and `choose_first_frac` was pinned at 0.0 by a bug
>   until 2026-08-17 (`fc3d9eb`).
>
> Legacy checkpoints (v1/v2/bc) load everywhere via `config_from_checkpoint`'s
> era-defaulting; `critic_watch`/`ab_encoder`/`guesser_eval`/`belief_sensitivity`/
> `actor_headtohead`/`probe_knowledge` are legacy-only tools and refuse v3 payloads with
> a clear error.

`checkpoints-v2`, launched from `deploy/train.args`:

```
--encoder flat --critic-encoder entity --actor-encoder entity
--actor-hidden 768,768,384 --card-dim 128
--scenario-pool --pool-frac 0.6 --warmup-games 16
--ent-end 0.008 --ent-anneal-iters 250000
--scenario-weight board_presence=0.5 --scenario-weight deckout=0.5
```

Live architecture (read back from `latest.pt`):

| Net | Params | Encoder | `enc_dim` |
|---|---|---|---|
| actor | **2,677,021** | entity (d=128) | 2141 |
| critic | 1,494,785 | entity (d=128) | 2080 |
| guesser | 1,740,564 | flat | — |
| public | 1,720,065 | flat | — |

The two scenario weights at 0.5 are pointed **directly at the known weakness**: `board_presence`
and `deckout` are the two deckout-race scenarios, and the deckout race is the gap (§2.4).

Known-open items, none approved:
- **Deckout potential-based shaping** — the designed lever on the proven-ignored clock (§2.4).
- **Tier-3 throughput** (`--games-per-iter 24-32`, `--minibatch 1024`) — flags exposed, needs a
  settled-policy A/B.
- **Cyclical entropy re-heat** — implemented, off. Enable if the run stalls
  (`--ent-reheat-period 150000 --ent-reheat-peak 0.015`).
- Belief on/off win-rate ablation; an `it=0` eval to capture the untrained baseline.

---

<a name="part-6"></a>
## Part 6 — v4: card tokens, transformer backbone, pointer head

v4 is a fresh start, built from a review of the v3 stack's observability blind spots
and systems costs. The guiding constraint: every fact a decision depends on must be
*visible* as an explicit field (not left to inference), and every slot action must
be scored from the card it refers to.

### 6.1 Observation

One token format serves both views (`obs/encoder.py`):

```
[T_CARD = 97 card tokens x CARD_F] [globals] [index map (actor only)]
```

Tokens are packed on the CPU: occupied cards only, zone by zone in priority order
(own hand, own battlefield, stack top-first, opponent battlefield, opponent hand,
known library, decision candidates, exile, graveyard), each carrying its zone as a
one-hot field. The pool is 80 physical cards with no tokens, so with up to eight
stack-ability duplicates and a few off-table candidates 97 never truncates in
practice; if it would, the value-ordered graveyard tail goes first. The model adds a
[CLS] token (sequence length 98). Packing on the CPU keeps every tensor shape static,
which the CUDA-graph inference server needs.

What a token carries that v3 rows did not:

| Fact | v3 | v4 field |
|---|---|---|
| Which blocker blocks which attacker | not encoded | `atk_id` on attackers, matching `blocks` on blockers |
| An attacker that was blocked, after its blocker left | not encoded | `blocked` (it deals no damage to the player) |
| Which stack object targets which card | top four only, via a side pack | `stk_id` on stack tokens (depth from top, six deep), matching `tgt_by` on targets |
| Spell vs triggered vs activated; modal choice | not encoded | `stk_kind`, `stk_mode` |
| The permanent an ability on the stack came from | its battlefield row vanished | the source keeps its own zone's token; the ability is a separate stack token |
| Permanent vs until-end-of-turn text change | one "altered" bit | `txt_perm`, `txt_eot` |
| What a card reads once this turn's changes expire | not encoded | `revert_tl`, `revert_ot` |
| Phased out | not encoded | `phased` |
| Known library card's depth | slot order only | `lib` (depth, top 1-3 one-hot, cards below, bottom, whose turn-draw reaches it; for a rearranged run, its extent and length) |
| Who knows a library slot | the viewer's exact knowledge only | `lib_know` (each seat: exactly, or within a run) |
| Which own hand card the opponent has seen | not encoded | `opp_knows` |
| The spell being cast while its targets or cost are chosen | not encoded | `casting` on the spell (with `stk_mode`), `cast_tgt` on its chosen targets |
| The spell whose resolution is waiting on a choice | absent | a stack-zone token flagged `resolving` |
| Graveyard order | not encoded | `gy` (newest card, recency over the last eight) |
| Land played this turn | not encoded | `land_played` global per player |
| Islands and creatures controlled, opening hand kept, priority passed, who played first | not encoded | `islands`, `creatures`, `kept`, `passed`, `first` globals per player |
| Accumulated Knowledge copies in graveyards; picks left in a multi-pick decision | not encoded | `ak_gy`, `picks_left` globals |
| The acting seat's in-progress compound arrangement | builder progress scalar | `placed_a`/`placed_b`, `place_pos`, `focus`, pending blocks |

The index map holds, for each slot action family (hand slot i, battlefield slot i,
PICK_SINGLE k, PICK_A k, PICK_B k), the token that action refers to (-1 = none), plus
a name-vocabulary index per PICK_SINGLE k < 20 for `name_card` (the picks are distinct
names, so they fit in the first 20 slots). The candidate lists come
from one shared contract (`spaces/candidates.py`) used by the mask, the action
application, the compound builder and the encoder, so the four cannot drift.

Visibility is enforced in the encoder, not left to a view helper: the opponent's
unseen hand cards are identity-free tokens, and the opponent's decision context is
hidden (only the pending type and whose decision it is are public; Fact or Fiction
piles are face up and shown).

**Library knowledge.** The actor gets a token for every library slot either seat
knows something about: the card where the viewer knows it, a face-down token where
only the opponent does (what the opponent has looked at is public). A slot neither
seat knows has no token. Knowledge has two grades. A seat knows a slot *exactly*
(`LibrarySlot.known_by`) after looking at it or placing it. When the other seat
privately rearranges slots a seat knew (scry keeping the cards on top, Ponder,
Halimar Depths), that seat still knows which cards are in the run but not their
order (`LibrarySlot.run`, `loose_by`): the run's tokens carry its extent instead of a
depth and are packed in name order, so the true order cannot leak. Run knowledge is
dropped when the rearranger draws from the run unseen, and a run of one slot is exact
knowledge again. A scry that bottoms a card clears the watcher's knowledge of the
scried slots, except that a single scried card is known wherever it went. The
bookkeeper counts loosely known cards as seen. While a seat searches the library it
sees all of it: one library token per card name with its copy count, the eligible
names being the candidates.

The critic view is p1-oriented, sees both hands and every pending decision's
context, gets the true top twelve library cards as library tokens (with depth and each
seat's knowledge of them), and carries exact per-name library counts in its globals. Counts alone look the same
for every library order, so without the top cards a committed scry, put-back or
reorder could not change the critic's value and those decisions earned credit only
through the final outcome. It also carries who controls each seat (learner, past self, random,
attacker, or which heuristic version, the last read off the engine state) and the
training scenario, if any: the same board is a likely win against heuristic v1.0
and a coin flip in the mirror, and a scenario's terminator changes what winning
means. The actor's globals carry the bookkeeper belief and unseen-pool counts, and
the compound-builder progress (critic rows no longer carry that always-zero column).

**Interchangeable choices are offered once** (keys in `spaces/candidates.py`,
applied by `spaces/masking.py` and `spaces/compound.py`): only the first slot of
each class of identical cards is legal per action (same name, effective text and
text-change history, stats, damage, counters, tapped/summoning-sick/phased state). A
hand card that is cycled, put back, discarded or bottomed also keys on whether its
owner's opponent knows it, a bit its token carries as `opp_knows`, since letting go
of the seen copy reveals less. A played card does not: the engine credits a play to
the copy the opponent knew, so either copy leaves the same knowledge behind. This holds at
priority, while paying, for single picks (Mystical Tutor's hidden library cards per
name, graveyard and put-from-hand picks) and for compound picks (discard, put back,
bottom, scry, reorder, Fact or Fiction split, attackers, blockers). A target also
keys on its controller, and a permanent that is in combat or targeted by a stack
object is a class of its own, as a target and as a mana source. Identical triggers
from identical sources are ordered once. A land's plain mana ability is not offered
beside the land tap that gives the same mana. Two untapped
Islands are one payment choice, not two: before this, payment steps offered 4.3
legal options on average but 2.3 distinct ones, the entropy bonus rewarded spreading
probability over identical lands, and their advantages were noise. Mystical Tutor
was worse: all copies of a name share one candidate token, so eight Memory Lapses
took eight times the probability of a single Day's Undoing at equal logits.

**Each set is built one way** (`spaces/compound.py`). A compound pick that ends in a
set (discards, attackers, a blocker assignment, a Fact or Fiction split) offers one
action sequence per distinct result. The pick order is list order with identical
items brought together. Discards and attackers are picked forward through it. A
blocker assignment names an attacker and then at least one blocker for it, attackers
forward through their pick order; identical attackers take their blocker sequences
in non-decreasing order, so swapping two of them is not a second assignment. A split
assigns one class of identical cards at a time, pile-1 copies first, and while every
class so far is split evenly pile 2 takes no more copies of the next than pile 1 (the
piles are interchangeable). Otherwise n! orders of the same set, or both labellings
of one split, were distinct trajectories with the same outcome.
`tests/test_compound_canonical.py` enumerates every path of small cases: each result
is reached exactly once and no build dead-ends.

**Which decisions reach the policy** (`env/driver.py`, `env/aec_env.py`,
`spaces/masking.py`):

- **Stops** (`stops_mode="default"`): a seat gets priority in its own upkeep (a
  tutor or a mill there decides what the draw step gives it), main phases,
  declare attackers, declare blockers and end step, and in the opponent's upkeep,
  draw step, begin combat, declare attackers, declare blockers and end step, plus
  whenever an opposing object is on the stack.
- **Idle grants are passed by the env** and never shown or recorded: a priority grant
  where PASS is the only legal action, and a combat-step grant with no attackers and
  an empty stack. The scripted-opponent match applies the same rule, and its decision
  cap counts the learner's decisions against half the two-seat cap.
- **Casting or activating keeps priority**: the player passes as its own action, so
  it can respond to its own spell or ability.
- **Mana abilities** are offered while paying a cost. At priority only a mana source
  that an opposing spell or ability is about to change may be used (one it targets, or
  a typed land under an opposing land-mode Vision Charm): sacrificing it leaves the
  spell without a target, and tapping it floats the mana until the step ends, which
  is offered to a seat with something to spend mana on (a spell or a cycling card in
  hand, or a permanent's ability with a cost).
- **Text change** (`text_change_mode="guided"`): one action per distinguishable
  outcome. The live types are Island plus any type written on a permanent or a spell
  on the stack; each from-type the change would rewrite is paired with every live
  type and with one representative of the rest, and one inert pair declines. With
  nothing to rewrite, the inert pair is the only action. The from-type is one of
  the five basic types or, for Vision Charm, The Surgical Bay's Sphere (30 ids:
  six from-types by five to-types).

**Deliberate limits on the learner.** Everything the learner cannot do or see that
the rules or the heuristic bots allow, and why each limit stays. A new limit belongs
here with its reason; the 2026-12-05 audit (three independent passes, plus a replay of
91k heuristic plays against the learner's windows and masks) found nothing else.

| Limit | What is lost | Why it stays |
|---|---|---|
| The actor sees the current state only (no recurrent memory) | Inferences from past public events: mana the opponent held up and did not use, counters they declined, what Predict named | Open design decision. Knowledge flags (`known_by`, `loose_by`), the bookkeeper belief and graveyard recency carry what the past revealed about cards |
| No stop in the opponent's main phases (empty stack), own draw step, own beginning of combat, or the combat damage step | Nothing material: the opponent's beginning of combat and end step come right after their main phases with no sorcery-speed play between, own main 1 covers own draw and beginning of combat, and a step entered by a response stays held | Each would only add decisions |
| Idle grants passed by the env: a grant where PASS is the only legal action, or a combat-step grant with no attackers and an empty stack | None: the first has no choice, and the second repeats the window before it (beginning of combat on the opponent's turn, main 1 on one's own) with nothing changed | Each would only add a forced decision |
| Mana abilities at priority only for a source an opposing effect is about to change (a target, or a typed land under a land-mode Vision Charm) | None: mana empties at the end of each step and every cost is paid inside a payment | Floating mana for nothing is a free stall action |
| No `CANCEL_PAY` or `TARGET_CANCEL` | None: a cast is offered only when it is payable and has legal targets | Cancelling is a reversible stall |
| Identical cards, targets, blockers and pile members merged into one action | None: each merged class has one outcome | Duplicates split probability and inflate entropy |
| Guided text change: one representative for basic types written nowhere | None: those types are interchangeable | As above |
| Vision Charm's artifact mode is absent | None: the pool has no artifacts | - |
| Combat damage is assigned automatically, lethal first | Nothing in this pool: its one creature, Dandân, has no trample | The bots are assigned the same way |
| Capacities `HAND=16`, `BF=34`, `PICK_K=64`, `CMP_K=20`, stack view 8, known-library view 12 | Only beyond the observed maxima: hand 14 and battlefield 23 in bot games, stack 7 and 9 known library slots in random play | Fixed tensor shapes |
| Brainstorm wipes the opponent's knowledge of the caster's whole hand (`engine._forget_hand`) | "X is in hand or in the top two" | Engine-level and symmetric: the bots read the same knowledge |
| Constructed scenarios deal every seat an Island, from tables measured on games of v1.3 and v1.4 against v1.4 | Invented positions in which a seat plays islandless | Islandless positions come from recorded games ([SCENARIOS.md](SCENARIOS.md) section 6); in bot games the islandless seat is a separate regime (life 20, no fish, a full hand) that one set of tables cannot blend with combat play |
| Decision cap (2,000 decisions; 1,000 for the learner against a bot) | Games past it are truncated | The tail bootstraps from the critic, not scored as a draw |

Per-name count globals (`belief`, `unseen`, `lib_counts`) are divided by
`COUNT_SCALE` = 10, and the [CLS] projection ends in a LayerNorm, so neither enters
the network an order of magnitude above the other inputs.

Storage is fp16 (index-map integers are exact). The layout is a pure function of
`obs/encoder.py` (no process-wide switches); `LAYOUT_ID`, a hash of every field and
width, is saved in each checkpoint and loaders refuse a mismatch.

### 6.2 Model

`models/backbone.py`, shared architecture (separate weights) for actor and critic:

1. **Card encoder**: name embedding (a bias-free linear over the one-hot) plus a
   feature MLP (GELU), summed, LayerNorm; padding tokens zeroed.
2. **[CLS]** projected from the globals, then LayerNorm.
3. **Pre-LN transformer blocks** (`--tf-layers`, SDPA, QK-norm: queries and keys
   LayerNormed per head, so attention logits cannot grow without bound over a long
   run). Padding keys are masked, and the attention logit of token i on token j gains
   a learned per-head, per-layer scalar for each of four relations read off the link
   fields: stack object -> its target, target -> stack object, blocker -> attacker,
   attacker -> blocker. [CLS] is always a valid
   key, so an all-zero pad row still attends to something and never yields NaN.
4. **Context**: per-zone masked mean and max pooling (max via `scatter_reduce` over
   zone ids, no (B, T, Z, d) broadcast), [CLS] and the globals through a residual MLP.

**Pointer head** (`models/policy.py`): one token head, an MLP over
`k(token) + q(context)`, scores every token for all pointer columns at once: hand
actions (play, alternative cost, cycle), land tap and the two ability slots,
PICK_SINGLE, PICK_A, PICK_B, and a pile-worth column. Each slot action gathers its
column from the token the index map names, so a slot index carries no meaning of its
own. The head is pointwise over tokens, so this equals scoring the 150 gathered slots,
at W tokens instead. `name_card` scores the name embedding after it cross-attends
over the card tokens (plus a null key from the context), so naming the top card can
find the known top library token. FOF_CHOOSE adds, per pile, the sum of its tokens'
pile-worth to a context term. All other actions are a linear head on the context.
Output layers start at orthogonal gain 0.01 with zero bias, so every legal action
starts equally likely. Logits are cast to fp32 before masking with -1e9, so masked
entries underflow to exactly zero probability and entropy stays clean.

**Critic** (`models/estimators.py`): backbone context -> trunk (`--critic-hidden`)
-> value logit and deckout-winner aux logit, both on the trunk's last hidden layer.

### 6.3 Training

- **Separate optimizers** for actor and critic (AdamW, `--weight-decay` 0.01 on
  weight matrices only, not biases, norms or the relational table), each with its own gradient
  clip, on a shared schedule: linear warmup over `--lr-warmup-iters`, then optional
  cosine decay to `--lr-min-frac` by `--lr-decay-iters`. The schedule is re-asserted
  every iteration, so resuming with a new peak LR takes effect immediately.
- **Actor minibatches cover choice steps only** (more than one legal action). A
  forced step has logp 0 and no gradient; including it diluted minibatches,
  entropy and clip fraction by about a quarter. The critic trains on every step.
  Advantages are normalised over choice steps.
- **Length buckets**: tokens are front-packed and rows average about 36 of 97 token
  slots. Each optimizer step is a uniform random minibatch, split by token extent
  (`token_buckets`, default widths 48 and 72, then 97) into micro-batches that run at
  their bucket's width and accumulate gradients; a micro under an eighth of the
  minibatch joins the next wider one. Trimming is exact (the tail is padding) and
  `torch.compile` sees one shape per width. An earlier version drew whole
  minibatches within one bucket: as token count tracks game phase, every step was
  all early game or all late game, and the gradient-noise-scale probe (which assumes
  IID minibatches) read high. The value pass and local CPU inference trim the same
  way; the CUDA-graph inference server stays at full width.
- **Consistency pairs** (`--critic-consistency`) are consecutive recorded steps of
  one payment: same game and seat, adjacent rows, both with the in-pay global set.
  Each pair rides
  in the narrowest micro wide enough for both rows, in the same forward pass. The
  penalty is a pair sum over the mean pairs per minibatch, so every pair weighs the
  same wherever it lands.
- **Credit**: `gamma` 1. The reward is the terminal result and the critic predicts
  undiscounted P(win), so any gamma below 1 adds -(1 - gamma) V per step to the TD
  error, which rewards a losing seat for extra steps; `max_decisions` bounds stalling.
  `lam` is 0.95 per choice or payment step: the trace does not decay across a forced
  step (one legal action), so a choice's advantage is the same however many forced
  steps were recorded after it. The value and aux heads and the sigmoid run in fp32
  under autocast: a bf16 logit left P(win) with about 130 distinct values over a
  batch of 11,000 rows, and GAE differences those.
- **Fresh-run regime**: `deploy/train-v4.args` carries v3's final curriculum (its
  scenario weights, scenario self-play 0.6, scenario boost 0.5) with consistency 2
  (v3's 25 was tuned on a trained critic). The LR decays by cosine over 1.5M
  iterations and entropy anneals to 0.008 over 1.46M by iteration count: about 48
  million games at 32 per iteration, the run's game budget (GOAL.md); both lengths
  are re-sized to 48 million games at the rented machine's games per iteration.
  The past-self ring takes a snapshot every report until full, then every eighth;
  the report counter is saved in the checkpoint, so a resume keeps the cadence.
- **Scenario grading**: a terminator grades the lesson against the scripted seat. A
  scenario game that rolls self-play plays to its natural result, both seats
  training. A terminator's "draw" is a decided game, not a truncation. The
  difficulty EMA that drives scenario sampling is fed by the scripted games only:
  with both seats the learner, p1's result measures how lopsided the constructed
  position is.
- **Failure handling**: an optimizer step whose gradient norm is not finite is
  dropped and logged (`[update] ... dropped`), so one bad minibatch cannot put NaN
  in the weights and the checkpoints after it. A game that raises in a worker comes
  back empty with its traceback in the log (`[collect] game skipped`); the run's count
  is in every checkpoint and stats.json report (`game_errors`). Once more than four
  games and 0.2% of the session's last 50,000 games have done so, the trainer saves
  and exits with code 3, which the launchers do not resume. A dead worker rebuilds
  the pool once and replays every chunk it took down; the rest of the old pool is
  killed first, its inference slots are freed, the free list of pooled result
  blocks is rebuilt on a new queue (a worker killed while reading the old one
  leaves it locked), and a block a worker
  died holding goes back on the free list at the next moment nothing is in flight
  (each block records its borrower's pid until the trainer has it). A set of games
  that is not back after 15 minutes has its workers killed and counts as the
  collector giving up, and so does an inference server that does not take the
  iteration's weights and acknowledge them within a minute (it is killed). When the collector gives up
  (or the inference server is gone) the trainer saves the state at that iteration
  boundary and exits non-zero, and `deploy/fishrl-pc.sh` resumes it after 30 s
  (`restarts.log`). A trainer that resumes and fails before finishing an iteration
  writes nothing, so the launcher counts deaths that left `latest.pt` as it was, and
  three in a row end the session. A training loop that has not come round in 30
  minutes (a main thread stuck in a GPU call or waiting on a child raises nothing)
  is ended by a watchdog thread with exit code 5, after a dump of every thread's
  stack, and resumed like any other death. `--gpu` without CUDA exits with code 4
  before anything is touched and is not resumed. SIGHUP is a graceful stop like
  SIGTERM and SIGINT; the inference server and the collector workers ignore SIGINT
  and SIGHUP, so a Ctrl-C or a closed terminal reaches a trainer whose children are
  still there to finish the iteration.
- **Frozen anchor**: a report-time save pairs the current policy with the previous
  report's, which is the pair the eval panel plays as "vs frozen self"; the anchor
  rolls forward after the save. `at_report` in the payload tells a resume to roll it
  before its first update, so a save written before then still holds that pair.
- **Systems**: bf16 autocast on CUDA (`--amp`), optional `torch.compile`, telemetry
  accumulated on the device, and the gradient-noise-scale probe only every
  `--gns-every` iterations. `torch.compile` builds one graph per token width plus one
  each for a batch of 1 and a batch equal to the width, so a run has a handful of
  one-off 10-25 s pauses the first time each occurs. The collector's worker
  processes are replaced every five hours by building a
  new pool between a gather and the next submit, when nothing is in flight; the
  fresh workers rebuild the scenario pools, about 50 s for all 16. `ProcessPoolExecutor`'s own
  `max_tasks_per_child` is not used: on CPython 3.12 a retiring worker is replaced
  only if no other worker is idle, so the pool shrinks and can end with queued tasks
  and no worker. Workers are always spawned: a fork of the trainer would copy its
  dozens of threads' locks in whatever state they were in and would not read the
  one-thread BLAS environment the collector sets for its workers. A worker takes its
  inference slot under a lock shared with the others. Under `--collect-stream`
  sets overlap, so there is no moment with nothing in flight: the workers of a
  streamed run are not replaced and a block lost with a killed worker stays out of
  the pool for the session.
- **Recalibration**: the actor LR, entropy schedule and clip values are NOT carried
  over from v3. Choice-only minibatches raise the per-step entropy and clip-fraction
  baselines by about 1.3x, and the new architecture has a different gradient scale,
  so these are set by short calibration runs before a long run.

### 6.4 Telemetry changes

Report rows drop the guesser, public-estimator, privileged/public calibration and
KL-teacher fields. They add `grad_norm_actor`, `grad_norm_critic` and `lr_scale`;
ticks add the same plus `clip_frac`. `approx_kl` is mean((r - 1) - log r) over the
sampled actions, which is never negative. Under `--pipeline-collect` both gauges
start each update one update away from the behaviour policy, so they read well
above the update's own step: at iteration 2000 of the calibration run the window
means were kl 0.029 / clip 0.15, while the same weights updated on fresh on-policy
games reached kl 0.013 / clip 0.08 by the fourth epoch. `deckout_frac` and `turns_per_game` cover
full games only (scenario games start mid-game); `dec_per_game` averages recorded
decisions over full games, where a mirror game records both seats and a pool game
one. The checkpoint payload is `format: 2`:
`models` and `frozen` hold `actor` and `critic`, `optim` holds `actor` and `critic`,
and `config` holds the architecture keys (`d_model`, `tf_layers`, `tf_heads`,
`ctx_dim`, `critic_hidden`, `text_change_mode`, `critic_deckout_aux`), `seed` and
`layout_id`.

### 6.5 Test gates

- `tests/test_obs_aliasing.py`: pairs of states differing in one decision-relevant
  fact are told apart through the field meant to carry it; facts a seat cannot know
  leave its observation unchanged.
- `tests/test_index_map.py`: over random self-play, every legal slot action resolves
  to an occupied token showing the right card (or the right name index).
- `tests/test_gradient_gate.py`: at initialisation, for 0, 1 and 2 transformer
  layers, each slot logit is more sensitive to its own card's token than to any
  competing candidate's.
- `tests/test_fastenc_equivalence.py`: the C row encoder matches the Python path,
  row by row and on whole observations.

### 6.6 Throughput gate

End-to-end iterations per hour on the training PC (Linux, 16 collector workers, pipelined
collection, RTX 3060 12 GB), real `deploy/train.args` regime, fresh nets, league
pre-filled with 8 frozen past-selves so the full opponent mix (self, past-selves
on CPU, heuristic ladder, scenarios) is live from iteration 1. 40 iterations,
first 10 discarded, 29 timed. v4 rows use d=128, 4 heads, ctx 512 (the default
until the depth/width table below moved it to 3 layers, ctx 256).

| rung | it/h | s/iter | update s/iter | trainer waits on collect | worker gap/play (s) |
|---|---|---|---|---|---|
| 0: v3 (`main`), infer server | 1776 | 2.03 | - | 0.21 | 0.85 / 1.12 |
| 0: v3, no server | 1704 | 2.11 | - | 0.28 | 0.66 / 1.44 |
| 1: v4, 0 layers | 2353 | 1.53 | 0.91 | 0.47 | 0.53 / 1.10 |
| 2: v4, 1 layer | 1422 | 2.53 | 1.96 | 0.28 | 1.04 / 1.49 |
| 3: v4, 2 layers | 1082 | 3.33 | 2.88 | 0.20 | 1.69 / 1.69 |
| 3: v4, 2 layers, `--compile` | 1348 | 2.67 | 2.09 | 0.25 | 1.65 / 1.57 |
| 4: v4 pre-run, 2 layers | 1558 | 2.31 | 1.75 | 0.31 | 0.92 / 1.41 |
| 4: v4 pre-run, 2 layers, `--compile` | 1631 | 2.21 | 1.49 | 0.21 | - |

v4 rows use the inference server. Rung 4 is after the pre-run changes (2026-12-04):
length-bucketed minibatches, the consistency pairs folded into the critic
minibatch's forward, one `cand_head` pass, the 20-slot name map with its
cross-attention, and interchangeable choices offered once (forced-decision share
0.27 -> 0.32, so slightly fewer actor rows per game). The compiled rung's worker
gap includes the one-off compile pause, so it is not comparable. Reading it:

- Collection is not the bottleneck at any v4 depth: worker play time per task stays
  at 1.1-1.7 s while worker gap (idle, waiting for the next iteration) grows with
  depth, and at 2 layers the trainer waits on collection for 20% of wall time. The
  cost of depth is the PPO update on the GPU (4 actor epochs over ~3.8k choice
  rows, 1 critic epoch over ~5.2k rows, 96 tokens each). Frozen past-selves on CPU
  are therefore not the constraint; serving them on the GPU would not move this.
- At 0 layers v4 is faster than v3; each transformer layer then adds ~1 s of
  update per iteration in eager mode.
- `--compile` (inductor, dynamic batch dimension) takes ~40 s to compile once, then
  cuts the update ~30%. It needs Triton (bundled with Linux PyTorch wheels).
- Length buckets cut the update by 29% compiled and 39% eager; compile now adds
  only 5% on top, since much of what it fused was padding work. The update is
  1.5 s of a 2.2 s iteration, so the remaining levers are fewer `ppo_epochs`, a
  larger `minibatch`, or a smaller `ctx_dim`.

**Depth vs. context width** (rung 4 code, `--compile`, same protocol). The
post-pooling context MLP holds most of the parameters: its input is 2 x 9 zones x
d + d + globals (~2.5k wide), so its first layer scales with `ctx_dim`.

| layers | ctx_dim | actor params (transformer / ctx MLP) | it/h | update s/iter |
|---|---|---|---|---|
| 2 | 512 | 3.88M (0.40M / 2.36M) | 1631 | 1.49 |
| 2 | 256 | 2.13M (0.40M / 0.92M) | 1959 | 1.27 |
| 3 | 256 | 2.33M (0.59M / 0.92M) | 1647 | 1.68 |
| 3 | 384 | 3.14M (0.59M / 1.57M) | 1534 | 1.79 |
| 4 | 256 | 2.53M (0.79M / 0.92M) | 1301 | 2.24 |

Halving `ctx_dim` buys back about one transformer layer: 3 layers at 256 run at
the speed of 2 layers at 512. Each layer costs ~0.4 s of update; `ctx_dim` 512 ->
256 saves ~0.2 s. Throughput does not say which learns better; that needs a
training comparison.

**Pre-run batch B** (3 layers, ctx 256, `--compile`, same protocol): one fused
token head, QK-norm, AdamW, critic library tokens, and IID minibatches split into
per-width micro-batches. 1300 it/h, 2.08 s update per iteration, at 5868 rows per
iteration against 5048 for the 3 x 256 row above: about 7% more update time per
row. On one captured 7.9k-row batch, micro-batches took 1.84 s per update against
2.87 s for the same minibatches at full width, so the split keeps most of the
trimming gain; folding micros under a third of the minibatch instead of an eighth
changed nothing (1.86 s). A shared per-zone bottleneck before the context MLP
(Linear 2d -> 32 per zone; actor 2.00M -> 1.49M parameters) was not faster (1168
it/h) and is not in the code; whether it learns as well is untested.

The first run of this batch also exposed a transport race that predates v4: the
games of one worker chunk share a pooled shared-memory block, and
`RolloutBuffer.release` returned its id once per game, so `recycle` queued it
twice and two workers wrote into one block at once. Corrupt rows (zero occupancy,
zeroed index map, garbage masks) reached the update, and one indexed past its
token width. Block ids are now returned once each.

Profiling the update on a captured batch found three costs that shape the code:

- `name_vectors` is a one-hot through the name `Linear`, not a row gather. The
  gather's backward scatters B x 64 rows into the 20-row table with contended
  atomics: 37 ms per 1024-row minibatch, 18% of the update.
- The relational attention bias never takes its `(B, H, L, L)` form. Each relation
  is a product of the link-id one-hots on its two ends (`stk_id` . `tgt_by`,
  `blocks` . `atk_id`), so it is carried as 32 extra query / key dimensions
  (the query side scaled per head by `rel`), values padded to the same width and
  the output sliced back, with SDPA's `scale` pinned to the 32-wide head's. The
  result equals the dense bias (`test_relational_bias_matches_the_dense_form`);
  the dense tensor and its gradient were about a quarter of the update's GPU time
  for a relation present on a tenth of the rows.
- Pipelined collection submits one task per game, full games first. In chunks of
  two games per worker an iteration waited for its slowest chunk while the other
  workers idled. On 4.5-minute fresh-net runs of the launch regime (medians over
  iterations 12 on): 2.49 s per iteration with a 1.91 s update before, 2.37 s /
  1.85 s with per-game tasks, 2.17 s / 1.64 s with the factored bias as well.
- Inductor's matmul shape padding guards on batch-size thresholds (129, 513);
  minibatch sizes vary every iteration and each crossing recompiled (~20 s), so
  `shape_padding` is off when compiling.

The value pass after collection runs in 2048-row chunks under bf16, in token-length
order at each chunk's width: at 8192 full-width rows one FFN activation of the
transformer critic is ~1.5 GiB and ran the 12 GB card out of memory.

Rung 0 needed a bench-only patch on `main`: fresh v3 nets hit a game state where
the actor emits NaN probabilities (deterministic per seed, with or without the
inference server). The production v3 lineage always resumed from trained weights
and never met it; v4 does not share that code.

---

## Appendix — Known code-level traps

Surfaced during the audit behind this document; recorded so they are not rediscovered.

- **`FishAEC` defaults `max_decisions=4000`; `Config` uses 2000.** Every training path passes the
  cfg value explicitly, so this only bites a direct `FishAEC()` construction.
- **`ent_reheat_peak` defaults to exactly `ent_start`** (both 0.02), so a re-heat replays the full
  original range. Probably intentional, previously undocumented.
