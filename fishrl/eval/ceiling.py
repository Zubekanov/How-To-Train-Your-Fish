"""Ceiling study: a clairvoyant search player against each heuristic bot (GOAL.md 5.1).

python -m fishrl.eval.ceiling --pairs 1000 --workers 16 --out ceiling.jsonl

The searcher plays one seat of an ordinary game against a bot. It sees everything:
the bot's hand, the library order, and the engine's random state, so a cloned game
replays the future exactly (the bots are deterministic functions of the game state,
and every shuffle draws from the game's own seeded generator). Each game is therefore
a single-agent planning problem, and a winning line found in a clone is a win in
the real game.

At each of its decisions the searcher clones the game once per legal action (a whole
compound decision, such as a scry or a block assignment, counts as one action), lets
the bot answer inside the clone, and rolls the rest of the game out with each
heuristic of the portfolio playing its seat. The first (action, heuristic) pair
that wins is played: the action is taken in the real game and the heuristic then
plays the seat to the end. When nothing wins, the action with the best score is
taken and the search repeats at the next decision. A loss scores half the fitted
value model's estimate (ai_v1_3._position_score) at a horizon a few turns ahead,
so the search moves towards positions that are closer to winning.

What a result means. The searcher has more information than any legal player, but its
play is bounded: before it commits, it acts through the learner's own action
interface (the env's priority windows and masks, so the register in DESIGN.md 6.1
applies); after it commits, a heuristic acts at engine level. A win it finds is
real; a loss it records is only a loss for this search, not a proof that no line
wins. So a win rate well above 95% shows no sign that the target is out of reach
against that bot, and a shortfall gives seeds to re-search with a deeper, wider
search (``--seeds-from``, ``--depth 2``) and then to review by hand.

Limits of the study, reported in every record so none hides in an average:
  * continuations come from the heuristic portfolio; a win that needs play none of
    them makes beyond the search depth is missed;
  * a decision with more than --compound-cap complete choices (compound decisions,
    and casts whose target and payment steps multiply) is sampled (``capped``
    counts these);
  * a per-game rollout budget; a game that exhausts it commits to its best line so
    far (``budget_exhausted``);
  * a committed win that the real game does not reproduce is counted
    (``diverged``); it means a clone did not replay the future exactly.

Each game appends one JSON line to --out as it finishes, so a long study can be
stopped and resumed (--resume skips the (bot, seed, seat) games already there).
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import random
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from math import sqrt
from statistics import stdev

import numpy as np

from fishrl.env.apply import apply_atomic
from fishrl.env.driver import STOPS_MODES, abort_stranded_payment, pass_idle_priority
from fishrl.forgetful_fish import engine as E
from fishrl.forgetful_fish.cards import load_decklist
from fishrl.spaces import action_space as A
from fishrl.spaces.compound import COMPOUND_TYPES, CompoundBuilder
from fishrl.spaces.masking import atomic_mask

BOTS = E._HEURISTIC_PROFILES
# Strongest first: the search stops at the first winning continuation.
PORTFOLIO = ("heuristic_1_4", "heuristic_1_3_1", "heuristic_1_3", "heuristic_1_3_2",
             "heuristic_1_2", "heuristic_1_1", "heuristic")
SEED_BAND = 900_000_000     # the ceiling study's own seeds: never train or eval on them
TURN_CAP = 200              # a rollout past this turn scores as a loss (none should reach it)

_DECK = None


def _deck():
    global _DECK
    if _DECK is None:
        _DECK = load_decklist()
    return _DECK


def _clone(obj):
    return pickle.loads(pickle.dumps(obj, pickle.HIGHEST_PROTOCOL))


# ── the game: one env-controlled seat against a bot ─────────────────────────

class Duel:
    """A game in which `seat` is driven through the learner's action interface (the
    same windows, masks and compound builders as FishAEC and HeuristicMatch) and the
    other seat is the engine heuristic `bot`. Picklable, so a clone replays exactly.

    `max_decisions` counts both seats' decisions, as in FishAEC; only the searcher's
    are counted here, so it gets half."""

    def __init__(self, seed: int, seat: str, bot: str, max_decisions: int = 4000,
                 text_change_mode: str = "guided"):
        if bot not in BOTS:
            raise ValueError(f"unknown bot {bot!r}; have {BOTS}")
        self.seed, self.seat, self.bot = seed, seat, bot
        self.other = E._OTHER[seat]
        self.max_decisions = max_decisions
        self.text_change_mode = text_change_mode
        g = E.new_multiplayer_game(_deck(), p1_name="p1", p2_name="p2", seed=seed)
        E.set_player_stops(g, seat, STOPS_MODES["default"])
        g.players[self.other].is_ai = True
        g.players[self.other].ai_profile = bot
        self.g = g
        self.builder: CompoundBuilder | None = None
        self._mask = None
        self.decisions = 0
        self._sync()

    @property
    def over(self) -> bool:
        return self.g.result.get("status") != "ongoing"

    @property
    def truncated(self) -> bool:
        return not self.over and self.decisions >= self.max_decisions // 2

    @property
    def done(self) -> bool:
        return self.over or self.truncated

    @property
    def won(self) -> bool:
        return self.g.result.get("winner") == self.seat

    def mask(self) -> np.ndarray:
        if self.builder is not None:
            return self.builder.mask()
        if self._mask is not None:
            return self._mask
        return atomic_mask(self.g, self.seat, self.text_change_mode)

    def step(self, action: int) -> None:
        g = self.g
        if self.builder is not None:
            if self.builder.feed(g, int(action)):
                self.builder = None
                self.decisions += 1
        else:
            if not apply_atomic(g, self.seat, int(action)):
                raise AssertionError(f"illegal action {A.decode(int(action))} "
                                     f"for {g.pending.type} (seed {self.seed})")
            self.decisions += 1
        self._sync()

    def _sync(self) -> None:
        """Run the bot's decisions, then stop at the searcher's next real decision:
        build a compound builder, abort a stranded payment and pass idle grants as
        the env does."""
        g = self.g
        self._mask = None
        while not self.over:
            pend = g.pending
            if pend is None:
                raise RuntimeError(f"no pending decision (seed {self.seed})")
            if pend.player != self.seat:
                if pend.type == "priority":
                    E._ai_mod(g, pend.player).take_priority(g, pend.player)
                else:
                    E._resolve_ai_pending(g)
                if g.pending is pend and not self.over:
                    raise RuntimeError(f"bot stalled at {pend.type} (seed {self.seed})")
                continue
            if pend.type in COMPOUND_TYPES:
                if self.builder is None:
                    self.builder = CompoundBuilder(g, self.seat, pend.type, pend.context or {})
                if int(self.builder.mask().sum()) == 0:
                    self.builder.autofinalize(g)
                    self.builder = None
                    continue
                return
            self.builder = None
            if abort_stranded_payment(g, self.text_change_mode):
                continue
            if pend.type == "priority":
                self._mask = pass_idle_priority(g, self.text_change_mode)
                if self._mask is None:
                    continue
            return


# ── heuristic continuations ─────────────────────────────────────────────────

class _Cap(Exception):
    """A continuation ran past TURN_CAP."""


_AI_MODULES = ("ai", "ai_v1_1", "ai_v1_2", "ai_v1_3", "ai_v1_3_1", "ai_v1_3_2", "ai_v1_4")


def _modules():
    import importlib
    return [importlib.import_module(f"fishrl.forgetful_fish.{m}") for m in _AI_MODULES]


def _handlers(mod) -> set:
    table = getattr(mod, "_PENDING_HANDLERS", None) or getattr(mod, "_STD_HANDLERS", None)
    if table is None:
        raise RuntimeError(f"{mod.__name__} has no pending-handler table")
    return set(table)


_HANDOVER = None


def handover_types() -> set:
    """Pending types every heuristic can pick up when handed a seat mid-game: priority
    plus the decisions in every bot's handler table. A seat waiting on anything else
    (a target, a payment, a combat declaration made through the env) cannot be handed
    over, so the search treats those steps as part of the action that led to them."""
    global _HANDOVER
    if _HANDOVER is None:
        _HANDOVER = {"priority"} | set.intersection(*(_handlers(m) for m in _modules()))
    return _HANDOVER


class _Probe:
    """While a continuation runs, every bot module's take_priority and resolve_pending
    are wrapped in place (a proxy object would break v1.4's identity check on
    E._ai_mod). For the probed game only, the wrappers (a) give each seat its own
    per-turn action budget, as each bot has when it plays the learner alone (the bots
    otherwise share one `g._ai_actions` when both seats are AI), (b) take the
    value-model snapshot at the horizon, and (c) stop a game that passes TURN_CAP."""

    def __init__(self, g, seat: str, horizon_turn: int | None):
        self.g, self.seat, self.horizon_turn = g, seat, horizon_turn
        self.value = None
        self.budgets = {pid: None for pid in g.players}
        bud = getattr(g, "_ai_actions", None)
        if bud is not None:
            self.budgets[E._OTHER[seat]] = bud   # the bot's budget so far this turn
        self._saved = []

    def check(self, g):
        if self.horizon_turn is not None and self.value is None \
                and g.turn_number >= self.horizon_turn:
            from fishrl.forgetful_fish import ai_v1_3
            self.value = ai_v1_3._position_score(g, self.seat)
        if g.turn_number > TURN_CAP:
            raise _Cap()

    def budget_for(self, g, pid):
        bud = self.budgets.get(pid)
        if bud is None or bud[0] != g.turn_number:
            bud = self.budgets[pid] = [g.turn_number, 0]
        g._ai_actions = bud

    def __enter__(self):
        probe = self
        for mod in _modules():
            tp, rp = mod.take_priority, mod.resolve_pending
            self._saved.append((mod, tp, rp))

            def take_priority(g, player, _fn=tp):
                if g is probe.g:
                    probe.check(g)
                    probe.budget_for(g, player)
                return _fn(g, player)

            def resolve_pending(g, _fn=rp):
                if g is probe.g:
                    probe.check(g)
                return _fn(g)

            mod.take_priority, mod.resolve_pending = take_priority, resolve_pending
        return self

    def __exit__(self, *exc):
        for mod, tp, rp in reversed(self._saved):
            mod.take_priority, mod.resolve_pending = tp, rp
        self._saved.clear()
        return False


def _continue(duel: Duel, profile: str, horizon_turns: int | None = None):
    """Hand the searcher's seat of `duel` (consumed) to heuristic `profile` and play
    to the end. Returns (won, value at the horizon or None, final turn)."""
    g = duel.g
    if duel.over:
        return duel.won, None, g.turn_number
    if duel.truncated:
        return False, None, g.turn_number
    if g.pending.type not in handover_types():
        raise RuntimeError(f"cannot hand over at a {g.pending.type} decision")
    g.players[duel.seat].is_ai = True
    g.players[duel.seat].ai_profile = profile
    probe = _Probe(g, duel.seat,
                   None if horizon_turns is None else g.turn_number + horizon_turns)
    try:
        with probe:
            while g.result.get("status") == "ongoing":
                pend = g.pending
                if pend is None:
                    raise RuntimeError(f"no pending decision in a continuation "
                                       f"(seed {duel.seed})")
                if pend.type == "priority":
                    E._ai_mod(g, pend.player).take_priority(g, pend.player)
                else:
                    E._resolve_ai_pending(g)
                if g.pending is pend and g.result.get("status") == "ongoing":
                    raise RuntimeError(f"continuation stalled at {pend.type} "
                                       f"(seed {duel.seed})")
    except _Cap:
        return False, probe.value, g.turn_number
    return g.result.get("winner") == duel.seat, probe.value, g.turn_number


# ── search ──────────────────────────────────────────────────────────────────

class _Budget(Exception):
    """The game's rollout budget is spent."""


class _Ctx:
    def __init__(self, cfg, rng):
        self.cfg, self.rng = cfg, rng
        self.rollouts = 0
        self.rollout_errors = 0
        self.capped = 0
        self.best = None          # (score, line, profile) of the search in progress


def _ready(duel: Duel) -> bool:
    return duel.done or duel.g.pending.type in handover_types()


def _expand(duel: Duel, ctx: _Ctx) -> list:
    """The searcher's choices at this decision: [(sub-action sequence, child duel)].
    A child is the state after the searcher's own next decision is complete and the
    bot has answered: one per legal atomic action, one per complete canonical
    completion of a compound decision, and the steps a cast leads into (its target,
    its payment) are part of the same choice. Beyond --compound-cap choices the rest
    are left out at random (`capped` counts the decisions where that happened)."""
    start = duel.decisions
    cap = ctx.cfg["compound_cap"]
    out, stack, nodes = [], [([], duel)], 0
    while stack:
        seq, node = stack.pop()
        acts = [int(a) for a in np.flatnonzero(node.mask())]
        ctx.rng.shuffle(acts)
        for a in acts:
            if len(out) >= cap or nodes >= 8 * cap:
                ctx.capped += 1
                return out
            nodes += 1
            c = _clone(node)
            c.step(a)
            if c.decisions > start and _ready(c):
                out.append((seq + [a], c))
            else:
                stack.append((seq + [a], c))
    return out


def _score(won: bool, value) -> float:
    return 1.0 if won else 0.5 * (value or 0.0)


def _search(duel: Duel, depth: int, ctx: _Ctx, root: bool = True):
    """Best (score, line, profile) from this decision. `line` is the list of
    sub-action sequences to play, one per searcher decision; `profile` is the
    heuristic that wins from the end of the line (score 1.0), else the best scorer."""
    best = (-1.0, None, None)
    for seq, child in _expand(duel, ctx):
        if child.done:
            cand = (1.0 if child.won else 0.0, [seq], None)
        elif depth > 1:
            s, line, prof = _search(child, depth - 1, ctx, root=False)
            cand = (s, [seq] + (line or []), prof)
        else:
            cand = (-1.0, [seq], None)
            for prof in ctx.cfg["portfolio"]:
                if ctx.rollouts >= ctx.cfg["budget"]:
                    raise _Budget()
                ctx.rollouts += 1
                try:
                    won, value, _ = _continue(_clone(child), prof, ctx.cfg["horizon"])
                except Exception:                        # noqa: BLE001 - counted, reported
                    ctx.rollout_errors += 1
                    continue
                s = _score(won, value)
                if s > cand[0]:
                    cand = (s, [seq], prof)
                if won:
                    break
        if cand[0] > best[0]:
            best = cand
            if root and (ctx.best is None or cand[0] > ctx.best[0]):
                ctx.best = cand
        if best[0] >= 1.0:
            break
    return best


def play(seed: int, seat: str, bot: str, cfg: dict) -> dict:
    """One clairvoyant game. Returns its record."""
    sys.setrecursionlimit(50_000)
    t0 = time.perf_counter()
    rng = random.Random(seed * 2 + (seat == "p2"))
    ctx = _Ctx(cfg, rng)
    duel = Duel(seed, seat, bot, max_decisions=cfg["max_decisions"])
    committed, predicted, exhausted, searched = None, None, False, 0

    # Clairvoyant choice of a whole-game heuristic first: the cheapest win there is.
    for prof in cfg["portfolio"]:
        ctx.rollouts += 1
        won, _, _ = _continue(_clone(duel), prof)
        if won:
            committed, predicted = prof, True
            break

    while committed is None and not duel.done:
        ctx.best = None
        searched += 1
        try:
            score, line, prof = _search(duel, cfg["depth"], ctx)
        except _Budget:
            exhausted = True
            score, line, prof = ctx.best or (0.0, None, None)
        if line is None:                                 # nothing evaluated: hand over
            committed, predicted = cfg["portfolio"][0], False
            break
        for a in line[0]:
            duel.step(a)
        if exhausted or (score >= 1.0 and len(line) == 1):
            committed = prof or cfg["portfolio"][0]
            predicted = score >= 1.0
            break

    if committed is not None and not duel.done:
        won, _, turns = _continue(duel, committed)
    else:
        won, turns = (duel.won if duel.over else False), duel.g.turn_number
    g = duel.g
    reason = g.result.get("reason") or ""
    return {
        "bot": bot, "seed": seed, "seat": seat, "won": bool(won),
        "first": g.first_player == seat, "turns": turns,
        "life_total": reason.startswith("life total"),
        "truncated": duel.truncated, "committed": committed,
        "diverged": bool(predicted and not won),
        "budget_exhausted": exhausted, "capped": ctx.capped,
        "rollouts": ctx.rollouts, "rollout_errors": ctx.rollout_errors,
        "searched_decisions": searched, "decisions": duel.decisions,
        "seconds": round(time.perf_counter() - t0, 3),
    }


# ── the study ───────────────────────────────────────────────────────────────

def _task(args):
    seed, seat, bot, cfg = args
    try:
        return play(seed, seat, bot, cfg)
    except Exception as exc:                             # noqa: BLE001 - recorded as an error
        return {"bot": bot, "seed": seed, "seat": seat, "error": repr(exc)}


def wilson(wins: int, n: int, z: float = 1.96) -> tuple:
    """Wilson score interval. The paired interval collapses to zero width when every
    pair scores the same (all wins gives [100%, 100%] from any n); the Wilson interval
    does not (40/40 gives a lower end of 91.2%). The summary quotes the lower of the
    two lower ends."""
    if n == 0:
        return float("nan"), float("nan")
    p = wins / n
    d = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return mid - half, mid + half


def summarise(records: list) -> str:
    """Per-bot report: win rate with its lower 95% bound, endings, seats, how many games
    the search had to play beyond choosing a whole-game heuristic, and every study
    limit that touched a game."""
    lines = []
    by_bot = defaultdict(list)
    for r in records:
        by_bot[r["bot"]].append(r)
    for bot in [b for b in BOTS if b in by_bot]:
        rs = by_bot[bot]
        errors = [r for r in rs if "error" in r]
        ok = [r for r in rs if "error" not in r]
        n = len(ok)
        if not n:
            lines.append(f"{bot}: no completed games, {len(errors)} errors")
            continue
        wins = sum(r["won"] for r in ok)
        pairs = defaultdict(list)
        for r in ok:
            pairs[r["seed"]].append(r["won"])
        scores = [sum(v) / len(v) for v in pairs.values()]
        margin = 1.96 * stdev(scores) / sqrt(len(scores)) if len(scores) > 1 else float("nan")
        rate = wins / n
        lo, hi = wilson(wins, n)
        lines.append(f"{bot}: {wins}/{n} ({rate:.2%}), lower 95% bound "
                     f"{min(rate - margin, lo):.2%} (paired [{rate - margin:.2%}, "
                     f"{rate + margin:.2%}], Wilson [{lo:.2%}, {hi:.2%}])")
        ends = Counter((r["won"], r["life_total"]) for r in ok)
        lines.append(f"  wins on life/library {ends[True, True]}/{ends[True, False]}; "
                     f"losses on life/library {ends[False, True]}/{ends[False, False]}")
        pd = Counter((r["first"], r["won"]) for r in ok)
        lines.append(f"  on the play {pd[True, True]}-{pd[True, False]}, "
                     f"on the draw {pd[False, True]}-{pd[False, False]}")
        lines.append(f"  committed: {dict(Counter(r['committed'] for r in ok))}; won by the "
                     f"whole-game choice alone {sum(r['searched_decisions'] == 0 for r in ok)}, "
                     f"most decisions searched {max(r['searched_decisions'] for r in ok)}")
        lines.append(f"  diverged {sum(r['diverged'] for r in ok)}, budget exhausted "
                     f"{sum(r['budget_exhausted'] for r in ok)}, capped compounds "
                     f"{sum(r['capped'] for r in ok)}, rollout errors "
                     f"{sum(r['rollout_errors'] for r in ok)}, truncated "
                     f"{sum(r['truncated'] for r in ok)}, game errors {len(errors)}")
        secs = sorted(r["seconds"] for r in ok)
        lines.append(f"  seconds per game: mean {sum(secs) / n:.1f}, "
                     f"p95 {secs[min(n - 1, int(0.95 * n))]:.1f}, max {secs[-1]:.1f}")
        lost = sorted((r["seed"], r["seat"]) for r in ok if not r["won"])
        if lost:
            shown = ", ".join(f"{s}/{p}" for s, p in lost[:20])
            lines.append(f"  lost: {shown}{' ...' if len(lost) > 20 else ''}")
    return "\n".join(lines)


def _load(path):
    out = []
    if path and os.path.exists(path):
        with open(path) as f:
            out = [json.loads(line) for line in f if line.strip()]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bots", nargs="+", choices=BOTS, default=list(BOTS))
    ap.add_argument("--pairs", type=int, default=1000,
                    help="seeds per bot, each played in both seats (GOAL.md: 1000 = 2,000 games)")
    ap.add_argument("--seed", type=int, default=SEED_BAND)
    ap.add_argument("--seeds-from", help="re-search only the games lost in this --out file")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--depth", type=int, default=1,
                    help="searcher decisions enumerated before the heuristic continuation")
    ap.add_argument("--portfolio", nargs="+", choices=BOTS, default=list(PORTFOLIO))
    ap.add_argument("--horizon", type=int, default=3,
                    help="turns ahead at which a losing continuation is scored")
    ap.add_argument("--budget", type=int, default=20000, help="rollouts per game")
    ap.add_argument("--compound-cap", type=int, default=64)
    ap.add_argument("--max-decisions", type=int, default=4000)
    ap.add_argument("--out", required=True, help="JSON lines, one per finished game")
    ap.add_argument("--resume", action="store_true", help="skip games already in --out")
    args = ap.parse_args()

    cfg = {"depth": args.depth, "portfolio": list(args.portfolio), "horizon": args.horizon,
           "budget": args.budget, "compound_cap": args.compound_cap,
           "max_decisions": args.max_decisions}
    if args.seeds_from:
        games = [(r["seed"], r["seat"], r["bot"]) for r in _load(args.seeds_from)
                 if r.get("bot") in args.bots and ("error" in r or not r["won"])]
    else:
        games = [(s, seat, bot) for bot in args.bots
                 for s in range(args.seed, args.seed + args.pairs) for seat in ("p1", "p2")]
    done = set()
    if args.resume:
        done = {(r["seed"], r["seat"], r["bot"]) for r in _load(args.out) if "error" not in r}
    todo = [(s, seat, bot, cfg) for s, seat, bot in games if (s, seat, bot) not in done]
    print(f"{len(todo)} games to play ({len(games) - len(todo)} already done); config {cfg}",
          flush=True)
    with open(args.out, "a") as f, ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(_task, t) for t in todo]
        for k, fut in enumerate(as_completed(futures), 1):
            rec = fut.result()
            rec["config"] = cfg
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if k % 50 == 0 or k == len(futures):
                print(f"{k}/{len(futures)} games", flush=True)
    wanted = {(s, seat, bot) for s, seat, bot in games}
    records = [r for r in _load(args.out) if (r["seed"], r["seat"], r["bot"]) in wanted]
    print(summarise(records))


if __name__ == "__main__":
    main()
