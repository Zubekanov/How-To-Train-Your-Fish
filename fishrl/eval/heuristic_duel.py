"""Paired engine-heuristic matches. Each seed is played in both seats.

python -m fishrl.eval.heuristic_duel --candidate heuristic_1_4 --opponent heuristic_1_3 \
    --pairs 5000 --workers 16

Reports the candidate's win rate with a paired 95% margin, how games ended, play/draw
splits and each side's decision time. The engine plays the game recursively inside
AI calls, so decision time excludes engine calls on the match's own game; work on a
cloned game (v1.3's rollouts) counts as the bot's.
"""
import argparse
import importlib
import inspect
import json
import pkgutil
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
from math import sqrt
from statistics import stdev

from fishrl import forgetful_fish
from fishrl.forgetful_fish import engine
from fishrl.forgetful_fish.cards import load_decklist

_AI_ENTRIES = ("take_priority", "resolve_pending", "choose_attackers", "choose_blocks",
               "choose_discards", "choose_trigger_target")
_ENGINE_QUERIES = {"get", "controls_basic_type", "_ai_mod"}

_seconds = defaultdict(float)   # seat or "engine" -> exclusive seconds this game
_frames = []                    # [label, start, seconds spent in nested frames]
_match = [None]                 # the GameState being timed


@lru_cache(maxsize=1)
def _deck():
    return load_decklist()


def _seat_of(name, args):
    if name == "resolve_pending":
        return args[0].pending.player if args[0].pending else "engine"
    if name == "choose_trigger_target":
        return args[1].controller
    return args[1]


def _timed(name, fn, label=None):
    def call(*args, **kw):
        if not args or args[0] is not _match[0]:
            return fn(*args, **kw)
        _frames.append([label or _seat_of(name, args), time.perf_counter(), 0.0])
        try:
            return fn(*args, **kw)
        finally:
            who, start, nested = _frames.pop()
            spent = time.perf_counter() - start
            _seconds[who] += spent - nested
            if _frames:
                _frames[-1][2] += spent
    call.__wrapped__ = fn
    return call


@lru_cache(maxsize=1)
def _instrument():
    for info in pkgutil.iter_modules(forgetful_fish.__path__):
        if info.name == "ai" or info.name.startswith("ai_v"):
            mod = importlib.import_module(f"fishrl.forgetful_fish.{info.name}")
            for name in _AI_ENTRIES:
                fn = getattr(mod, name, None)
                if fn is not None and not hasattr(fn, "__wrapped__"):
                    setattr(mod, name, _timed(name, fn))
    for name, fn in list(vars(engine).items()):
        if (inspect.isfunction(fn) and fn.__module__ == engine.__name__
                and name not in _ENGINE_QUERIES and not hasattr(fn, "__wrapped__")):
            setattr(engine, name, _timed(name, fn, "engine"))


def _game(seed, seat, candidate, opponent, islands):
    _instrument()
    _seconds.clear()
    game = engine.new_multiplayer_game(_deck(), p1_name="p1", p2_name="p2", seed=seed)
    if islands:
        # Conventional combat diagnostic, with a conserved 80-card pool.
        for pid in game.players:
            slot = next(s for s in game.library if game.objects[s.instance_id].name == "Island")
            game.library.remove(slot)
            game.players[pid].battlefield.append(slot.instance_id)
            game.objects[slot.instance_id].controller = pid
    for pid, player in game.players.items():
        player.is_ai = True
        player.ai_profile = candidate if pid == seat else opponent
    _match[0] = game
    try:
        while game.result["status"] == "ongoing":
            pending = game.pending
            if pending is None:
                raise RuntimeError(f"No pending decision at seed {seed}, candidate {seat}")
            if pending.type == "priority":
                engine._ai_mod(game, pending.player).take_priority(game, pending.player)
            else:
                engine._resolve_ai_pending(game)
            if game.pending is pending and game.result["status"] == "ongoing":
                raise RuntimeError(f"Stalled at {pending.type}, seed {seed}, candidate {seat}")
    finally:
        _match[0] = None
    winner = game.result["winner"]
    if winner not in game.players:
        raise RuntimeError(f"Unscored result at seed {seed}: {game.result}")
    other = engine._OTHER[seat]
    return {"seed": seed, "won": winner == seat, "first": game.first_player == seat,
            "life_total": game.result["reason"].startswith("life total"),
            "turns": game.turn_number, "candidate_s": _seconds[seat],
            "opponent_s": _seconds[other], "engine_s": _seconds["engine"]}


def _pair(seed, candidate, opponent, islands):
    # The engine can enter another priority decision before returning from the
    # previous one. Use the same recursion allowance as eval.critic_watch.
    sys.setrecursionlimit(50_000)
    return [_game(seed, seat, candidate, opponent, islands) for seat in ("p1", "p2")]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=100000)
    parser.add_argument("--pairs", type=int, default=100)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--opponent", choices=engine._HEURISTIC_PROFILES, default="heuristic_1_3")
    parser.add_argument("--candidate", choices=engine._HEURISTIC_PROFILES, default="heuristic_1_4")
    parser.add_argument("--islands", action="store_true", help="start both seats with a basic Island")
    parser.add_argument("--out", help="write every game's record here as JSON")
    args = parser.parse_args()
    if min(args.pairs, args.workers) < 1:
        parser.error("--pairs and --workers must be positive")
    play = partial(_pair, candidate=args.candidate, opponent=args.opponent, islands=args.islands)
    games, scores = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for pair in pool.map(play, range(args.seed, args.seed + args.pairs), chunksize=8):
            games += pair
            scores.append(sum(g["won"] for g in pair) / 2)
    n = len(games)
    wins = sum(g["won"] for g in games)
    print(f"{args.candidate} against {args.opponent} wins {wins}/{n} ({wins / n:.2%})")
    if len(scores) > 1:
        print(f"Paired 95% margin: {1.96 * stdev(scores) / sqrt(len(scores)):.2%}")
    ends = Counter((g["won"], g["life_total"]) for g in games)
    print(f"Wins on life/library: {ends[True, True]}/{ends[True, False]}; "
          f"losses on life/library: {ends[False, True]}/{ends[False, False]}")
    play_draw = Counter((g["first"], g["won"]) for g in games)
    for first, label in [(True, "Play"), (False, "Draw")]:
        print(f"{label}: {play_draw[first, True]} wins, {play_draw[first, False]} losses")
    outcomes = Counter(int(2 * s) for s in scores)
    print(f"Seed pairs: {outcomes[2]} sweeps, {outcomes[1]} splits, {outcomes[0]} losses")
    print(f"Mean turns: {sum(g['turns'] for g in games) / n:.1f}")
    ms = {k: 1000 * sum(g[k] for g in games) / n for k in ("candidate_s", "opponent_s", "engine_s")}
    print(f"Decision ms per game: candidate {ms['candidate_s']:.1f}, opponent "
          f"{ms['opponent_s']:.1f}, engine {ms['engine_s']:.1f}")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(games, f)


if __name__ == "__main__":
    main()
