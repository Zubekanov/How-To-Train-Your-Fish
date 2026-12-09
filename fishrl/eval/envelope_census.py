"""Census of bot games for the scenario envelope (train/scenarios/envelope.py).

python -m fishrl.eval.envelope_census --games 3000 --workers 20

Plays each --learner bot in seat p1 against each --scripted bot in seat p2 and, at
the active player's first main-phase priority of every turn (empty stack, before the
land drop), records both seats. Prints the tables the sampler draws from: per turn
bucket and seat, life, lands, non-Island lands, hand size and fish; per bucket,
library and graveyard size and how often a Day's Undoing sits in exile; and the
graveyard's card mix at the end of the game. Bands are the 10th to 90th percentile.
"""
import argparse
import itertools
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from fishrl.forgetful_fish import engine
from fishrl.forgetful_fish.cards import load_decklist
from fishrl.train.scenarios.envelope import BUCKET_TURNS, LIFE_LEVELS, NONISLAND_MAX

_COLS = ("turn", "active_is_p1", "lib", "gy", "exile",
         "a_life", "a_lands", "a_isl", "a_hand", "a_fish",
         "o_life", "o_lands", "o_isl", "o_hand", "o_fish")
_COL = {c: i for i, c in enumerate(_COLS)}
_rows, _seen, _game = [], set(), [None]     # this process's buffers


def _seat(g, seat):
    lands = islands = fish = 0
    for iid in g.players[seat].battlefield:
        o = g.objects[iid]
        kind = o.type_line or ""
        if "Land" in kind:
            lands += 1
            islands += "Island" in kind
        elif engine._is_creature(o):
            fish += 1
    return [g.players[seat].life, lands, islands, len(g.players[seat].hand), fish]


def _watch(mod, patched):
    """Record through the bot module's take_priority until `_play` restores it."""
    if mod in patched:
        return
    inner = patched[mod] = mod.take_priority

    def take_priority(g, player, *args, **kwargs):
        if (g is _game[0] and g.current_step == "main1" and not g.stack
                and g.active_player == player and g.turn_number not in _seen):
            _seen.add(g.turn_number)
            _rows.append([g.turn_number, player == "p1", len(g.library), len(g.graveyard),
                          len(g.exile)] + _seat(g, player) + _seat(g, engine._OTHER[player]))
        return inner(g, player, *args, **kwargs)

    mod.take_priority = take_priority


def _play(job):
    """-> (census rows, graveyard card counts at the end of each game) for one job."""
    learner, scripted, seeds = job
    limit = sys.getrecursionlimit()
    sys.setrecursionlimit(max(limit, 50_000))       # the engine plays on inside a bot's call
    deck = load_decklist()
    _rows.clear()
    graveyard, patched = {}, {}
    try:
        for seed in seeds:
            g = engine.new_multiplayer_game(deck, p1_name="p1", p2_name="p2", seed=seed)
            for seat, bot in (("p1", learner), ("p2", scripted)):
                g.players[seat].is_ai = True
                g.players[seat].ai_profile = bot
                _watch(engine._ai_mod(g, seat), patched)
            _game[0] = g
            _seen.clear()
            while g.result["status"] == "ongoing":
                pending = g.pending
                if pending.type == "priority":
                    engine._ai_mod(g, pending.player).take_priority(g, pending.player)
                else:
                    engine._resolve_ai_pending(g)
            for iid in g.graveyard:
                name = g.objects[iid].name
                graveyard[name] = graveyard.get(name, 0) + 1
    finally:
        for mod, inner in patched.items():
            mod.take_priority = inner
        _game[0] = None
        sys.setrecursionlimit(limit)
    return np.array(_rows, dtype=np.int16).reshape(-1, len(_COLS)), graveyard


def _band(x):
    return int(np.percentile(x, 10)), int(np.percentile(x, 90))


def _probs(x, values):
    return tuple(round(float(np.mean(x == v)), 3) for v in values)


def tables(rows) -> dict:
    """The ENVELOPE dict from census rows."""
    p1_active = rows[:, _COL["active_is_p1"]] == 1
    seat = {}
    for field in ("life", "lands", "isl", "hand", "fish"):
        active, other = rows[:, _COL["a_" + field]], rows[:, _COL["o_" + field]]
        seat["p1", field] = np.where(p1_active, active, other)
        seat["p2", field] = np.where(p1_active, other, active)
    turn, lib = rows[:, _COL["turn"]], rows[:, _COL["lib"]]
    out = {}
    for bucket, span in BUCKET_TURNS.items():
        m = (lib <= 12) if span is None else ((turn >= span[0]) & (turn <= span[1]))
        entry = dict(turn=span or _band(turn[m]), lib=_band(lib[m]),
                     gy=_band(rows[m, _COL["gy"]]),
                     undoing=round(float(np.mean(rows[m, _COL["exile"]] > 0)), 3))
        for s in ("p1", "p2"):
            nonisl = np.minimum(seat[s, "lands"][m] - seat[s, "isl"][m], NONISLAND_MAX)
            entry[s] = dict(life=_probs(seat[s, "life"][m], LIFE_LEVELS),
                            lands=_band(seat[s, "lands"][m]),
                            nonisl=_probs(nonisl, range(NONISLAND_MAX + 1)),
                            hand=_band(seat[s, "hand"][m]),
                            fish=_probs(np.minimum(seat[s, "fish"][m], 2), (0, 1, 2)))
        out[bucket] = entry
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--learner", nargs="+", choices=engine._HEURISTIC_PROFILES,
                    default=["heuristic_1_3", "heuristic_1_4"], help="bots played in seat p1")
    ap.add_argument("--scripted", nargs="+", choices=engine._HEURISTIC_PROFILES,
                    default=["heuristic_1_4"], help="bots played in seat p2")
    ap.add_argument("--games", type=int, default=3000, help="games per pairing")
    ap.add_argument("--seed", type=int, default=6_500_000)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()

    seeds = list(range(args.seed, args.seed + args.games))
    jobs = [(a, b, seeds[k:k + 100]) for a, b in itertools.product(args.learner, args.scripted)
            for k in range(0, args.games, 100)]
    rows, graveyard = [], {}
    with ProcessPoolExecutor(args.workers) as pool:
        for r, gy in pool.map(_play, jobs):
            rows.append(r)
            for name, n in gy.items():
                graveyard[name] = graveyard.get(name, 0) + n
    rows = np.concatenate(rows)
    games = args.games * len(args.learner) * len(args.scripted)
    print(f"# {games} games, {len(rows)} turns: p1 {args.learner} against p2 {args.scripted}, "
          f"seeds {args.seed} to {args.seed + args.games - 1}")
    print("ENVELOPE = {")
    for bucket, e in tables(rows).items():
        print(f'    "{bucket}": dict(turn={e["turn"]}, lib={e["lib"]}, gy={e["gy"]}, undoing={e["undoing"]},')
        for s in ("p1", "p2"):
            body = ", ".join(f"{k}={v}" for k, v in e[s].items())
            print(f"        {s}=dict({body}){'),' if s == 'p2' else ','}")
    print("}")
    mix = sorted(graveyard.items(), key=lambda kv: -kv[1])
    print("GY_MIX = {" + ", ".join(f"{name!r}: {n / games:.2f}" for name, n in mix) + "}")


if __name__ == "__main__":
    main()
