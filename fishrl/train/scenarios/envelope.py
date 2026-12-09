"""Envelope-calibrated state construction for the scenario curriculum.

A constructed scenario rebuilds a board borrowed from a random game. Constants
picked by hand give boards that are legal but lie in corners no real game visits,
and what a policy learns in a corner does not have to transfer. So the board is
drawn from a measured ENVELOPE: per turn bucket and per seat, distributions of
life, lands, non-Island lands, hand size and fish; per bucket, library and
graveyard sizes and how often a Day's Undoing sits in exile; plus the graveyard's
card mix. The tables are the output of fishrl.eval.envelope_census: games of v1.3
and v1.4 in the learner's seat (p1) against v1.4 in the scripted seat (p2). A
scenario is then just a handful of OVERRIDES on top of one shared sampler, and
"looks like a real game" is a property of the sampler rather than of each
scenario's author.

Construction rules the sampler enforces (each one a thing real games always do):
  * life is 20 - 4k (Dandân is the only damage source);
  * every seat that controls a fish controls >= 1 Island-typed land (else the fish
    would already have been state-sacrificed);
  * zone conservation: library = 80 - hands - battlefields - graveyard - exile.
    Nothing is deleted from the deck — the other Dandâns sit in the library;
  * the graveyard is drawn from the real cast mix (dead fish, Lapses, cantrips,
    removal), exile holds only resolved Day's Undoings;
  * lands on the active player's side are untapped at its main phase; the
    non-active side carries the taps its own turn left behind.

Reward is untouched: the scenario env still scores the natural game result.
"""
from __future__ import annotations

import numpy as np

from fishrl.forgetful_fish import engine as E
from fishrl.forgetful_fish.state import revert_text_changes
from fishrl.train.scenarios.surgery import (is_island, is_land, pool_all_zones,
                                            put_battlefield, put_exile, put_graveyard,
                                            put_hand, rebuild_library)

DANDAN = "Dandân"
UNDOING = "Day's Undoing"

# ── the envelope ─────────────────────────────────────────────────────────────
# Measured at the active player's first main-phase priority of each turn. Bands are
# the 10th to 90th percentile; life is p(20, 16, 12, 8, 4), nonisl p(0..6 non-Island
# lands), fish p(0, 1, 2), undoing the share of turns with a Day's Undoing in exile.
# Printed by: python -m fishrl.eval.envelope_census --games 3000 --workers 20
# 6000 games, 185806 turns: p1 ['heuristic_1_3', 'heuristic_1_4'] against
# p2 ['heuristic_1_4'], seeds 6500000 to 6502999
ENVELOPE = {
    "1-5": dict(turn=(3, 5), lib=(61, 64), gy=(0, 2), undoing=0.0,
        p1=dict(life=(1.0, 0.0, 0.0, 0.0, 0.0), lands=(1, 2), nonisl=(0.648, 0.335, 0.017, 0.0, 0.0, 0.0, 0.0), hand=(5, 8), fish=(0.785, 0.215, 0.0)),
        p2=dict(life=(1.0, 0.0, 0.0, 0.0, 0.0), lands=(1, 2), nonisl=(0.461, 0.52, 0.02, 0.0, 0.0, 0.0, 0.0), hand=(5, 8), fish=(0.782, 0.218, 0.0))),
    "6-10": dict(turn=(6, 10), lib=(53, 61), gy=(2, 9), undoing=0.025,
        p1=dict(life=(0.836, 0.11, 0.041, 0.011, 0.002), lands=(2, 4), nonisl=(0.411, 0.405, 0.151, 0.031, 0.002, 0.0, 0.0), hand=(4, 7), fish=(0.762, 0.212, 0.026)),
        p2=dict(life=(0.851, 0.108, 0.03, 0.009, 0.001), lands=(2, 4), nonisl=(0.345, 0.47, 0.153, 0.029, 0.002, 0.0, 0.0), hand=(4, 7), fish=(0.734, 0.24, 0.027))),
    "11-16": dict(turn=(11, 16), lib=(40, 54), gy=(5, 19), undoing=0.128,
        p1=dict(life=(0.738, 0.102, 0.07, 0.054, 0.036), lands=(4, 7), nonisl=(0.187, 0.359, 0.295, 0.127, 0.027, 0.004, 0.001), hand=(2, 7), fish=(0.79, 0.173, 0.038)),
        p2=dict(life=(0.762, 0.118, 0.056, 0.04, 0.025), lands=(4, 7), nonisl=(0.182, 0.387, 0.291, 0.111, 0.025, 0.003, 0.001), hand=(3, 7), fish=(0.757, 0.207, 0.036))),
    "17-24": dict(turn=(17, 24), lib=(24, 46), gy=(8, 31), undoing=0.297,
        p1=dict(life=(0.644, 0.14, 0.091, 0.071, 0.054), lands=(5, 10), nonisl=(0.089, 0.256, 0.338, 0.212, 0.083, 0.019, 0.004), hand=(1, 7), fish=(0.805, 0.152, 0.043)),
        p2=dict(life=(0.668, 0.153, 0.081, 0.058, 0.039), lands=(5, 9), nonisl=(0.095, 0.293, 0.337, 0.189, 0.068, 0.014, 0.004), hand=(2, 7), fish=(0.758, 0.19, 0.052))),
    "25+": dict(turn=(25, 40), lib=(7, 38), gy=(10, 42), undoing=0.536,
        p1=dict(life=(0.505, 0.167, 0.126, 0.107, 0.095), lands=(8, 13), nonisl=(0.041, 0.151, 0.28, 0.286, 0.159, 0.06, 0.022), hand=(1, 7), fish=(0.776, 0.161, 0.063)),
        p2=dict(life=(0.53, 0.186, 0.122, 0.094, 0.069), lands=(8, 13), nonisl=(0.049, 0.189, 0.307, 0.267, 0.136, 0.039, 0.013), hand=(2, 7), fish=(0.705, 0.209, 0.086))),
    "lib12": dict(turn=(29, 46), lib=(2, 12), gy=(35, 46), undoing=0.482,
        p1=dict(life=(0.434, 0.178, 0.141, 0.125, 0.121), lands=(9, 14), nonisl=(0.03, 0.123, 0.25, 0.301, 0.187, 0.076, 0.033), hand=(1, 7), fish=(0.771, 0.165, 0.063)),
        p2=dict(life=(0.461, 0.189, 0.144, 0.11, 0.097), lands=(8, 14), nonisl=(0.037, 0.154, 0.286, 0.283, 0.158, 0.064, 0.018), hand=(2, 7), fish=(0.676, 0.212, 0.112))),
}
LIFE_LEVELS = (20, 16, 12, 8, 4)
# Player-turn spans of the buckets; "lib12" is every turn with 12 or fewer library cards.
BUCKET_TURNS = {"1-5": (3, 5), "6-10": (6, 10), "11-16": (11, 16), "17-24": (17, 24),
                "25+": (25, 40), "lib12": None}
NONISLAND_MAX = 6          # non-Island lands per seat are tabulated 0..6, the last "6 or more"
# graveyard mix: cards in the graveyard at the end of a game, by name. Used as a
# per-name sampling weight, divided by the number of copies so it is per card.
GY_MIX = {DANDAN: 5.65, "Memory Lapse": 4.64, "Accumulated Knowledge": 2.59, "Brainstorm": 2.00,
          "Lonely Sandbar": 1.92, "Predict": 1.91, "Ponder": 1.87, "Crystal Spray": 1.65,
          "Fact or Fiction": 1.37, "Island": 1.29, "Mystical Tutor": 1.29, "Mind Bend": 1.17,
          "Metamorphose": 1.17, "Vision Charm": 1.01, "The Surgical Bay": 0.96, UNDOING: 0.24,
          "Svyelunite Temple": 0.16, "Temple of Epiphany": 0.15, "Mystic Sanctuary": 0.14,
          "Halimar Depths": 0.13}
REMOVAL = ("Mind Bend", "Crystal Spray", "Metamorphose", "Vision Charm")
INSTANTS = ("Memory Lapse", "Crystal Spray", "Mind Bend", "Metamorphose", "Vision Charm",
            "Accumulated Knowledge", "Brainstorm", "Predict", "Mystical Tutor", "Fact or Fiction")
TOP_MANIP = ("Brainstorm", "Ponder", "Mystical Tutor", "Predict")
COST = {DANDAN: 2, "Mind Bend": 1, "Crystal Spray": 3, "Metamorphose": 2, "Vision Charm": 1,
        "Memory Lapse": 2, "Accumulated Knowledge": 2, "Brainstorm": 1, "Ponder": 1,
        "Predict": 2, "Mystical Tutor": 1, "Fact or Fiction": 4, UNDOING: 3}


def _cat(rng, probs):
    p = np.asarray(probs, dtype=float); p = p / p.sum()
    return int(rng.choice(len(p), p=p))


def _u(rng, lo, hi):
    return int(rng.integers(lo, hi + 1))


class Overrides:
    """The knobs a scenario sets on top of the envelope. Everything not set is
    sampled from the bucket. Fish counts are per seat; `fish_relation` keeps the
    pairs where p1's count relates to p2's as asked ("ahead" / "behind" / "level")."""

    def __init__(self, *, p1_fish=None, p2_fish=None, total_fish_min=0, fish_relation=None,
                 p1_life_min=None, p1_life_max=None, lethal_on_p1=False,
                 p1_hand_require=(), p1_hand_require_one_of=(), p2_hand_require=(),
                 library=None, p1_untapped_min=0, p2_islands=None,
                 stack_spell=None, stack_target=None, top_known_to_p1=False):
        self.p1_fish, self.p2_fish = p1_fish, p2_fish
        self.total_fish_min, self.fish_relation = total_fish_min, fish_relation
        self.p1_life_min, self.p1_life_max, self.lethal_on_p1 = p1_life_min, p1_life_max, lethal_on_p1
        self.p1_hand_require = tuple(p1_hand_require)
        self.p1_hand_require_one_of = tuple(p1_hand_require_one_of)
        self.p2_hand_require = tuple(p2_hand_require)
        self.library = library
        self.p1_untapped_min = p1_untapped_min
        self.p2_islands = p2_islands
        self.stack_spell = stack_spell        # {"choices": {name: prob}} -> p2 spell put on the stack
        self.stack_target = stack_target      # None (fish-first legacy) | "fish" | "land"
        self.top_known_to_p1 = top_known_to_p1


def _pick(rng, v):
    """An override value may be an int, a (lo, hi) range or a {value: prob} dict."""
    if isinstance(v, dict):
        keys = list(v); return keys[_cat(rng, [v[k] for k in keys])]
    if isinstance(v, tuple):
        return _u(rng, v[0], v[1])
    return int(v)


def _weights(v, values, table) -> dict:
    """{value: weight} for one seat: the scenario's override, else the bucket's table."""
    if v is None:
        return dict(zip(values, table))
    if isinstance(v, dict):
        return dict(v)
    if isinstance(v, tuple):
        return {k: 1.0 for k in range(v[0], v[1] + 1)}
    return {int(v): 1.0}


def _draw(rng, weights: dict, what: str):
    """A key of `weights` by weight. Overrides that leave no key are a scenario error."""
    keys = [k for k, w in weights.items() if w > 0]
    if not keys:
        raise ValueError(f"envelope: no {what} satisfies the scenario's overrides")
    return keys[_cat(rng, [weights[k] for k in keys])]


_FISH_RELATION = {None: lambda a, b: True, "ahead": lambda a, b: a > b,
                  "behind": lambda a, b: a < b, "level": lambda a, b: a == b}


def _pop_named(bag: list, g, name: str):
    for i, iid in enumerate(bag):
        if g.objects[iid].name == name:
            return bag.pop(i)
    return None


def _count_fish(g, seat) -> int:
    return sum(1 for i in g.players[seat].battlefield if i in g.objects and E._is_creature(g.objects[i]))


def _count_islands(g, seat) -> int:
    return sum(1 for i in g.players[seat].battlefield if i in g.objects and is_island(g.objects[i]))


def envelope_sample(g, rng, bucket: str, ov: Overrides | None = None) -> dict:
    """Rebuild `g` (a pooled skeleton) into an envelope-plausible start-state.
    Returns the sampled parameters (for tests / the plausibility audit)."""
    ov = ov or Overrides()
    env = ENVELOPE[bucket]
    active = g.active_player

    # ── 1. sample the per-seat parameters ─────────────────────────────────────
    # fish and life are drawn from the tables conditioned on the scenario's overrides
    related = _FISH_RELATION[ov.fish_relation]
    f1 = _weights(ov.p1_fish, (0, 1, 2), env["p1"]["fish"])
    f2 = _weights(ov.p2_fish, (0, 1, 2), env["p2"]["fish"])
    pair = _draw(rng, {(a, b): f1[a] * f2[b] for a in f1 for b in f2
                       if a + b >= ov.total_fish_min and related(a, b)}, "fish count")
    fish = {"p1": pair[0], "p2": pair[1]}
    life = {}
    for s in ("p1", "p2"):
        levels = dict(zip(LIFE_LEVELS, env[s]["life"]))
        if s == "p1":
            levels = {v: w for v, w in levels.items()
                      if (ov.p1_life_min is None or v >= ov.p1_life_min)
                      and (ov.p1_life_max is None or v <= ov.p1_life_max)
                      and (not ov.lethal_on_p1 or v <= 4 * fish["p2"])}
        life[s] = _draw(rng, levels, f"{s} life")
    turn = _u(rng, *env["turn"])
    if (turn % 2 == 1) != (active == g.first_player):       # parity of turn_number ↔ active seat
        turn += 1 if turn < env["turn"][1] else -1
    # a seat has had one land drop for each turn it has begun
    begun = {s: (turn + 1) // 2 if s == g.first_player else turn // 2 for s in ("p1", "p2")}
    lands = {s: min(_u(rng, *env[s]["lands"]), begun[s]) for s in ("p1", "p2")}
    nonisl = {}
    for s in ("p1", "p2"):
        n = min(_cat(rng, env[s]["nonisl"]), lands[s] - 1)  # >= 1 Island-typed land always
        nonisl[s] = max(n, 0)
    if ov.p2_islands is not None:                          # e.g. exactly one Island (last-Island line)
        isl = _pick(rng, ov.p2_islands)
        lands["p2"] = max(lands["p2"], isl); nonisl["p2"] = lands["p2"] - isl
    if ov.p1_untapped_min:
        lands["p1"] = max(lands["p1"], ov.p1_untapped_min)
    # deck limits: 22 Island-typed (20 Island + 2 Sanctuary) and 12 other lands in
    # the whole deck; leave a couple of each for hands/library. Real late games sit
    # right at this ceiling, so clamp rather than reject.
    for _ in range(40):
        n_isl = {s: lands[s] - nonisl[s] for s in ("p1", "p2")}
        if sum(n_isl.values()) > 20:
            s = max(("p1", "p2"), key=lambda k: n_isl[k])
            if sum(nonisl.values()) < 10 and not (s == "p2" and ov.p2_islands is not None):
                nonisl[s] += 1                          # swap an Island for a utility land
            else:
                lands[s] -= 1                           # or just own one land fewer
        elif sum(nonisl.values()) > 10:
            s = max(("p1", "p2"), key=lambda k: nonisl[k]); nonisl[s] -= 1
            if s == "p2" and ov.p2_islands is not None:
                lands[s] -= 1                           # its Island count is fixed
        else:
            break
    hand = {s: _u(rng, *env[s]["hand"]) for s in ("p1", "p2")}

    # ── 2. empty every zone and sort the deck ─────────────────────────────────
    pool = pool_all_zones(g)
    g.log = []                      # the skeleton game's history is not this board's
    creatures, islands, other_lands, spells = [], [], [], []
    for iid in pool:
        o = g.objects.get(iid)
        if o is None: continue
        revert_text_changes(o)      # sort by printed type: the skeleton's game may have retyped lands
        (creatures if E._is_creature(o) else islands if is_island(o)
         else other_lands if is_land(o) else spells).append(iid)
    rng.shuffle(creatures); rng.shuffle(islands); rng.shuffle(other_lands); rng.shuffle(spells)

    # ── 3. battlefields ───────────────────────────────────────────────────────
    for s in ("p1", "p2"):
        n_isl = lands[s] - nonisl[s]
        assert len(islands) >= n_isl and len(other_lands) >= nonisl[s], "envelope: deck short of lands"
        for _ in range(n_isl): put_battlefield(g, s, islands.pop())
        for _ in range(nonisl[s]): put_battlefield(g, s, other_lands.pop())
        for _ in range(fish[s]): put_battlefield(g, s, creatures.pop())
    # tapped state: active seat untapped at its main phase; the other seat carries
    # 0..(lands-2) taps from its own turn; a stack spell taps p2 for its cost.
    for s in ("p1", "p2"):
        bf = [i for i in g.players[s].battlefield if is_land(g.objects[i])]
        if s == active and not (s == "p2" and ov.stack_spell):
            n_tap = _u(rng, 0, min(2, len(bf))) if s == "p2" else 0
        else:
            n_tap = _u(rng, 0, max(0, len(bf) - 2))
        if s == "p1":
            n_tap = min(n_tap, max(0, len(bf) - ov.p1_untapped_min))
        rng.shuffle(bf)
        for i in bf[:n_tap]: g.objects[i].tapped = True
    # summoning sickness: a fish on the active side may have been cast this turn
    for i in g.players[active].battlefield:
        if E._is_creature(g.objects[i]) and rng.random() < 0.3:
            g.objects[i].entered_this_turn = True

    # ── 4. hands: required cards first, then the natural (deck) mix ───────────
    rest = islands + other_lands + spells
    rng.shuffle(rest)
    req = {"p1": list(ov.p1_hand_require), "p2": list(ov.p2_hand_require)}
    if ov.p1_hand_require_one_of:
        req["p1"].append(str(rng.choice(list(ov.p1_hand_require_one_of))))
    stack_name = None
    if ov.stack_spell:
        ch = ov.stack_spell["choices"]
        stack_name = list(ch)[_cat(rng, list(ch.values()))]
    for s in ("p1", "p2"):
        for name in req[s]:
            iid = _pop_named(rest, g, name) or (_pop_named(creatures, g, name) if name == DANDAN else None)
            assert iid is not None, f"envelope: {name} not available for {s}'s hand"
            put_hand(g, s, iid)
        hand[s] = max(hand[s], len(g.players[s].hand))
    stack_iid = None
    if stack_name:
        stack_iid = _pop_named(rest, g, stack_name) or (_pop_named(creatures, g, stack_name) if stack_name == DANDAN else None)
        assert stack_iid is not None, f"envelope: {stack_name} not available for the stack"
    # fish in library: the remaining creatures join the deck pool
    rest += creatures
    rng.shuffle(rest)
    for s in ("p1", "p2"):
        while len(g.players[s].hand) < hand[s] and rest:
            put_hand(g, s, rest.pop())

    # ── 5. exile (resolved Undoings only), then library size, graveyard = rest ─
    if rng.random() < env["undoing"]:
        iid = _pop_named(rest, g, UNDOING)
        if iid is not None: put_exile(g, iid)
    lib_n = _pick(rng, ov.library) if ov.library is not None else _u(rng, *env["lib"])
    lib_n = max(0, min(lib_n, len(rest)))
    gy_n = len(rest) - lib_n
    if ov.library is None:                                  # keep the graveyard inside its band
        lo, hi = env["gy"]
        if gy_n < lo: gy_n = min(lo, len(rest))
        if gy_n > hi: gy_n = hi
        lib_n = len(rest) - gy_n
    # graveyard drawn by the real cast mix (weight per physical card)
    copies = {}
    for iid in rest: copies[g.objects[iid].name] = copies.get(g.objects[iid].name, 0) + 1
    w = np.array([GY_MIX.get(g.objects[iid].name, 0.2) / copies[g.objects[iid].name] for iid in rest], dtype=float)
    gy_idx = set(rng.choice(len(rest), size=gy_n, replace=False, p=w / w.sum()).tolist()) if gy_n else set()
    gy = [iid for k, iid in enumerate(rest) if k in gy_idx]
    lib = [iid for k, iid in enumerate(rest) if k not in gy_idx]
    for iid in gy: put_graveyard(g, iid)
    rng.shuffle(lib)
    if ov.top_known_to_p1 and lib:
        rebuild_library(g, lib[1:], top=lib[0], top_known_by=("p1",))
    else:
        rebuild_library(g, lib)

    # ── 6. scalars: life, turn (held_step remapped), then the optional stack ───
    for s in ("p1", "p2"):
        g.players[s].life = life[s]
    old = g.turn_number
    g.turn_number = turn
    for p in g.players.values():
        if p.held_step and p.held_step[0] == old:
            p.held_step = [turn, p.held_step[1]]
    if stack_iid is not None:
        _put_spell_on_stack(g, "p2", stack_iid, rng, target=ov.stack_target)

    # ── invariants ────────────────────────────────────────────────────────────
    for s in ("p1", "p2"):
        assert _count_fish(g, s) == 0 or _count_islands(g, s) >= 1, "envelope: fish without an Island"
        assert life[s] in LIFE_LEVELS
    total = sum(len(g.players[s].hand) + len(g.players[s].battlefield) for s in g.players) \
        + len(g.library) + len(g.graveyard) + len(g.exile) + len(g.stack)
    assert total == len(g.objects), f"envelope: zone conservation broken ({total} != {len(g.objects)})"
    return {"bucket": bucket, "turn": turn, "fish": fish, "life": life, "lands": lands,
            "nonisland": nonisl, "hand": hand, "library": len(g.library), "graveyard": len(g.graveyard),
            "stack": stack_name}


def _put_spell_on_stack(g, caster: str, iid: str, rng, target: str | None = None) -> None:
    """p2 has cast `iid` and passed priority to p1 (the skeleton's priority state).
    Uses the engine's own play_card so the log, zone and knowledge bookkeeping are
    the real thing; targets are chosen legally for the board. `target` forces the
    class of the chosen target ("fish" / "land"; falls back to what exists) — the
    read_the_target scenario randomises it so the obs_ctx stack-target channel is
    the decisive input (2026-08-26)."""
    o = g.objects[iid]
    put_hand(g, caster, iid)
    if o.name == "Vision Charm":
        o.chosen["mode"] = "land"
    ok = E.play_card(g, caster, iid)
    assert ok, "envelope: play_card refused the stack spell"
    so = g.stack[-1]
    so.stack_id = f"scn{int(rng.integers(1 << 30)):08x}"
    if o.name in ("Mind Bend", "Crystal Spray", "Metamorphose"):
        opp = "p1" if caster == "p2" else "p2"
        perms = list(g.players[opp].battlefield)
        fish = [i for i in perms if E._is_creature(g.objects[i])]
        lands = [i for i in perms if is_land(g.objects[i])]
        pool = (lands if target == "land" and lands
                else fish if target == "fish" and fish
                else fish or perms)
        tgt = pool[int(rng.integers(len(pool)))]
        so.targets = [{"type": "object", "id": tgt}]
        g.log[-1] = g.log[-1].rstrip(".") + f" targeting {g.objects[tgt].name}."
    # pay for it: tap the caster's lands
    lands = [i for i in g.players[caster].battlefield if is_land(g.objects[i]) and not g.objects[i].tapped]
    for i in lands[:COST.get(o.name, 1)]:
        g.objects[i].tapped = True
    g.passed = {caster: True, ("p1" if caster == "p2" else "p2"): False}
    g.priority_player = "p1"
