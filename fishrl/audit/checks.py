"""Independent checks of the training pipeline.

Each check takes a game budget and a seed and returns
``{"findings": Counter, "checked": int, "games": int}``. A finding key names what
went wrong and where, so the same key can be compared between runs. A check does
not import the code it verifies for its expected values: outcomes come from a
replay, equivalence from a seat-swapped copy of the state, legality from the bots.

  returns        training targets re-derived from a replay of every recorded game
  aliasing       one known fact changed in a state must change the observation
  expressibility every move a heuristic bot makes must be open to the learner
  seat_swap      the game, the observation and the mask must not depend on the seat
  progress       no action may return the game to a state it has already been in
"""
from __future__ import annotations

import pickle
from collections import Counter

import numpy as np

from fishrl.forgetful_fish import engine as E
from fishrl.forgetful_fish.state import MODAL_SPELLS, GameState
from fishrl.spaces import action_space as A

OTHER = {"p1": "p2", "p2": "p1"}


def _clone(obj):
    return pickle.loads(pickle.dumps(obj, pickle.HIGHEST_PROTOCOL))


def _result(findings: Counter, checked: int, games: int) -> dict:
    return {"findings": findings, "checked": checked, "games": games}


def _self_play_states(games: int, seed: int, max_decisions: int = 2000):
    """Random self-play: yields (env, seat, obs, rng) at every decision, then applies
    a uniformly random legal action."""
    from fishrl.env.aec_env import FishAEC

    rng = np.random.default_rng(seed)
    for gi in range(games):
        env = FishAEC(max_decisions=max_decisions)
        env.reset(seed=seed + gi)
        for agent in env.agent_iter(max_iter=max_decisions * 6):
            if env.terminations[agent] or env.truncations[agent]:
                env.step(None)
                continue
            obs = env.observe(agent)
            yield env, agent, obs, rng
            env.step(int(rng.choice(np.flatnonzero(obs["action_mask"]))))


# ── returns: targets re-derived from a replay ─────────────────────────────────

def _replay_self(seed: int, actions, max_decisions: int):
    from fishrl.env.aec_env import FishAEC
    from fishrl.env.driver import is_terminal, terminal_winner

    env = FishAEC(max_decisions=max_decisions)
    env.reset(seed=seed)
    it = iter(actions)
    for agent in env.agent_iter(max_iter=max_decisions * 6):
        if env.terminations[agent] or env.truncations[agent]:
            env.step(None)
            continue
        env.step(int(next(it)))
    return terminal_winner(env.g), not is_terminal(env.g)


def _replay_heuristic(seed: int, actions, max_decisions: int, profile: str):
    from fishrl.opponents.heuristic import HeuristicMatch

    m = HeuristicMatch(max_decisions=max_decisions, profile=profile)
    m.reset(seed=seed)
    for a in actions:
        m.step(int(a))
    res = m.g.result
    return res.get("winner"), res.get("status") == "ongoing"


def check_returns(games: int = 40, seed: int = 0) -> dict:
    """Collect games through the trainer's collectors, replay each one from its seed
    and recorded actions, and compare the labels and advantages the buffer produces
    with the ones the replayed outcome implies.

    Values are random and gamma = lambda = 1, so a decided game's advantage must be
    its own outcome minus the value, and a game cut at the decision cap must
    bootstrap from its own last value. Short caps are mixed in so both cases occur."""
    from fishrl.data.buffer import RolloutBuffer
    from fishrl.env.aec_env import FishAEC
    from fishrl.train import collector as C

    rng = np.random.default_rng(seed)
    findings: Counter = Counter()
    merged = RolloutBuffer()
    truth = []                                     # (n_steps, winner, truncated)
    real_act_fn = C.actor_act_fn
    C.actor_act_fn = lambda _actor: C.random_act_fn(rng)
    try:
        for gi in range(games):
            s = seed + 1000 + gi
            cap = 2000 if gi % 4 < 2 else 60
            if gi % 2 == 0:
                buf = C.collect_games(FishAEC(max_decisions=cap), C.random_act_fn(rng), 1, s,
                                      max_decisions=cap)
                w, trunc = _replay_self(s, buf.scalar("action"), cap)
            else:
                profile = "heuristic_1_3" if gi % 4 == 1 else "heuristic"
                buf = C.collect_heuristic_games(None, 1, s, max_decisions=cap, profile=profile)
                w, trunc = _replay_heuristic(s, buf.scalar("action"), cap, profile)
            truth.append((len(buf), w, trunc))
            merged.merge(buf)
    finally:
        C.actor_act_fn = real_act_fn

    T = len(merged)
    values = rng.uniform(-0.9, 0.9, T).astype(np.float32)
    merged.set_values(values)
    out = merged.compute(1.0, 1.0)
    seat_p1 = merged.scalar("seat")
    has_choice = out["has_choice"].numpy()
    y_p1, valid = out["y_p1"].numpy() > 0.5, out["valid"].numpy() > 0.5

    expected = np.zeros(T, dtype=np.float64)
    start = 0
    for n, w, trunc in truth:
        idx = np.arange(start, start + n)
        start += n
        if (valid[idx] != (w is not None)).any() or (w is not None and (y_p1[idx] != (w == "p1")).any()):
            findings["winner label differs from the replayed result"] += 1
        for p1 in (True, False):
            sel = idx[seat_p1[idx] == p1]
            if not sel.size:
                continue
            seat = "p1" if p1 else "p2"
            tail = float(values[sel[-1]]) if trunc else (0.0 if w is None else (1.0 if w == seat else -1.0))
            expected[sel] = tail - values[sel]
    if has_choice.any() and expected[has_choice].std() > 1e-6:
        expected = (expected - expected[has_choice].mean()) / (expected[has_choice].std() + 1e-8)
    bad = np.abs(out["adv"].numpy() - expected) > 1e-3
    start = 0
    for n, _w, trunc in truth:
        if bad[start:start + n].any():
            findings["advantage differs from the replayed outcome"
                     + (" (game cut at the cap)" if trunc else "")] += 1
        start += n
    return _result(findings, T, games)


# ── aliasing: one known fact changed must change the observation ───────────────

def _creatures(g, pid):
    return [i for i in g.players[pid].battlefield if E._is_creature(g.objects[i])]


def _op_life_me(g, v, rng):
    g.players[v].life -= 1
    return True


def _op_life_opp(g, v, rng):
    g.players[OTHER[v]].life -= 1
    return True


def _op_tap(g, v, rng):
    bf = g.players["p1"].battlefield + g.players["p2"].battlefield
    if not bf:
        return False
    o = g.objects[bf[int(rng.integers(len(bf)))]]
    o.tapped = not o.tapped
    return True


def _op_land_played(g, v, rng):
    p = g.players[v]
    p.land_played_this_turn = not p.land_played_this_turn
    return True


def _op_hand_to_graveyard(g, v, rng):
    hand = g.players[v].hand
    if not hand:
        return False
    g.graveyard.append(hand.pop(int(rng.integers(len(hand)))))
    return True


def _op_hand_identity(g, v, rng):
    """Swap one of the viewer's hand cards with a differently named graveyard card."""
    hand = g.players[v].hand
    if not hand or not g.graveyard:
        return False
    hi = int(rng.integers(len(hand)))
    name = g.objects[hand[hi]].name
    others = [k for k, iid in enumerate(g.graveyard) if g.objects[iid].name != name]
    if not others:
        return False
    k = others[int(rng.integers(len(others)))]
    hand[hi], g.graveyard[k] = g.graveyard[k], hand[hi]
    return True


def _op_graveyard_top(g, v, rng):
    if not g.graveyard:
        return False
    g.exile.append(g.graveyard.pop())
    return True


def _op_library_count(g, v, rng):
    if len(g.library) < 2:
        return False
    g.library.pop()
    return True


def _op_opp_hand_count(g, v, rng):
    hand = g.players[OTHER[v]].hand
    if not hand:
        return False
    g.exile.append(hand.pop())
    return True


def _op_step(g, v, rng):
    steps = [s for s in E._STEPS if s != g.current_step]
    g.current_step = steps[int(rng.integers(len(steps)))]
    return True


def _op_active_player(g, v, rng):
    g.active_player = OTHER[g.active_player]
    return True


def _op_stack_target(g, v, rng):
    """Point one stack object's target at a different permanent."""
    bf = g.players["p1"].battlefield + g.players["p2"].battlefield
    cands = []
    for so in g.stack:
        for t in so.targets or ():
            if t.get("type") == "object" and t.get("id") in bf:
                alt = [i for i in bf if i != t["id"]]
                if alt:
                    cands.append((t, alt))
    if not cands:
        return False
    t, alt = cands[int(rng.integers(len(cands)))]
    t["id"] = alt[int(rng.integers(len(alt)))]
    return True


def _op_stack_twin_target(g, v, rng):
    """Point a stack object's target at another permanent of the same name on the
    same side (the case where only the targeting link tells two cards apart)."""
    cands = []
    for so in g.stack:
        for t in so.targets or ():
            if t.get("type") != "object":
                continue
            for pid in ("p1", "p2"):
                bf = g.players[pid].battlefield
                if t.get("id") in bf:
                    o = g.objects[t["id"]]
                    twins = [i for i in bf if i != t["id"] and g.objects[i].name == o.name
                             and g.objects[i].tapped == o.tapped]
                    if twins:
                        cands.append((t, twins))
    if not cands:
        return False
    t, twins = cands[int(rng.integers(len(cands)))]
    t["id"] = twins[int(rng.integers(len(twins)))]
    return True


def _op_stack_depth(g, v, rng):
    if len(g.stack) < 2:
        return False
    g.stack.pop(0)
    return True


def _op_summoning_sick(g, v, rng):
    cr = _creatures(g, "p1") + _creatures(g, "p2")
    if not cr:
        return False
    o = g.objects[cr[int(rng.integers(len(cr)))]]
    o.entered_this_turn = not o.entered_this_turn
    return True


def _op_phased(g, v, rng):
    bf = g.players["p1"].battlefield + g.players["p2"].battlefield
    if not bf:
        return False
    o = g.objects[bf[int(rng.integers(len(bf)))]]
    o.phased_out = not o.phased_out
    return True


def _op_floating_mana(g, v, rng):
    pool = g.players[v].mana_pool
    pool["U"] = pool.get("U", 0) + 1
    return True


def _op_opp_mulligans(g, v, rng):
    g.players[OTHER[v]].mulligans += 1
    return True


def _op_unblock(g, v, rng):
    blocked = [info for info in g.combat.attackers.values() if info.get("blockers")]
    if not blocked:
        return False
    info = blocked[int(rng.integers(len(blocked)))]
    gone = info["blockers"].pop()
    if gone in (info.get("damage_order") or []):
        info["damage_order"].remove(gone)
    return True


def _op_attacker_removed(g, v, rng):
    if not g.combat.attackers:
        return False
    keys = list(g.combat.attackers)
    del g.combat.attackers[keys[int(rng.integers(len(keys)))]]
    return True


def _op_known_library_order(g, v, rng):
    """Swap two library cards the viewer knows, of different names."""
    known = [k for k, s in enumerate(g.library) if s.known_by.get(v) and not s.run.get(v)
             and not s.loose_by.get(v)]
    pairs = [(a, b) for a in known for b in known if a < b
             and g.objects[g.library[a].instance_id].name != g.objects[g.library[b].instance_id].name]
    if not pairs:
        return False
    a, b = pairs[int(rng.integers(len(pairs)))]
    sa, sb = g.library[a], g.library[b]
    sa.instance_id, sb.instance_id = sb.instance_id, sa.instance_id
    return True


def _op_arrangement(g, v, rng):
    """Change the arrangement a compound decision has built so far."""
    ctx = g.pending.context if g.pending is not None and g.pending.player == v else None
    if not ctx:
        return False
    a, b = ctx.get("placed_a"), ctx.get("placed_b")
    if a and b is not None:
        b.append(a.pop())
    elif b and a is not None:
        a.append(b.pop())
    elif a and len(a) > 1 and len({g.objects[i].name for i in a if i in g.objects}) > 1:
        a.reverse()
    elif a:
        a.pop()
    else:
        return False
    return True


def _op_pending_blocks(g, v, rng):
    ctx = g.pending.context if g.pending is not None and g.pending.player == v else None
    blocks = (ctx or {}).get("blocks_pending")
    if not blocks:
        return False
    k = next((k for k, lst in blocks.items() if lst), None)
    if k is None:
        return False
    blocks[k].pop()
    return True


def _op_fof_piles(g, v, rng):
    ctx = g.pending.context if g.pending is not None and g.pending.player == v else None
    if not ctx or g.pending.type != "fof_choose":
        return False
    p1, p2 = ctx.get("pile1_ids"), ctx.get("pile2_ids")
    if p1 is None or p2 is None or not (p1 or p2):
        return False
    src, dst = (p1, p2) if p1 else (p2, p1)
    dst.append(src.pop())
    return True


ALIAS_OPS = {
    "own life": _op_life_me,
    "opponent's life": _op_life_opp,
    "a permanent's tapped state": _op_tap,
    "land played this turn": _op_land_played,
    "a card leaving the hand": _op_hand_to_graveyard,
    "which card is in hand": _op_hand_identity,
    "top graveyard card": _op_graveyard_top,
    "library size": _op_library_count,
    "opponent's hand size": _op_opp_hand_count,
    "the step": _op_step,
    "whose turn it is": _op_active_player,
    "what a stack object targets": _op_stack_target,
    "which same-named twin a stack object targets": _op_stack_twin_target,
    "how deep the stack is": _op_stack_depth,
    "a creature's summoning sickness": _op_summoning_sick,
    "a permanent phased out": _op_phased,
    "floating mana": _op_floating_mana,
    "opponent's mulligans": _op_opp_mulligans,
    "a blocker assignment": _op_unblock,
    "an attacker": _op_attacker_removed,
    "order of known library cards": _op_known_library_order,
    "arrangement built so far": _op_arrangement,
    "blocks assigned so far": _op_pending_blocks,
    "Fact or Fiction piles": _op_fof_piles,
}


def check_aliasing(games: int = 30, seed: int = 0, every: int = 3) -> dict:
    """At states sampled from random self-play, change one fact the acting seat
    knows and require the actor's observation to change; the critic's too.

    Unlike a hand-written pair, the states are whatever play reaches, so a field
    that only fails on a crowded board or deep in a compound decision is exercised.
    A finding key is the fact and the net that could not see it; `seen` counts how
    often each fact could be tried."""
    from fishrl.obs.encoder import encode_critic, encode_observation

    findings: Counter = Counter()
    seen: Counter = Counter()
    checked = n = 0
    for env, seat, _obs, rng in _self_play_states(games, seed):
        n += 1
        if n % every:
            continue
        prog = env._builder.progress() if env._builder is not None else 0.0
        base_a = encode_observation(env.g, seat, prog)
        base_c = encode_critic(env.g)
        for name, op in ALIAS_OPS.items():
            g2 = _clone(env.g)
            try:
                if not op(g2, seat, rng):
                    continue
                a2 = encode_observation(g2, seat, prog)
                c2 = encode_critic(g2)
            except Exception:                      # the changed state is not encodable
                continue
            seen[name] += 1
            checked += 1
            if np.array_equal(base_a, a2):
                findings[f"actor cannot see: {name}"] += 1
            if np.array_equal(base_c, c2):
                findings[f"critic cannot see: {name}"] += 1
        # Two different sub-actions of one compound decision leave the engine state
        # untouched and differ only in what the builder holds: the observation must
        # tell them apart. Taken from the builder itself, not from the context the
        # encoder reads, so a missing mirror cannot hide from it.
        if env._builder is not None:
            legal = np.flatnonzero(env._builder.mask())
            if legal.size >= 2:
                a, b = rng.choice(legal, size=2, replace=False)
                e1, e2 = _clone(env), _clone(env)
                e1.step(int(a))
                e2.step(int(b))
                if (e1._builder is not None and e2._builder is not None
                        and _builder_state(e1._builder) != _builder_state(e2._builder)
                        and e1.agent_selection == e2.agent_selection == seat):
                    name = f"which sub-action was taken ({env.g.pending.type})"
                    seen[name] += 1
                    checked += 1
                    if np.array_equal(e1.observe(seat)["observation"], e2.observe(seat)["observation"]):
                        findings[f"actor cannot see: {name}"] += 1
    out = _result(findings, checked, games)
    out["seen"] = seen
    return out


# ── expressibility: every bot move must be open to the learner ────────────────

BOTS = ("ai", "ai_v1_2", "ai_v1_3", "ai_v1_3_2")


def _bot_action_ids(g, seat: str, act: tuple):
    """The learner's action ids that carry out a bot's priority action (any one will
    do: interchangeable cards are offered through one slot), or a reason string."""
    kind = act[0] if act else "pass"
    if kind == "pass":
        return [A.aid("PASS")]
    hand = g.players[seat].hand
    bf = g.players[seat].battlefield
    if kind == "activate":
        if act[1] not in bf:
            return "permanent not on the battlefield"
        idx = int(act[2]) if len(act) > 2 and act[2] is not None else 0
        name = g.objects[act[1]].name
        ids = [A.aid("ACTIVATE", i * A.ABIL_SLOTS + idx) for i, iid in enumerate(bf[:A.BF])
               if g.objects[iid].name == name and idx < A.ABIL_SLOTS]
        return ids or "battlefield slot beyond the action space"
    if kind in ("land", "cast", "cycle"):
        if act[1] not in hand:
            return "card not in hand"
        name = g.objects[act[1]].name
        slots = [i for i, iid in enumerate(hand[:A.HAND]) if g.objects[iid].name == name]
        if not slots:
            return "hand slot beyond the action space"
        mode = act[2] if kind == "cast" and len(act) > 2 else None
        modes = MODAL_SPELLS.get(name) or []
        block = ("CYCLE_HAND" if kind == "cycle" else
                 "PLAY_HAND_ALT" if mode is not None and len(modes) > 1 and mode == modes[1]["key"]
                 else "PLAY_HAND")
        return [A.aid(block, i) for i in slots]
    return f"no mapping for a '{kind}' action"


def check_expressibility(games: int = 12, seed: int = 0) -> dict:
    """Let each heuristic bot choose at every priority grant of a game with every
    step stopped at, and require the learner's interface to offer that move in that
    window: a stop there under the training stop profile, and the action unmasked.

    A finding key is the reason and the window (and the card, for a masked move). The bots are what the
    learner is measured against, so a move they make that it cannot is a ceiling
    on the result, whatever the reason for the limit."""
    import importlib

    from fishrl.env import aec_env
    from fishrl.env.aec_env import FishAEC
    from fishrl.env.driver import STOPS_MODES, _COMBAT_STEPS

    findings: Counter = Counter()
    checked = 0
    rng = np.random.default_rng(seed)
    want = {}
    real_idle = aec_env.pass_idle_priority

    def probe(g, mode):
        nonlocal checked
        seat = g.pending.player
        want.clear()
        try:
            act = bot._choose_action(_clone(g), seat)
        except Exception:
            return real_idle(g, mode)
        ids = _bot_action_ids(g, seat, act)
        if ids != [A.aid("PASS")]:
            checked += 1
            mine = g.active_player == seat
            card = g.objects[act[1]].name if len(act) > 1 and act[1] in g.objects else "?"
            where = f"{'own' if mine else 'opponent'} {g.current_step}"
            stops = STOPS_MODES["default"]["mine" if mine else "theirs"]
            idle_combat = g.current_step in _COMBAT_STEPS and not g.combat.attackers and not g.stack
            if isinstance(ids, str):
                findings[f"{ids}: {act[0]} {card}"] += 1
            else:
                from fishrl.spaces.masking import atomic_mask
                mask = atomic_mask(g, seat, mode)
                aid = next((a for a in ids if mask[a]), None)
                if aid is None:
                    findings[f"masked: {act[0]} {card} ({A.decode(ids[0])[0]}), {where}"] += 1
                elif idle_combat or (g.current_step not in stops
                                     and not any(s.controller != seat for s in g.stack)):
                    # keyed by the window alone: which card a bot holds there varies
                    # from game to game, the missing window does not
                    findings[f"no stop: {where}" + ("" if g.stack else ", empty stack")] += 1
                if aid is not None:
                    want["aid"] = aid
        return real_idle(g, mode)

    aec_env.pass_idle_priority = probe
    try:
        for bi, name in enumerate(BOTS):
            bot = importlib.import_module(f"fishrl.forgetful_fish.{name}")
            for gi in range(games):
                env = FishAEC(stops_mode="full", max_decisions=3000)
                env.reset(seed=seed + 100 * bi + gi)
                for agent in env.agent_iter(max_iter=18000):
                    if env.terminations[agent] or env.truncations[agent]:
                        env.step(None)
                        continue
                    mask = env.observe(agent)["action_mask"]
                    a = want.get("aid") if env.g.pending.type == "priority" else None
                    want.clear()
                    if a is None or not mask[a]:
                        legal = np.flatnonzero(mask)
                        a = (A.aid("PASS") if env.g.pending.type == "priority"
                             else int(rng.choice(legal)))
                    env.step(int(a))
    finally:
        aec_env.pass_idle_priority = real_idle
    return _result(findings, checked, games * len(BOTS))


# ── seat swap: nothing may depend on which seat a player sits in ──────────────

_VERBATIM = ("log", "chat", "rng_state")


def _swap(x):
    if isinstance(x, str):
        return OTHER.get(x, x)
    if isinstance(x, dict):
        d = {_swap(k): (v if k in _VERBATIM else _swap(v)) for k, v in x.items()}
        if d and set(d) <= {"p1", "p2"}:
            d = {k: d[k] for k in ("p1", "p2") if k in d}
        return d
    if isinstance(x, (list, tuple)):
        return [_swap(v) for v in x]
    return x


def swap_seats(g) -> GameState:
    """The same game with the two players' seats exchanged."""
    return GameState.from_dict(_swap(g.to_dict()))


def _canon(g) -> str:
    """The state as a comparable value: everything but the log, the chat and the id."""
    d = g.to_dict()
    for k in ("log", "chat", "game_id"):
        d.pop(k, None)
    # stack ids are random uuids: name them by where they first appear
    names: dict = {}
    for so in d["stack"] + d["pending_triggers"]:
        names.setdefault(so["stack_id"], f"stack-id-{len(names)}")
    return repr(_normal(_rename(d, names)))


def _rename(x, names: dict):
    if isinstance(x, str):
        return names.get(x, x)
    if isinstance(x, dict):
        return {_rename(k, names): _rename(v, names) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_rename(v, names) for v in x]
    return x


def _normal(x):
    if isinstance(x, dict):
        # known_by is a set of seats kept as a list: its order carries nothing
        return sorted((str(k), sorted(v) if k == "known_by" and isinstance(v, list) else _normal(v))
                      for k, v in x.items())
    if isinstance(x, (list, tuple)):
        return [_normal(v) for v in x]
    return x


def check_seat_swap(games: int = 20, seed: int = 0, every: int = 2) -> dict:
    """At states sampled from random self-play, exchange the seats and require the
    acting seat's observation and mask to be unchanged, and every sampled action to
    lead to the same state (seats exchanged back).

    One policy plays both seats, so an action index that means something else in
    the other seat, or an event the engine resolves in seat order, splits the two
    seats' results without changing any single mask or observation check."""
    from fishrl.env.apply import apply_atomic
    from fishrl.obs.encoder import encode_observation
    from fishrl.spaces.compound import COMPOUND_TYPES
    from fishrl.spaces.masking import atomic_mask

    findings: Counter = Counter()
    checked = n = 0
    for env, seat, obs, rng in _self_play_states(games, seed):
        n += 1
        if n % every or env.g.pending.type in COMPOUND_TYPES:
            continue
        g, ptype = env.g, env.g.pending.type
        try:
            g2 = swap_seats(g)
            other = OTHER[seat]
            checked += 1
            if not np.array_equal(encode_observation(g, seat), encode_observation(g2, other)):
                findings[f"observation depends on the seat ({ptype})"] += 1
            mask = atomic_mask(g, seat, env.text_change_mode)
            if not np.array_equal(mask, atomic_mask(g2, other, env.text_change_mode)):
                findings[f"mask depends on the seat ({ptype})"] += 1
                continue
            legal = np.flatnonzero(mask)
            for a in rng.choice(legal, size=min(3, legal.size), replace=False):
                c1, c2 = _clone(g), _clone(g2)
                apply_atomic(c1, seat, int(a))
                apply_atomic(c2, other, int(a))
                if _canon(c1) != _canon(swap_seats(c2)):
                    findings[f"same action, different game by seat ({ptype}, {A.decode(int(a))[0]})"] += 1
        except Exception as exc:
            findings[f"error: {type(exc).__name__} ({ptype})"] += 1
    return _result(findings, checked, games)


# ── progress: no action may return the game to an earlier state ───────────────

def _builder_state(b) -> tuple:
    if b is None:
        return ()
    return tuple(sorted((k, repr(v)) for k, v in vars(b).items()
                        if k in ("top", "bottom", "order", "pile2", "assigned", "attacking",
                                 "blocks", "sel_attacker", "used_blockers")))


def check_progress(games: int = 40, seed: int = 0) -> dict:
    """In random self-play, no decision may be reached twice in one game in exactly
    the same state. An action that undoes itself gives a policy with only a terminal
    reward a way to postpone a loss for ever; random play finds one quickly."""
    findings: Counter = Counter()
    checked = 0
    seen: set = set()
    last_env = None
    prev = None
    for env, seat, obs, _rng in _self_play_states(games, seed):
        if env is not last_env:
            seen, last_env, prev = set(), env, None
        checked += 1
        key = (_canon(env.g), _builder_state(env._builder))
        if key in seen:
            findings[f"state repeated after {prev} (now {env.g.pending.type})"] += 1
        seen.add(key)
        prev = env.g.pending.type
    return _result(findings, checked, games)


CHECKS = {
    "returns": check_returns,
    "aliasing": check_aliasing,
    "expressibility": check_expressibility,
    "seat_swap": check_seat_swap,
    "progress": check_progress,
}
