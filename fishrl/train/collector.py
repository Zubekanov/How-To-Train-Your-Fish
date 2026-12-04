"""Self-play rollout collection.

One acting function drives BOTH seats (shared policy). Each env step is one
transition (compound builder sub-steps included -- the mask changes per sub-step,
so each is a distinct masked decision). Actor and critic observations are captured
at decision time, before the engine mutates the state; the winner label is
back-filled per game.
"""
from __future__ import annotations

import contextlib

import numpy as np
import torch

from fishrl.data.buffer import OBS_DTYPE, RolloutBuffer, Step
from fishrl.models import device_of
from fishrl.models.backbone import token_lengths
from fishrl.obs.encoder import encode_critic


def _deckout_ended(g) -> bool:
    """Did the game end by drawing from an empty library? (The parity aux head's
    label domain.) Scenario-terminator verdicts leave g.result untouched and are
    deliberately excluded -- the aux learns from real engine deckouts only."""
    return "empty library" in (g.result.get("reason") or "")


class _CriticCache:
    """Critic observations depend only on the engine state, which is FROZEN across
    the sub-steps of a compound decision -- except the builder's arrangement mirror
    in the pending context. Encode once per engine decision while no builder is
    live; re-encode every sub-step while one is. Reused rows are shared read-only
    (Steps are only ever stacked). One cache per game: `ctl` and `scenario` are the
    game's seat controllers and scenario (see encode_critic)."""

    def __init__(self, ctl: dict | None = None, scenario: str | None = None):
        self.ctl, self.scenario = ctl, scenario
        self.did = None
        self.row = None

    def get(self, g, did, builder_live: bool) -> np.ndarray:
        if builder_live or did != self.did or self.row is None:
            self.did = did
            self.row = encode_critic(g, self.ctl, self.scenario).astype(OBS_DTYPE)
        return self.row


def random_act_fn(rng: np.random.Generator):
    def act(obs):
        legal = np.flatnonzero(obs["action_mask"])
        return int(rng.choice(legal)), 0.0
    return act


def actor_act_fn(actor):
    dev = device_of(actor)

    def act(obs):
        mask = obs["action_mask"]
        legal = np.flatnonzero(mask)
        if legal.size == 1:
            # Forced decision: with a 1-hot legal mask the masked policy assigns prob 1 to the
            # sole action, so logp == log(1) == 0 exactly -- skip the (~20-25% of) forwards whose
            # output is determined anyway. Bit-equivalent to computing it (PPO recomputes the same
            # logp=0 from the same mask), so this is free compute, not a learning change.
            return int(legal[0]), 0.0
        x = torch.as_tensor(obs["observation"], dtype=torch.float32).unsqueeze(0).to(dev)
        m = torch.as_tensor(mask, dtype=torch.float32).unsqueeze(0).to(dev)
        with torch.no_grad():
            # run only this row's occupied token slots (exact: the rest is padding)
            w = max(1, int(token_lengths(x)[0]))
            logp_all = actor.log_probs(x, m, w)[0]
            p = logp_all.exp()
            a = int(torch.multinomial(p, 1))
        return a, float(logp_all[a])
    return act


def _stamp_game(buf: RolloutBuffer, start: int, winner, truncated: bool = False,
                deckout: bool = False, first: str = "", turns: int = 0) -> None:
    """Back-fill one finished game's outcome onto its steps and register the game.

    Every step gets the winner label plus a buffer-local game_id so GAE segments
    per game (never bootstrapping across a boundary), and `truncated` marks a
    decision-cap cut (winner None but not a decided draw) so the advantage tail
    bootstraps from the critic instead of scoring the cut as a draw. `deckout`
    flags an empty-library-draw ending (the parity aux head's label domain). The
    winner is ALSO recorded in `buf.games` even when the game produced zero learner
    steps — league win-rate updates must count games the learner lost before its
    first decision.

    `first` (g.first_player) and `turns` (g.turn_number at the end) ride in the
    per-game meta so the trainer's window telemetry can aggregate on-the-play
    win-rate, deckout share, and game pace over the FULL training population
    instead of the eval panel's small fresh samples (2026-08-29)."""
    gid = len(buf.games)
    for i in range(start, len(buf.steps)):
        buf.steps[i].winner = winner
        buf.steps[i].game_id = gid
        buf.steps[i].truncated = truncated
        buf.steps[i].deckout_end = deckout
    buf.games.append(winner)
    buf.meta.append({"truncated": truncated, "deckout": deckout,
                     "first": first, "turns": turns})


def fill_critic_values(buf: RolloutBuffer, critic, batch: int = 2048) -> None:
    """Batched post-collection value pass. The critic is fixed during collection
    (updated only in ppo_update), so one batched forward over the buffered critic
    observations equals per-decision calls, off the collection hot path. Rows run
    in token-length order, each chunk at its longest row's width (padding skipped);
    chunks stay small because at 8192 full-width rows one FFN activation alone is
    ~1.5 GiB."""
    if len(buf) == 0:
        return
    dev = device_of(critic)
    feat = buf.column("crit")
    sign = np.where(buf.scalar("seat"), 1.0, -1.0).astype(np.float32)
    lens = token_lengths(torch.as_tensor(feat)).cpu().numpy()
    order = np.argsort(lens, kind="stable")
    p1 = np.empty(len(buf), dtype=np.float32)
    amp = (torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda"
           else contextlib.nullcontext())
    with torch.no_grad(), amp:
        for i in range(0, len(order), batch):
            idx = order[i:i + batch]
            w = max(1, int(lens[idx[-1]]))
            gt = torch.as_tensor(feat[idx]).to(dev)
            p1[idx] = critic.p1_winprob(gt, w).float().cpu().numpy()
    buf.set_values(sign * (2.0 * p1 - 1.0))


def _step(seat, obs, action, logp, crit) -> Step:
    return Step(seat=seat, x_act=obs["observation"].astype(OBS_DTYPE),
                mask=obs["action_mask"].astype(np.int8, copy=False), action=action,
                logp=logp, value=0.0, crit=crit)


def collect_heuristic_games(actor, n_games, base_seed, critic=None, max_decisions=2000,
                            stops_mode="default", profile="heuristic",
                            text_change_mode="guided") -> RolloutBuffer:
    """Rollouts where the LEARNING policy (p1) plays the engine's heuristic AI (p2).

    The heuristic is the vendored engine AI driven re-entrantly by the engine, so
    only p1 ever receives a pending and ONLY p1's transitions are recorded (p2's
    moves are not produced by `actor` and would corrupt the PPO update)."""
    from fishrl.opponents.heuristic import SEAT, HeuristicMatch

    act = actor_act_fn(actor)
    buf = RolloutBuffer()
    for gi in range(n_games):
        match = HeuristicMatch(stops_mode=stops_mode, max_decisions=max_decisions,
                               profile=profile, text_change_mode=text_change_mode)
        obs = match.reset(seed=base_seed + gi)
        cache = _CriticCache()
        start = len(buf)
        done = False
        guard = 0
        while not done and guard < max_decisions * 6:
            guard += 1
            if int(obs["action_mask"].sum()) == 0:      # not p1's decision / terminal
                break
            crit = cache.get(match.g, match._decisions, match._builder is not None)
            action, logp = act(obs)
            buf.add(_step(SEAT, obs, action, logp, crit))
            obs, _reward, done, _info = match.step(action)
        winner = match.g.result.get("winner")
        _stamp_game(buf, start, winner,
                    truncated=winner is None and match.g.result.get("status") == "ongoing",
                    deckout=_deckout_ended(match.g),
                    first=match.g.first_player, turns=int(match.g.turn_number))
    if critic is not None:
        fill_critic_values(buf, critic)
    return buf


def collect_vs_opponent(learner_actor, opponent, n_games, base_seed, critic=None,
                        max_decisions=2000, learner_seat=None,
                        text_change_mode="guided") -> RolloutBuffer:
    """Rollouts where the LEARNER plays a fixed pool ``opponent`` through the two-seat
    env, recording ONLY the learner's transitions. Seat-balanced: the learner plays p1
    on even games and p2 on odd games unless `learner_seat` pins it.

    ``opponent.kind`` is "random", "attacker" or "self" (a frozen past self acting
    through ``opponent.models.actor``); engine heuristics go through
    ``collect_heuristic_games`` (the engine resolves them on p2)."""
    from fishrl.env.aec_env import FishAEC

    kind = opponent.kind
    if kind.startswith("heuristic"):
        raise ValueError("heuristic opponents (any version) are collected via "
                         "collect_heuristic_games, not collect_vs_opponent")
    learn_act = actor_act_fn(learner_actor)
    rng = np.random.default_rng(base_seed)
    opp_act = attacker_action = None
    if kind == "self":
        opp_act = actor_act_fn(opponent.models.actor)
    elif kind == "attacker":
        from fishrl.opponents.attacker import attacker_action

    buf = RolloutBuffer()
    for gi in range(n_games):
        lseat = learner_seat or ("p1" if gi % 2 == 0 else "p2")
        env = FishAEC(max_decisions=max_decisions, text_change_mode=text_change_mode)
        env.reset(seed=base_seed + gi)
        oseat = "p2" if lseat == "p1" else "p1"
        cache = _CriticCache({lseat: "learner", oseat: "past" if kind == "self" else kind})
        start = len(buf)
        guard = 0
        while env.agents and guard < max_decisions * 6:
            guard += 1
            seat = env.agent_selection
            if env.terminations[seat] or env.truncations[seat]:
                env.step(None)
                continue
            obs = env.observe(seat)
            mask = obs["action_mask"]
            if seat == lseat:
                crit = cache.get(env.g, env.decision_id, env._builder is not None)
                action, logp = learn_act(obs)
                buf.add(_step(seat, obs, action, logp, crit))
            elif kind == "random":
                action = int(rng.choice(np.flatnonzero(mask)))
            elif kind == "attacker":
                action = attacker_action(env.g, seat, mask, rng)
            else:                                          # "self": frozen past policy
                action, _ = opp_act(obs)
            env.step(action)
        # env.winner, NOT g.result: a scenario terminator records its verdict only
        # on the env -- g.result stays "ongoing" and would mislabel a decided game.
        winner = env.winner
        _stamp_game(buf, start, winner,
                    truncated=winner is None and env.g.result.get("status") == "ongoing",
                    deckout=_deckout_ended(env.g),
                    first=env.g.first_player, turns=int(env.g.turn_number))
    if critic is not None:
        fill_critic_values(buf, critic)
    return buf


def collect_games(env, act_fn, n_games, base_seed, critic=None,
                  max_decisions=2000) -> RolloutBuffer:
    """Shared-policy self-play on `env` (a FishAEC or ScenarioEnv): every surfacing
    seat acts through `act_fn` and every transition is recorded."""
    buf = RolloutBuffer()
    for gi in range(n_games):
        env.reset(seed=base_seed + gi)
        scn = getattr(env, "scenario", None)            # a ScenarioEnv's scenario
        cache = _CriticCache(scenario=scn.name if scn is not None else None)
        start = len(buf)
        for agent in env.agent_iter(max_iter=max_decisions * 6):
            if env.terminations[agent] or env.truncations[agent]:
                env.step(None)
                continue
            obs = env.observe(agent)
            crit = cache.get(env.g, env.decision_id, env._builder is not None)
            action, logp = act_fn(obs)
            buf.add(_step(agent, obs, action, logp, crit))
            env.step(action)
        winner = env.winner            # scenario terminator result, or engine winner
        _stamp_game(buf, start, winner,
                    truncated=winner is None and env.g.result.get("status") == "ongoing",
                    deckout=_deckout_ended(env.g),
                    first=env.g.first_player, turns=int(env.g.turn_number))
    if critic is not None:
        fill_critic_values(buf, critic)  # batched, off the hot path
    return buf


def play_spec(spec: dict, actor, member=None, max_decisions: int = 2000,
              text_change_mode: str = "guided") -> RolloutBuffer:
    """Play one game spec (built by the trainer's _pspecs) with `actor`: the one
    dispatch both the serial loop and the collector workers use. `member` is the
    league member for an "opponent" spec (a frozen past self carries its nets)."""
    from fishrl.env.aec_env import FishAEC

    kind = spec["kind"]
    act = actor_act_fn(actor)
    if kind == "self":
        return collect_games(FishAEC(max_decisions=max_decisions,
                                     text_change_mode=text_change_mode),
                             act, 1, spec["seed"], max_decisions=max_decisions)
    if kind == "scenario":
        from fishrl.train.scenarios import ScenarioEnv, get_scenario
        env = ScenarioEnv(get_scenario(spec["name"]), max_decisions=max_decisions,
                          text_change_mode=text_change_mode)
        return collect_games(env, act, 1, spec["seed"], max_decisions=max_decisions)
    if kind == "heuristic":
        return collect_heuristic_games(actor, 1, spec["seed"], max_decisions=max_decisions,
                                       profile=spec["profile"],
                                       text_change_mode=text_change_mode)
    return collect_vs_opponent(actor, member, 1, spec["seed"], max_decisions=max_decisions,
                               learner_seat=spec["lseat"], text_change_mode=text_change_mode)
