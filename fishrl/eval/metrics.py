"""Evaluation: critic calibration and win-rates.

Draw convention: every win-rate here counts a drawn or decision-cap-truncated game
as a LOSS for the evaluated agent (numerator = strict wins, denominator = ALL games
played). This holds for ALL anchors -- random, attacker, heuristic, AND frozen-self --
so cross-anchor numbers are comparable and match the best.pt ratchet's semantics.
"""
from __future__ import annotations

import numpy as np
import torch

from fishrl.env.aec_env import FishAEC
from fishrl.models import device_of
from fishrl.models.backbone import token_lengths
from fishrl.obs.encoder import CRITIC_TURN
from fishrl.spaces import action_space as A
from fishrl.train.collector import actor_act_fn, collect_games
from fishrl.train.config import Config

# Per-turn calibration buckets (telemetry): (label, lo, hi) inclusive turn ranges.
TURN_BUCKETS = (("t1_10", 1, 10), ("t11_20", 11, 20), ("t21_30", 21, 30), ("t31p", 31, 999))
TURN_MAX = 40        # per-turn telemetry: turns 1..TURN_MAX-1 individually, TURN_MAX+ pooled


def collect_eval_batch(models, n_games=8, seed=10_000, max_decisions=2000,
                       text_change_mode="guided"):
    env = FishAEC(max_decisions=max_decisions, text_change_mode=text_change_mode)
    buf = collect_games(env, actor_act_fn(models.actor), n_games, seed,
                        critic=models.critic, max_decisions=max_decisions)
    cfg = Config()
    return buf.compute(cfg.gamma, cfg.lam)


def critic_metrics(batch) -> dict:
    """Calibration of the critic on a batch, from the values fill_critic_values
    already computed with THIS (pre-update) critic: value = sign * (2p - 1), so
    p = (sign * value + 1) / 2 -- no second forward. Adds per-turn buckets and the
    deterministic-transition jump |V(s') - V(s)| over mana-payment pairs (nothing
    stochastic happens across such a pair, so a calibrated V should barely move)."""
    keep = batch["valid"] > 0
    y = batch["y_p1"][keep]
    if y.numel() == 0:
        return {"n": 0}
    cp = ((batch["seat_sign"][keep] * batch["value"][keep]) + 1.0) * 0.5
    sq = (cp - y) ** 2
    hit = ((cp > 0.5).float() == y).float()
    out = {"n": int(y.numel()), "critic_acc": float(hit.mean()), "critic_brier": float(sq.mean())}
    turn = torch.round(batch["crit"][:, CRITIC_TURN].float().cpu()[keep] * 40.0)
    bsum = {}
    for label, lo, hi in TURN_BUCKETS:
        s = (turn >= lo) & (turn <= hi)
        n_b = int(s.sum())
        out[f"critic_n_{label}"] = n_b
        out[f"critic_brier_{label}"] = float(sq[s].mean()) if n_b else float("nan")
        out[f"critic_acc_{label}"] = float(hit[s].mean()) if n_b else float("nan")
        bsum[label] = (n_b, float(sq[s].sum()), float(hit[s].sum()))
    # turn-by-turn: index t-1 for turns 1..TURN_MAX-1, the last slot pools TURN_MAX+
    tb = turn.clamp(1, TURN_MAX).long() - 1
    n_t = torch.bincount(tb, minlength=TURN_MAX).float()
    sq_t = torch.bincount(tb, weights=sq, minlength=TURN_MAX)
    hit_t = torch.bincount(tb, weights=hit, minlength=TURN_MAX)
    out["critic_turn"] = {
        "n": [int(v) for v in n_t.tolist()],
        "brier": [round(float(b / c), 4) if c > 0 else None for b, c in zip(sq_t, n_t)],
        "acc": [round(float(h / c), 4) if c > 0 else None for h, c in zip(hit_t, n_t)],
    }
    # raw sums for WINDOW aggregation (train_loop folds them through calib_from_sums):
    # decisions within a game share the outcome, so per-batch by-turn cells streak
    out["_calib_sums"] = {
        "turn": (out["critic_turn"]["n"], [float(v) for v in sq_t.tolist()],
                 [float(v) for v in hit_t.tolist()]),
        "bucket": bsum,
    }
    nxt = batch.get("det_next")
    out.update(critic_jump_n=0, critic_jump_mean=float("nan"), critic_jump_p90=float("nan"))
    if nxt is not None:
        pos = torch.full((keep.numel(),), -1, dtype=torch.long)
        pos[keep] = torch.arange(int(keep.sum()))
        src = torch.nonzero(keep & (nxt >= 0)).flatten()
        dst = nxt[src]
        ok = pos[dst] >= 0
        a, bpos = pos[src[ok]], pos[dst[ok]]
        same_turn = turn[a] == turn[bpos]
        a, bpos = a[same_turn], bpos[same_turn]
        if a.numel():
            jump = (cp[bpos] - cp[a]).abs()
            out["critic_jump_n"] = int(jump.numel())
            out["critic_jump_mean"] = float(jump.mean())
            out["critic_jump_p90"] = float(torch.quantile(jump, 0.9))
            out["_jump_sums"] = (int(jump.numel()), float(jump.sum()),
                                 torch.histc(jump, bins=1000, min=0.0, max=1.0).numpy())
    return out


def calib_from_sums(turn_sums, bucket_sums) -> dict:
    """Fold accumulated _calib_sums (added element-wise over any number of batches)
    back into the by-turn report keys: the critic_turn arrays plus the TURN_BUCKETS
    keys. Same definitions as the per-batch path -- a single batch's sums reproduce
    estimator_metrics' own numbers (bucket sums are kept separately because turn-0
    pre-game decisions pool into slot 1 but are outside every bucket)."""
    n_t, sq_t, hit_t = turn_sums
    # Overall fold across every turn cell (turn-0 pools into slot 1, TURN_MAX+
    # into the last slot, so the cells partition ALL scored decisions): the
    # window-pooled headline. One batch's ~360 games give only ~360-400
    # effective samples for acc/brier -- decisions within a game share the
    # outcome (ICC ~0.96) -- so the last-batch headline flickered +-2pp; the
    # window pools every batch scored this report (~50k games, 2026-08-29).
    n_all = float(sum(n_t))
    out = {"n": int(n_all),
           "critic_acc": float(sum(hit_t) / n_all) if n_all else float("nan"),
           "critic_brier": float(sum(sq_t) / n_all) if n_all else float("nan"),
           "critic_turn": {
        "n": [int(v) for v in n_t],
        "brier": [round(float(s / c), 4) if c > 0 else None for s, c in zip(sq_t, n_t)],
        "acc": [round(float(h / c), 4) if c > 0 else None for h, c in zip(hit_t, n_t)],
    }}
    for label, _lo, _hi in TURN_BUCKETS:
        n_b, sq_b, hit_b = bucket_sums[label]
        out[f"critic_n_{label}"] = int(n_b)
        out[f"critic_brier_{label}"] = float(sq_b / n_b) if n_b else float("nan")
        out[f"critic_acc_{label}"] = float(hit_b / n_b) if n_b else float("nan")
    return out


def jump_from_sums(n: int, total: float, hist) -> dict:
    """Fold accumulated _jump_sums (n / sum / 1000-bin histogram over [0,1],
    added element-wise across batches) into the critic_jump keys. The p90 is
    the upper edge of the bin where the cumulative count crosses 0.9n --
    exact to one bin width (0.001)."""
    import numpy as np
    if not n:
        return {"critic_jump_n": 0, "critic_jump_mean": float("nan"),
                "critic_jump_p90": float("nan")}
    c = np.cumsum(np.asarray(hist))
    k = int(np.searchsorted(c, 0.9 * n))
    return {"critic_jump_n": int(n), "critic_jump_mean": float(total / n),
            "critic_jump_p90": float((k + 1) / len(c))}


def act_from_actor(actor, obs, greedy: bool = False) -> int:
    """Sample (default) or greedily pick a legal action. Sampling is the right
    default: greedy argmax of a high-entropy masked policy is degenerate (it
    deterministically repeats one action -- usually a no-op pass -- and loses)."""
    legal = np.flatnonzero(obs["action_mask"])
    if len(legal) == 1:                                  # forced: no forward
        return int(legal[0])
    dev = device_of(actor)
    x = torch.as_tensor(obs["observation"], dtype=torch.float32).unsqueeze(0).to(dev)
    m = torch.as_tensor(obs["action_mask"], dtype=torch.float32).unsqueeze(0).to(dev)
    with torch.no_grad():
        logp = actor.log_probs(x, m, max(1, int(token_lengths(x)[0])))[0]
    if greedy:
        return int(torch.argmax(logp))
    return int(torch.multinomial(logp.exp(), 1))


def _play(env, act_for_seat, max_decisions: int):
    """Drive one reset FishAEC to the end; act_for_seat(seat, obs) -> action."""
    guard = 0
    while env.agents and guard < max_decisions * 6:
        guard += 1
        seat = env.agent_selection
        if env.terminations[seat] or env.truncations[seat]:
            env.step(None)
            continue
        env.step(act_for_seat(seat, env.observe(seat)))
    return env.winner


def winrate_vs_random(models, n_games=20, seed=0, max_decisions=2000,
                      text_change_mode="guided") -> float:
    rng = np.random.default_rng(seed)
    wins = 0
    for i in range(n_games):
        env = FishAEC(max_decisions=max_decisions, text_change_mode=text_change_mode)
        env.reset(seed=seed + i)
        w = _play(env, lambda seat, obs: (act_from_actor(models.actor, obs) if seat == "p1"
                                          else int(rng.choice(np.flatnonzero(obs["action_mask"])))),
                  max_decisions)
        wins += int(w == "p1")
    return wins / n_games


def winrate_vs_attacker(models, n_games=40, seed=0, max_decisions=2000,
                        text_change_mode="guided") -> float:
    """Win-rate of the trained agent vs the scripted attacker opponent, seat-balanced
    (the agent plays p1 half the games and p2 the other half to cancel first-player
    bias). A fixed, transitive anchor in the agents' own skill band."""
    from fishrl.opponents.attacker import attacker_action
    rng = np.random.default_rng(seed)
    wins = 0
    for i in range(n_games):
        agent_seat = "p1" if i % 2 == 0 else "p2"
        env = FishAEC(max_decisions=max_decisions, text_change_mode=text_change_mode)
        env.reset(seed=seed + i)
        w = _play(env, lambda seat, obs: (act_from_actor(models.actor, obs) if seat == agent_seat
                                          else attacker_action(env.g, seat, obs["action_mask"], rng)),
                  max_decisions)
        wins += int(w == agent_seat)
    return wins / n_games


def _match_models(mA, mB, n_games, base_seed, max_decisions=2000, text_change_mode="guided"):
    """A as p1, B as p2. Returns (A_wins, B_wins)."""
    aw = bw = 0
    for gi in range(n_games):
        env = FishAEC(max_decisions=max_decisions, text_change_mode=text_change_mode)
        env.reset(seed=base_seed + gi)
        w = _play(env, lambda seat, obs: act_from_actor((mA if seat == "p1" else mB).actor, obs),
                  max_decisions)
        aw += int(w == "p1")
        bw += int(w == "p2")
    return aw, bw


def winrate_vs_frozen(models, frozen, n_games=40, seed=500_000, max_decisions=2000,
                      text_change_mode="guided") -> float:
    """Seat-balanced win-rate of `models` vs a frozen snapshot `frozen` (a holder
    with `.actor`) -- the agent against an earlier self. Draws/truncations count as
    losses for `models` (the module-wide convention)."""
    half = max(1, n_games // 2)
    mw1, _ = _match_models(models, frozen, half, seed, max_decisions, text_change_mode)
    _, mw2 = _match_models(frozen, models, half, seed + 10_000, max_decisions, text_change_mode)
    return (mw1 + mw2) / (2 * half)


def winrate_vs_heuristic(models, n_games=20, seed=0, max_decisions=2000,
                         profile="heuristic", text_change_mode="guided") -> float:
    """The trained actor (p1) vs the engine heuristic AI (p2). `profile` picks the
    AI version: "heuristic" (v1.0, the standard anchor) or a versioned line."""
    from fishrl.opponents.heuristic import HeuristicMatch
    wins = 0
    for i in range(n_games):
        m = HeuristicMatch(max_decisions=max_decisions, profile=profile,
                           text_change_mode=text_change_mode)
        obs = m.reset(seed=seed + i)
        done, r, guard = False, 0.0, 0
        while not done and guard < max_decisions * 6:
            guard += 1
            obs, r, done, _ = m.step(act_from_actor(models.actor, obs))
        wins += int(r > 0)
    return wins / n_games


def panel_winrates(models, frozen=None, n_games=30, max_decisions=2000,
                   text_change_mode="guided") -> dict:
    """Win-rates against the standard anchors in one call: frozen-self (optional),
    random, scripted attacker, and the engine heuristics. Fixed per-opponent eval
    seeds keep the numbers comparable across reports."""
    kw = dict(n_games=n_games, max_decisions=max_decisions, text_change_mode=text_change_mode)
    out = {
        "random": winrate_vs_random(models, seed=800_000, **kw),
        "attacker": winrate_vs_attacker(models, seed=700_000, **kw),
        "heuristic": winrate_vs_heuristic(models, seed=900_000, **kw),
        "heuristic11": winrate_vs_heuristic(models, seed=950_000, profile="heuristic_1_1", **kw),
        "heuristic12": winrate_vs_heuristic(models, seed=960_000, profile="heuristic_1_2", **kw),
        "heuristic13": winrate_vs_heuristic(models, seed=970_000, profile="heuristic_1_3", **kw),
    }
    if frozen is not None:
        out["frozen"] = winrate_vs_frozen(models, frozen, seed=500_000, **kw)
    return out


def seat_diag_counts(models, n_games=100, seed=100, max_decisions=2000,
                     text_change_mode="guided") -> dict:
    """Raw integer counters for the seat / play-draw decomposition over `n_games`
    mirror self-play games (both seats the SAME policy). Split-friendly: sum the
    counters across chunks, then call `seat_diag_rates`."""
    c = {"p1_wins": 0, "p2_wins": 0, "play_wins": 0, "draw_wins": 0,
         "choose_first": 0, "choose_total": 0, "fp_p1": 0, "decided": 0, "games": 0}
    first = A.aid("PLAY_ORDER", 0)
    for gi in range(n_games):
        env = FishAEC(max_decisions=max_decisions, text_change_mode=text_change_mode)
        env.reset(seed=seed + gi)

        def act(seat, obs):
            a = act_from_actor(models.actor, obs)
            pend = env.g.pending
            if pend is not None and pend.type == "choose_play_order":
                c["choose_total"] += 1
                c["choose_first"] += int(a == first)
            return a
        winner = _play(env, act, max_decisions)
        c["games"] += 1
        c["fp_p1"] += int(env.g.first_player == "p1")
        if winner in ("p1", "p2"):
            c["decided"] += 1
            c[f"{winner}_wins"] += 1
            c["play_wins" if winner == env.g.first_player else "draw_wins"] += 1
    return c


def seat_diag_rates(c: dict) -> dict:
    """Turn summed `seat_diag_counts` counters into interpretable rates."""
    d = max(c.get("decided", 0), 1)
    ct = c.get("choose_total", 0)
    return {
        "seat_p1_wr": c["p1_wins"] / d,
        "seat_p2_wr": c["p2_wins"] / d,
        "play_wr": c["play_wins"] / d,
        "draw_wr": c["draw_wins"] / d,
        "choose_first_frac": (c["choose_first"] / ct) if ct else float("nan"),
        "first_player_p1_frac": c["fp_p1"] / max(c.get("games", 0), 1),
        "decided": c.get("decided", 0), "n_games": c.get("games", 0),
    }


def selfplay_seat_diagnostics(models, n_games=200, seed=100, max_decisions=2000,
                              text_change_mode="guided") -> dict:
    """Decompose the mirror-self-play win-rate into SEAT (p1/p2) and PLAY/DRAW. Both
    seats are driven by the SAME policy, so a gap is a LEARNED asymmetry."""
    return seat_diag_rates(seat_diag_counts(models, n_games=n_games, seed=seed,
                                            max_decisions=max_decisions,
                                            text_change_mode=text_change_mode))
