"""critic_epochs: the critic's passes over each batch are counted independently of
the actor's ppo_epochs (separate loops, separate optimisers); plus the critic
calibration metrics and their window aggregation."""
from __future__ import annotations

import copy

import torch

from fishrl.eval.metrics import TURN_BUCKETS, calib_from_sums, critic_metrics
from fishrl.obs.encoder import CRITIC_DIM, CRITIC_TURN, INDEX_DIM, OBS_DIM, OBS_INDEX
from fishrl.spaces import action_space as A
from fishrl.train.config import Config
from fishrl.train.ppo import make_optimizers, ppo_update
from fishrl.train.train_loop import build_models


def _cfg(**kw):
    base = dict(d_model=32, tf_layers=1, tf_heads=2, ctx_dim=64, critic_hidden=(32, 32),
                device="cpu", minibatch=8, ppo_epochs=3, amp=False, gns_every=0)
    return Config(**(base | kw))


def _batch(m, n=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    mask = torch.zeros(n, A.N); mask[:, :5] = 1.0
    x = torch.rand(n, OBS_DIM, generator=g)
    x[:, OBS_INDEX:OBS_INDEX + INDEX_DIM] = -1.0          # no slot-indexed tokens
    with torch.no_grad():
        logp = m.actor.log_probs(x, mask)
    action = torch.randint(0, 5, (n,), generator=g)
    return {"x_act": x, "mask": mask, "action": action,
            "old_logp": logp.gather(1, action[:, None]).squeeze(1),
            "adv": torch.randn(n, generator=g), "has_choice": torch.ones(n, dtype=torch.bool),
            "crit": torch.rand(n, CRITIC_DIM, generator=g),
            "y_p1": (torch.rand(n, generator=g) > 0.5).float(), "valid": torch.ones(n),
            "deckout_valid": torch.zeros(n),
            "det_next": torch.full((n,), -1, dtype=torch.long)}


def _run(cfg):
    torch.manual_seed(0)
    m = build_models(cfg)
    batch = _batch(m)
    opt_a, opt_c = make_optimizers(m.actor, m.critic, cfg)
    before = copy.deepcopy(m.critic.state_dict())
    stats = ppo_update(batch, m.actor, m.critic, opt_a, opt_c, cfg, 0.01)
    return m, before, stats


def test_critic_epochs_counts_critic_passes_independently_of_the_actor():
    _, _, s_all = _run(_cfg(critic_epochs=3))
    assert s_all["n"] == 6 and s_all["n_critic"] == 6          # 3 passes x 2 minibatches each
    _, _, s_more = _run(_cfg(critic_epochs=3, ppo_epochs=1))
    assert s_more["n"] == 2 and s_more["n_critic"] == 6        # critic not capped by the actor
    m, before, s_one = _run(_cfg(critic_epochs=1))
    assert s_one["n"] == 6 and s_one["n_critic"] == 2          # actor all, critic first epoch
    assert s_one["critic_loss"] > 0.0
    assert any(not torch.equal(before[k], v) for k, v in m.critic.state_dict().items())


def test_default_fits_the_critic_once():
    assert Config().critic_epochs == 1


def _calib_batch(turns, seed=0):
    g = torch.Generator().manual_seed(seed)
    n = len(turns)
    crit = torch.zeros(n, CRITIC_DIM)
    crit[:, CRITIC_TURN] = torch.tensor(turns, dtype=torch.float32) / 40.0
    p = torch.rand(n, generator=g)
    sign = torch.where(torch.rand(n, generator=g) > 0.5, 1.0, -1.0)
    return {"valid": torch.ones(n), "y_p1": (torch.rand(n, generator=g) > 0.5).float(),
            "crit": crit, "seat_sign": sign, "value": sign * (2.0 * p - 1.0)}


def test_critic_metrics_per_turn_buckets():
    """Per-turn calibration buckets come off the critic values already in the batch,
    keyed on the turn/40 float in the critic globals."""
    n = 40
    est = critic_metrics(_calib_batch([1, 5, 12, 25, 40] * 8))
    assert est["critic_n_t1_10"] == 16 and est["critic_n_t11_20"] == 8 and est["critic_n_t21_30"] == 8 and est["critic_n_t31p"] == 8
    tot = sum(est[f"critic_n_{lbl}"] * est[f"critic_brier_{lbl}"] for lbl, _, _ in TURN_BUCKETS) / n
    assert abs(tot - est["critic_brier"]) < 1e-5
    ct = est["critic_turn"]
    assert len(ct["n"]) == 40 and ct["n"][0] == 8 and ct["n"][4] == 8 and ct["n"][11] == 8 and ct["n"][39] == 8
    assert ct["n"][1] == 0 and ct["brier"][1] is None
    assert abs(sum(ct["n"][i] * ct["brier"][i] for i in range(40) if ct["n"][i]) / n - est["critic_brier"]) < 1e-3


def test_jump_from_sums_reproduces_quantiles():
    """Window |dV| aggregation (2026-08-29): the 1000-bin histogram fold gives the
    mean exactly and any quantile to one bin width; empty windows come back NaN."""
    import numpy as np
    from fishrl.eval.metrics import jump_from_sums
    rng = np.random.default_rng(0)
    j = rng.uniform(0.0, 0.2, size=5000)                 # realistic |dV| scale
    hist = torch.histc(torch.tensor(j, dtype=torch.float32), bins=1000,
                       min=0.0, max=1.0).numpy()
    out = jump_from_sums(len(j), float(j.sum()), hist)
    assert out["critic_jump_n"] == 5000
    assert abs(out["critic_jump_mean"] - j.mean()) < 1e-6
    assert abs(out["critic_jump_p90"] - np.quantile(j, 0.9)) < 2e-3
    # summing a window with itself doubles n and moves neither statistic
    two = jump_from_sums(2 * len(j), 2 * float(j.sum()), hist * 2)
    assert two["critic_jump_n"] == 10000
    assert abs(two["critic_jump_mean"] - out["critic_jump_mean"]) < 1e-9
    assert two["critic_jump_p90"] == out["critic_jump_p90"]
    empty = jump_from_sums(0, 0.0, np.zeros(1000))
    assert empty["critic_jump_n"] == 0
    assert empty["critic_jump_mean"] != empty["critic_jump_mean"]  # NaN


def test_calib_from_sums_matches_per_batch():
    """Window aggregation: folding one batch's _calib_sums through calib_from_sums
    reproduces the per-batch by-turn keys exactly; summing the batch with itself
    doubles every n and leaves every mean unchanged."""
    import numpy as np
    n = 45
    # includes turn-0 pre-game decisions: in slot 1 of critic_turn, outside every bucket
    est = critic_metrics(_calib_batch([0, 1, 5, 12, 25, 40, 3, 17, 33] * 5))
    cs = est["_calib_sums"]
    one = calib_from_sums(np.asarray(cs["turn"]), cs["bucket"])
    assert one["critic_turn"] == est["critic_turn"]
    # the window-pooled HEADLINE (2026-08-29): one batch's fold reproduces the
    # per-batch acc/brier exactly (turn cells partition all scored decisions)
    assert one["n"] == est["n"] == n
    assert abs(one["critic_acc"] - est["critic_acc"]) < 1e-6
    assert abs(one["critic_brier"] - est["critic_brier"]) < 1e-6
    for lbl, _lo, _hi in TURN_BUCKETS:
        assert one[f"critic_n_{lbl}"] == est[f"critic_n_{lbl}"]
        assert abs(one[f"critic_brier_{lbl}"] - est[f"critic_brier_{lbl}"]) < 1e-6
        assert abs(one[f"critic_acc_{lbl}"] - est[f"critic_acc_{lbl}"]) < 1e-6
    # turn-0 rows pool into slot 1 but are outside the buckets
    assert est["critic_turn"]["n"][0] == 10 and est["critic_n_t1_10"] == 15
    two = calib_from_sums(np.asarray(cs["turn"]) * 2,
                          {k: np.asarray(v) * 2 for k, v in cs["bucket"].items()})
    assert two["critic_turn"]["n"] == [2 * v for v in est["critic_turn"]["n"]]
    assert two["critic_turn"]["brier"] == est["critic_turn"]["brier"]
    assert two["n"] == 2 * n
    assert abs(two["critic_acc"] - est["critic_acc"]) < 1e-6
    assert abs(two["critic_brier"] - est["critic_brier"]) < 1e-6
    for lbl, _lo, _hi in TURN_BUCKETS:
        assert two[f"critic_n_{lbl}"] == 2 * est[f"critic_n_{lbl}"]
        assert abs(two[f"critic_brier_{lbl}"] - est[f"critic_brier_{lbl}"]) < 1e-6


def test_a_non_finite_gradient_is_dropped_not_applied():
    """One overflowing advantage makes the whole minibatch's actor gradient NaN. That
    step is skipped: the actor's weights stay as they were (and finite), the other
    minibatch and the critic still train, and the count is reported."""
    cfg = _cfg(ppo_epochs=1, critic_epochs=1, minibatch=8)
    torch.manual_seed(0)
    m = build_models(cfg)
    batch = _batch(m)
    batch["adv"][3] = float("inf")
    opt_a, opt_c = make_optimizers(m.actor, m.critic, cfg)
    stats = ppo_update(batch, m.actor, m.critic, opt_a, opt_c, cfg, 0.01)
    assert stats["dropped_steps"] == 1 and stats["n"] == 1 and stats["n_critic"] == 2
    assert all(torch.isfinite(p).all() for p in m.actor.parameters())
    assert all(map(lambda v: v == v, (stats["policy_loss"], stats["grad_norm_actor"])))
