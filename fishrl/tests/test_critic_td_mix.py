"""critic_td_mix: bootstrapped soft labels for the critic + the deterministic-transition
jump telemetry (ret_p1 / det_next batch keys)."""
from __future__ import annotations

import copy

import numpy as np
import torch

from fishrl.data.buffer import OBS_DTYPE, RolloutBuffer, Step
from fishrl.eval.metrics import critic_metrics
from fishrl.obs.encoder import CRITIC_DIM, CRITIC_TURN, OBS_DIM, OBS_IN_PAY
from fishrl.train.advantages import gae
from fishrl.train.ppo import make_optimizers, ppo_update
from fishrl.train.train_loop import build_models
from fishrl.tests.test_critic_epochs import _batch, _cfg


def _step(seat, value, winner, gid=0, pay=True):
    x = np.zeros(OBS_DIM, dtype=OBS_DTYPE)
    x[OBS_IN_PAY] = 1.0 if pay else 0.0                      # a mana-payment decision
    return Step(seat=seat, x_act=x, mask=np.ones(2, dtype=np.int8), action=0, logp=0.0,
                value=value, crit=np.zeros(3, dtype=OBS_DTYPE), winner=winner, game_id=gid)


def test_buffer_ret_p1_and_det_next():
    buf = RolloutBuffer()
    # game 0: p1, p1, p2, p1  (p2 wins) ; game 1: p2, p2 (p1 wins)
    seq = [("p1", 0.2, "p2", 0), ("p1", 0.1, "p2", 0), ("p2", -0.1, "p2", 0), ("p1", 0.0, "p2", 0),
           ("p2", 0.3, "p1", 1), ("p2", 0.2, "p1", 1)]
    for s, v, w, g in seq:
        buf.add(_step(s, v, w, g))
    b = buf.compute(0.99, 0.9)
    # det_next: same game, same seat, adjacent rows, and a mana-payment step here
    assert b["det_next"].tolist() == [1, -1, -1, -1, 5, -1]
    buf.steps[0].x_act[OBS_IN_PAY] = 0.0                     # not paying a cost: no pair
    assert buf.compute(0.99, 0.9)["det_next"].tolist() == [-1, -1, -1, -1, 5, -1]
    # ret_p1 = seat sign * lambda-return, independent of the p1 weight / normalisation
    _, r0 = gae(np.array([0.2, 0.1, 0.0], np.float32), np.array([0, 0, -1.0], np.float32), 0.99, 0.9)
    _, r2 = gae(np.array([-0.1], np.float32), np.array([1.0], np.float32), 0.99, 0.9)     # p2 frame: p2 won
    _, r1 = gae(np.array([0.3, 0.2], np.float32), np.array([0, -1.0], np.float32), 0.99, 0.9)  # p2 frame: p1 won
    exp = [r0[0], r0[1], -r2[0], r0[2], -r1[0], -r1[1]]
    assert np.allclose(b["ret_p1"].numpy(), exp, atol=1e-6)
    b2 = buf.compute(0.99, 0.9, p1_adv_weight=2.0)
    assert torch.equal(b2["ret_p1"], b["ret_p1"])


def test_td_mix_changes_critic_target_only_when_set():
    torch.manual_seed(0)
    m0 = build_models(_cfg(critic_td_mix=0.0))
    batch = _batch(m0)
    batch["ret_p1"] = torch.linspace(-1, 1, batch["y_p1"].numel())
    results = []
    for mix in (0.0, 0.5):
        cfg = _cfg(critic_td_mix=mix, critic_epochs=1)
        torch.manual_seed(0)
        m = build_models(cfg)
        ppo_update(batch, m.actor, m.critic, *make_optimizers(m.actor, m.critic, cfg), cfg, 0.01)
        results.append(copy.deepcopy(m.critic.state_dict()))
    # same init + same batch, so the critics differ iff the soft label moved the loss
    diff = max(float((results[0][k] - results[1][k]).abs().max()) for k in results[0])
    assert diff > 0.0
    # mix == 0 never reads ret_p1: identical whether or not it is in the batch
    cfg = _cfg(critic_td_mix=0.0, critic_epochs=1)
    torch.manual_seed(0)
    m = build_models(cfg)
    b_no = {k: v for k, v in batch.items() if k != "ret_p1"}
    ppo_update(b_no, m.actor, m.critic, *make_optimizers(m.actor, m.critic, cfg), cfg, 0.01)
    for k in results[0]:
        assert torch.equal(results[0][k], m.critic.state_dict()[k])


def test_jump_metric_pairs():
    n = 6
    crit = torch.zeros(n, CRITIC_DIM)
    crit[:, CRITIC_TURN] = torch.tensor([3, 3, 3, 4, 7, 7]) / 40.0
    p = torch.tensor([0.2, 0.5, 0.45, 0.9, 0.3, 0.6])
    sign = torch.tensor([1.0, 1.0, -1.0, -1.0, 1.0, 1.0])
    det_next = torch.tensor([1, 2, -1, -1, 5, -1])
    valid = torch.tensor([1, 1, 1, 1, 1, 0], dtype=torch.float32)  # row 5 invalid -> pair (4,5) dropped
    batch = {"valid": valid, "y_p1": torch.ones(n), "crit": crit, "seat_sign": sign,
             "value": sign * (2.0 * p - 1.0), "det_next": det_next}
    est = critic_metrics(batch)
    assert est["critic_jump_n"] == 2                                 # (0,1) and (1,2); (2,3) not a pair
    exp = ((p[1] - p[0]).abs() + (p[2] - p[1]).abs()) / 2
    assert abs(est["critic_jump_mean"] - float(exp)) < 1e-6
    # a cross-turn pair is excluded
    crit[:, CRITIC_TURN] = torch.tensor([3, 4, 4, 4, 7, 7]) / 40.0
    est = critic_metrics(batch)
    assert est["critic_jump_n"] == 1


def test_consistency_penalty_pulls_pairs_together():
    """Same init, same batch, same steps: with the penalty on, the paired values end
    closer together than without it."""
    def run(weight):
        cfg = _cfg(critic_consistency=weight, critic_epochs=1, lr_critic=1e-2)
        torch.manual_seed(0)
        m = build_models(cfg)
        batch = _batch(m)
        n = batch["y_p1"].numel()
        batch["crit"][:, CRITIC_TURN] = 0.25                    # all same turn
        batch["y_p1"][1], batch["y_p1"][3] = 1.0 - batch["y_p1"][0], 1.0 - batch["y_p1"][2]
        det = torch.full((n,), -1, dtype=torch.long); det[0] = 1; det[2] = 3
        batch["det_next"] = det
        opts = make_optimizers(m.actor, m.critic, cfg)
        for _ in range(5):
            st = ppo_update(batch, m.actor, m.critic, *opts, cfg, 0.01)
        with torch.no_grad():
            p = m.critic.p1_winprob(batch["crit"])
        return float((p[0] - p[1]).abs() + (p[2] - p[3]).abs()), st, m, batch, opts, cfg

    gap_off, st_off, *_ = run(0.0)
    gap_on, st_on, m, batch, opts, cfg = run(5.0)
    assert st_off["critic_consist_loss"] == 0.0 and st_on["critic_consist_loss"] > 0.0
    assert gap_on < gap_off
    # cross-turn pair is excluded from the penalty (no pairs -> loss exactly 0)
    batch["crit"][1, CRITIC_TURN] = 0.5; batch["crit"][3, CRITIC_TURN] = 0.5
    st = ppo_update(batch, m.actor, m.critic, *opts, cfg, 0.01)
    assert st["critic_consist_loss"] == 0.0
