"""Phase-0 warmup: fit the critic on random self-play before PPO starts, so the
first advantages are computed against a non-garbage baseline."""
from __future__ import annotations

import numpy as np
import torch

from fishrl.env.aec_env import FishAEC
from fishrl.models import device_of
from fishrl.train.collector import collect_games, random_act_fn
from fishrl.train.losses import outcome_bce


def warmup(critic, cfg, seed: int = 0) -> dict:
    if cfg.warmup_games <= 0:
        return {"skipped": "warmup_games=0"}
    rng = np.random.default_rng(seed)
    env = FishAEC(max_decisions=cfg.max_decisions, text_change_mode=cfg.text_change_mode)
    buf = collect_games(env, random_act_fn(rng), cfg.warmup_games, seed,
                        max_decisions=cfg.max_decisions)
    batch = buf.compute(cfg.gamma, cfg.lam)
    M = batch["crit"].shape[0]
    dev = device_of(critic)
    opt = torch.optim.Adam(critic.parameters(), lr=cfg.lr_critic)
    idx = np.arange(M)
    last = float("nan")
    for _ in range(cfg.warmup_epochs):
        rng.shuffle(idx)
        for s in range(0, M, cfg.minibatch):
            mb = torch.from_numpy(idx[s:s + cfg.minibatch])
            feat = batch["crit"][mb].to(dev)
            cl = outcome_bce(critic(feat).float(), batch["y_p1"][mb].to(dev),
                             batch["valid"][mb].to(dev))
            opt.zero_grad(set_to_none=True)
            cl.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), cfg.grad_clip_critic)
            opt.step()
            last = cl.detach().item()
    return {"transitions": M, "critic": last}
