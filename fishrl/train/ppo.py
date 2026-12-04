"""PPO update: masked actor and critic, each with its own optimizer and clip.

The two networks share no parameters, so they are fitted by independent loops:

  * actor  -- ``cfg.ppo_epochs`` passes over the CHOICE rows only (steps with more
    than one legal action). Forced steps carry logp 0 and no gradient; leaving
    them out keeps the minibatch, the entropy mean and the clip fraction about the
    decisions the policy actually makes.
  * critic -- ``cfg.critic_epochs`` passes over EVERY row (a forced step still has
    a value target), with the deckout aux head, the td-mix target and the
    mana-payment consistency penalty.

All telemetry is accumulated as device tensors with one host sync at the end;
the gradient-noise-scale probe runs only every ``cfg.gns_every`` iterations.
Forwards run under bf16 autocast on CUDA when ``cfg.amp``; logits and losses are
fp32 (masked_log_softmax casts before masking).
"""
from __future__ import annotations

import contextlib

import numpy as np
import torch

from fishrl.models import device_of
from fishrl.obs.encoder import CRITIC_TURN
from fishrl.train.losses import outcome_bce, ppo_actor_loss


def make_optimizers(actor, critic, cfg):
    return (torch.optim.Adam(actor.parameters(), lr=cfg.lr_actor),
            torch.optim.Adam(critic.parameters(), lr=cfg.lr_critic))


def set_lr(opt_actor, opt_critic, cfg, it: int) -> float:
    """Apply the shared warmup / cosine schedule at iteration `it`; returns the scale."""
    s = cfg.lr_scale(it)
    for g in opt_actor.param_groups:
        g["lr"] = cfg.lr_actor * s
    for g in opt_critic.param_groups:
        g["lr"] = cfg.lr_critic * s
    return s


def _autocast(cfg, dev):
    if cfg.amp and dev.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


_COMPILED: dict = {}


def _fn(module, name: str, cfg):
    """module.<name>, through torch.compile when cfg.compile (cached per module)."""
    f = getattr(module, name)
    if not cfg.compile:
        return f
    key = (id(module), name)
    if key not in _COMPILED:
        # dynamic batch dim: minibatch and consistency-chunk sizes vary every
        # iteration. Matmul shape padding guards on batch-size thresholds (129,
        # 513), so every ragged tail crossing one recompiled (~20 s); off.
        import torch._inductor.config as inductor_config
        inductor_config.shape_padding = False
        _COMPILED[key] = torch.compile(f, dynamic=True)
    return _COMPILED[key]


def _consistency_pairs(batch, dev):
    """(here, next) index pairs of same-seat mana-payment steps within one turn: a
    turn change hides a draw (stochastic), so it is not a consistency pair."""
    nxt = batch["det_next"]
    ok = nxt >= 0
    turn = batch["crit"][:, CRITIC_TURN].cpu()          # columns may live on the device
    here = torch.nonzero(ok).squeeze(-1)
    same = turn[here] == turn[nxt[here]]
    here = here[same]
    return here.to(dev), nxt[here].to(dev)


def ppo_update(batch, actor, critic, opt_actor, opt_critic, cfg, ent_coef: float,
               it: int = 0) -> dict:
    dev = device_of(actor)
    # minibatch permutations are drawn on the device: a per-minibatch index copied
    # up from pageable host memory blocks the host until the GPU queue drains
    gen = torch.Generator(device=dev)
    gen.manual_seed(it)
    zero = torch.zeros((), device=dev)

    # ---- actor: choice rows only --------------------------------------------------
    choice = np.flatnonzero(batch["has_choice"].numpy())
    Ma = len(choice)
    sel = torch.from_numpy(choice)

    def rows(name):                      # index each column on its own device
        col = batch[name]
        return col[sel.to(col.device)].to(dev, non_blocking=True)
    xa, ma, act, old, adv = (rows(k) for k in ("x_act", "mask", "action", "old_logp", "adv"))
    log_probs = _fn(actor, "log_probs", cfg)
    params_a = [p for p in actor.parameters() if p.requires_grad]
    probe = cfg.gns_every > 0 and it % cfg.gns_every == 0
    g_sum = g_sq = None
    g_n = 0
    acc_a = None
    n_a = 0
    for epoch in range(cfg.ppo_epochs):
        perm = torch.randperm(Ma, device=dev, generator=gen)
        for s in range(0, Ma, cfg.minibatch):
            mb = perm[s:s + cfg.minibatch]
            with _autocast(cfg, dev):
                logp_all = log_probs(xa[mb], ma[mb])
            ploss, ent, kl, cf = ppo_actor_loss(logp_all, act[mb], old[mb], adv[mb], cfg.clip)
            loss = ploss - ent_coef * ent
            opt_actor.zero_grad(set_to_none=True)
            loss.backward()
            if probe and epoch == 0:
                with torch.no_grad():
                    flat = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p))
                                      .reshape(-1) for p in params_a])
                    g_sum = flat.clone() if g_sum is None else g_sum.add_(flat)
                    sq = flat.dot(flat)
                    g_sq = sq if g_sq is None else g_sq + sq
                    g_n += 1
            gn = torch.nn.utils.clip_grad_norm_(params_a, cfg.grad_clip_actor)
            opt_actor.step()
            st = torch.stack([ploss.detach(), ent.detach(), kl, cf, gn.detach()])
            acc_a = st if acc_a is None else acc_a + st
            n_a += 1

    # ---- critic: every row ---------------------------------------------------------
    M = batch["crit"].shape[0]
    crit = batch["crit"].to(dev, non_blocking=True)
    y_hard = batch["y_p1"].to(dev, non_blocking=True)
    y = y_hard
    valid = batch["valid"].to(dev, non_blocking=True)
    aux_w = float(cfg.critic_deckout_aux)
    dvalid = batch["deckout_valid"].to(dev, non_blocking=True) if aux_w > 0 else None
    td_mix = float(cfg.critic_td_mix)
    if td_mix > 0:
        soft = (batch["ret_p1"].to(dev).clamp(-1.0, 1.0) + 1.0) * 0.5
        y = (1.0 - td_mix) * y + td_mix * soft
    consist_w = float(cfg.critic_consistency)
    pairs = _consistency_pairs(batch, dev) if consist_w > 0 else None
    n_pairs = int(pairs[0].numel()) if pairs is not None else 0
    fwd = _fn(critic, "forward_with_aux", cfg)
    params_c = [p for p in critic.parameters() if p.requires_grad]
    acc_c = None
    n_c = 0
    n_mb = max(1, -(-M // cfg.minibatch))
    for _epoch in range(cfg.critic_epochs):
        perm = torch.randperm(M, device=dev, generator=gen)
        # consistency pairs ride along in fixed-size chunks of their own shuffle, one
        # chunk per minibatch: static shapes, no per-minibatch host sync
        pperm = torch.randperm(n_pairs, device=dev, generator=gen) if n_pairs else None
        chunk = -(-n_pairs // n_mb) if n_pairs else 0
        for j, s in enumerate(range(0, M, cfg.minibatch)):
            mb = perm[s:s + cfg.minibatch]
            with _autocast(cfg, dev):
                logit, aux_logit = fwd(crit[mb])
            logit, aux_logit = logit.float(), aux_logit.float()
            closs = outcome_bce(logit, y[mb], valid[mb])
            loss = closs
            aux = zero
            if aux_w > 0:
                aux = outcome_bce(aux_logit, y_hard[mb], dvalid[mb])
                loss = loss + aux_w * aux
            consist = zero
            if chunk:
                pc = pperm[j * chunk:(j + 1) * chunk]
                if pc.numel():
                    both = torch.cat([pairs[0][pc], pairs[1][pc]])
                    with _autocast(cfg, dev):
                        lp, _ = fwd(crit[both])
                    p = torch.sigmoid(lp.float())
                    k = pc.numel()
                    consist = ((p[:k] - p[k:]) ** 2).mean()
                    loss = loss + consist_w * consist
            opt_critic.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(params_c, cfg.grad_clip_critic)
            opt_critic.step()
            st = torch.stack([closs.detach(), aux.detach(), consist.detach(), gn.detach()])
            acc_c = st if acc_c is None else acc_c + st
            n_c += 1

    # ---- one host sync ---------------------------------------------------------------
    parts = [acc_a / max(n_a, 1) if acc_a is not None else torch.zeros(5, device=dev),
             acc_c / max(n_c, 1) if acc_c is not None else torch.zeros(4, device=dev)]
    if g_n >= 2:
        parts.append(torch.stack([g_sq / g_n, g_sum.dot(g_sum) / (g_n * g_n)]))
    v = torch.cat(parts).tolist()
    out = {"policy_loss": v[0], "entropy": v[1], "approx_kl": v[2], "clip_frac": v[3],
           "grad_norm_actor": v[4], "critic_loss": v[5], "deckout_aux_loss": v[6],
           "critic_consist_loss": v[7], "grad_norm_critic": v[8],
           "n": n_a, "n_critic": n_c, "choice_rows": Ma, "rows": M,
           "gns_tr_sigma": float("nan"), "gns_g2": float("nan"), "gns_b": float("nan")}
    if g_n >= 2 and Ma > cfg.minibatch:
        e_gb2, gB2 = v[9], v[10]
        b_mb = float(min(cfg.minibatch, Ma))
        tr_sigma = (e_gb2 - gB2) / (1.0 / b_mb - 1.0 / Ma)
        g2 = gB2 - tr_sigma / Ma
        out.update(gns_tr_sigma=tr_sigma, gns_g2=g2,
                   gns_b=(tr_sigma / g2) if g2 > 0 else float("inf"))
    return out
