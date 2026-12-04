"""PPO update: masked actor and critic, each with its own optimizer and clip.

The two networks share no parameters, so they are fitted by independent loops:

  * actor  -- ``cfg.ppo_epochs`` passes over the CHOICE rows only (steps with more
    than one legal action). Forced steps carry logp 0 and no gradient; leaving
    them out keeps the minibatch, the entropy mean and the clip fraction about the
    decisions the policy actually makes.
  * critic -- ``cfg.critic_epochs`` passes over EVERY row (a forced step still has
    a value target), with the deckout aux head and the mana-payment consistency
    penalty (its pairs ride in the same forward as the minibatch).

All telemetry is accumulated as device tensors with one host sync at the end;
the gradient-noise-scale probe runs only every ``cfg.gns_every`` iterations.
Forwards run under bf16 autocast on CUDA when ``cfg.amp``; logits and losses are
fp32 (masked_log_softmax casts before masking).
"""
from __future__ import annotations

import contextlib
import weakref

import numpy as np
import torch

from fishrl.models import device_of
from fishrl.models.backbone import token_lengths
from fishrl.obs import encoder as E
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


# module -> {name: compiled fn}; weak keys, so a new module at a freed module's
# address never picks up the dead one's compiled closure (an id() key could)
_COMPILED: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


def _fn(module, name: str, cfg):
    """module.<name>, through torch.compile when cfg.compile (cached per module)."""
    f = getattr(module, name)
    if not cfg.compile:
        return f
    cache = _COMPILED.setdefault(module, {})
    if name not in cache:
        # dynamic batch dim: minibatch sizes (and the consistency pairs riding
        # along) vary every iteration, and each token-bucket width compiles once.
        # Matmul shape padding guards on batch-size thresholds (129, 513), so a
        # size crossing one recompiled (~20 s); off.
        import torch._inductor.config as inductor_config
        inductor_config.shape_padding = False
        cache[name] = torch.compile(f, dynamic=True)
    return cache[name]


def _groups(lengths: np.ndarray, buckets: tuple, minibatch: int) -> list:
    """Rows grouped by token-length bucket: [(width, row indices), ...], narrowest
    first. A bucket with under half a minibatch of rows joins the next wider one (a
    wider width is always exact), so no group is a sliver."""
    widths = sorted({int(w) for w in buckets if w < E.T_CARD}) + [E.T_CARD]
    bid = np.searchsorted(np.asarray(widths), lengths, side="left")
    out, carry = [], np.zeros(0, dtype=np.int64)
    for b, w in enumerate(widths):
        idx = np.concatenate([carry, np.flatnonzero(bid == b)])
        if len(idx) < minibatch // 2 and b < len(widths) - 1:
            carry = idx
            continue
        carry = np.zeros(0, dtype=np.int64)
        if len(idx):
            out.append((w, idx))
    return out


def _split(idx: torch.Tensor, minibatch: int, gen) -> list:
    """A device shuffle of `idx` cut into round(n / minibatch) near-equal parts (sizes
    known on the host: no sync)."""
    k = max(1, round(idx.numel() / minibatch))
    perm = idx[torch.randperm(idx.numel(), device=idx.device, generator=gen)]
    return list(torch.tensor_split(perm, k))


def _consistency_pairs(det_next: np.ndarray, turn: np.ndarray) -> tuple:
    """(here, next) host index pairs of same-seat mana-payment steps within one turn:
    a turn change hides a draw (stochastic), so it is not a consistency pair."""
    here = np.flatnonzero(det_next >= 0)
    nxt = det_next[here]
    same = turn[here] == turn[nxt]
    return here[same], nxt[same]


def ppo_update(batch, actor, critic, opt_actor, opt_critic, cfg, ent_coef: float,
               it: int = 0) -> dict:
    """One PPO update. Minibatches are drawn within token-length buckets
    (cfg.token_buckets) and run at the bucket's width, so the transformer skips most
    of the padding; the minibatch order across buckets is shuffled."""
    dev = device_of(actor)
    # minibatch permutations are drawn on the device: a per-minibatch index copied
    # up from pageable host memory blocks the host until the GPU queue drains
    gen = torch.Generator(device=dev)
    gen.manual_seed(it)
    order_rng = np.random.default_rng(it)
    zero = torch.zeros((), device=dev)

    # ---- actor: choice rows only --------------------------------------------------
    choice = np.flatnonzero(batch["has_choice"].numpy())
    Ma = len(choice)
    sel = torch.from_numpy(choice)

    def rows(name):                      # index each column on its own device
        col = batch[name]
        return col[sel.to(col.device)].to(dev, non_blocking=True)
    xa, ma, act, old, adv = (rows(k) for k in ("x_act", "mask", "action", "old_logp", "adv"))
    a_groups = [(w, torch.from_numpy(i).to(dev)) for w, i in
                _groups(token_lengths(xa).cpu().numpy(), cfg.token_buckets, cfg.minibatch)]
    log_probs = _fn(actor, "log_probs", cfg)
    params_a = [p for p in actor.parameters() if p.requires_grad]
    probe = cfg.gns_every > 0 and it % cfg.gns_every == 0
    g_sum = g_sq = None
    g_n = 0
    acc_a = None
    n_a = 0
    for epoch in range(cfg.ppo_epochs):
        mbs = [(w, mb) for w, idx in a_groups for mb in _split(idx, cfg.minibatch, gen)]
        for j in order_rng.permutation(len(mbs)):
            w, mb = mbs[j]
            with _autocast(cfg, dev):
                logp_all = log_probs(xa[mb], ma[mb], w)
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
    y = batch["y_p1"].to(dev, non_blocking=True)
    valid = batch["valid"].to(dev, non_blocking=True)
    aux_w = float(cfg.critic_deckout_aux)
    dvalid = batch["deckout_valid"].to(dev, non_blocking=True) if aux_w > 0 else None
    consist_w = float(cfg.critic_consistency)
    lens = token_lengths(crit).cpu().numpy()
    c_groups = _groups(lens, cfg.token_buckets, cfg.minibatch)
    # consistency pairs ride in the group wide enough for both rows of the pair
    here = nxt = np.zeros(0, dtype=np.int64)
    if consist_w > 0:
        turn = batch["crit"][:, CRITIC_TURN].cpu().numpy()
        here, nxt = _consistency_pairs(batch["det_next"].numpy(), turn)
    n_pairs = len(here)
    pair_w = np.maximum(lens[here], lens[nxt]) if n_pairs else np.zeros(0, dtype=np.int64)
    gw = np.asarray([w for w, _ in c_groups])
    pair_g = np.minimum(np.searchsorted(gw, pair_w, side="left"), len(gw) - 1)
    c_groups = [(w, torch.from_numpy(idx).to(dev),
                 torch.from_numpy(np.flatnonzero(pair_g == g)).to(dev))
                for g, (w, idx) in enumerate(c_groups)]
    here_d, nxt_d = torch.from_numpy(here).to(dev), torch.from_numpy(nxt).to(dev)
    fwd = _fn(critic, "forward_with_aux", cfg)
    params_c = [p for p in critic.parameters() if p.requires_grad]
    acc_c = None
    n_c = 0
    for _epoch in range(cfg.critic_epochs):
        mbs = []
        for w, idx, pidx in c_groups:
            parts = _split(idx, cfg.minibatch, gen)
            # this group's pairs, shuffled, one near-equal chunk per minibatch
            pch = (list(torch.tensor_split(
                pidx[torch.randperm(pidx.numel(), device=dev, generator=gen)], len(parts)))
                if pidx.numel() else [pidx[:0]] * len(parts))
            mbs += [(w, mb, pc) for mb, pc in zip(parts, pch)]
        # the penalty is a pair SUM over the mean pairs per minibatch, so each pair
        # weighs the same whichever minibatch it rides in (a per-minibatch mean gave a
        # lone pair in a small bucket the weight of a hundred)
        pairs_per_mb = max(n_pairs / max(len(mbs), 1), 1.0)
        for j in order_rng.permutation(len(mbs)):
            w, mb, pc = mbs[j]
            k, b = pc.numel(), mb.numel()
            rows_ = torch.cat([mb, here_d[pc], nxt_d[pc]]) if k else mb
            with _autocast(cfg, dev):                    # one forward: minibatch + pairs
                logit, aux_logit = fwd(crit[rows_], w)
            logit, aux_logit = logit.float(), aux_logit.float()
            closs = outcome_bce(logit[:b], y[mb], valid[mb])
            loss = closs
            aux = zero
            if aux_w > 0:
                aux = outcome_bce(aux_logit[:b], y[mb], dvalid[mb])
                loss = loss + aux_w * aux
            consist = zero
            if k:
                p = torch.sigmoid(logit[b:])
                consist = ((p[:k] - p[k:]) ** 2).sum() / pairs_per_mb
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
           "n": n_a, "n_critic": n_c, "choice_rows": Ma, "rows": M, "consist_pairs": n_pairs,
           "gns_tr_sigma": float("nan"), "gns_g2": float("nan"), "gns_b": float("nan")}
    if g_n >= 2 and Ma > cfg.minibatch:
        e_gb2, gB2 = v[9], v[10]
        b_mb = Ma / g_n                                   # mean epoch-0 minibatch size
        tr_sigma = (e_gb2 - gB2) / (1.0 / b_mb - 1.0 / Ma)
        g2 = gB2 - tr_sigma / Ma
        out.update(gns_tr_sigma=tr_sigma, gns_g2=g2,
                   gns_b=(tr_sigma / g2) if g2 > 0 else float("inf"))
    return out
