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
from fishrl.train.losses import outcome_bce_sum, ppo_actor_loss


def param_groups(module, weight_decay: float) -> list:
    """AdamW groups: weight matrices decay, biases / LayerNorm gains / the relational
    bias table do not (group 0 decays; set_lr keeps its weight_decay current)."""
    decay, rest = [], []
    for name, p in module.named_parameters():
        if not p.requires_grad:
            continue
        (decay if p.dim() >= 2 and not name.endswith(".rel") else rest).append(p)
    return [{"params": decay, "weight_decay": weight_decay},
            {"params": rest, "weight_decay": 0.0}]


def make_optimizers(actor, critic, cfg):
    return (torch.optim.AdamW(param_groups(actor, cfg.weight_decay), lr=cfg.lr_actor),
            torch.optim.AdamW(param_groups(critic, cfg.weight_decay), lr=cfg.lr_critic))


def set_lr(opt_actor, opt_critic, cfg, it: int) -> float:
    """Apply the shared warmup / cosine schedule at iteration `it` (and the current
    weight decay, so both are resume-tunable); returns the scale."""
    s = cfg.lr_scale(it)
    for opt, lr in ((opt_actor, cfg.lr_actor), (opt_critic, cfg.lr_critic)):
        for i, g in enumerate(opt.param_groups):
            g["lr"] = lr * s
            g["weight_decay"] = cfg.weight_decay if i == 0 else 0.0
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
        import torch._dynamo.config as dynamo_config
        import torch._inductor.config as inductor_config
        inductor_config.shape_padding = False
        # Each token width compiles a general graph, one for a batch of 1 and one for
        # a batch equal to the width (one-off pauses of 10-25 s the first time each
        # occurs). All of them must stay cached: past the limit a new shape runs
        # uncompiled from then on.
        dynamo_config.cache_size_limit = max(dynamo_config.cache_size_limit, 32)
        cache[name] = torch.compile(f, dynamic=True)
    return cache[name]


def _groups(lengths: np.ndarray, buckets: tuple, min_rows: int) -> list:
    """Rows grouped by token-length bucket: [(width, row indices), ...], narrowest
    first. A bucket with under `min_rows` rows joins the next wider one (a wider
    width is always exact), so no group is a sliver."""
    widths = _widths(buckets)
    bid = np.searchsorted(np.asarray(widths), lengths, side="left")
    out, carry = [], np.zeros(0, dtype=np.int64)
    for b, w in enumerate(widths):
        idx = np.concatenate([carry, np.flatnonzero(bid == b)])
        if len(idx) < min_rows and b < len(widths) - 1:
            carry = idx
            continue
        carry = np.zeros(0, dtype=np.int64)
        if len(idx):
            out.append((w, idx))
    return out


def _widths(buckets: tuple) -> list:
    return sorted({int(w) for w in buckets if w < E.T_CARD}) + [E.T_CARD]


def _plan(lengths: np.ndarray, minibatch: int, buckets: tuple, rng) -> list:
    """One epoch: a uniform shuffle cut into round(n / minibatch) near-equal logical
    minibatches (each one optimizer step), each split by token-length bucket into
    micro-batches run at the bucket's width. Every step sees an IID sample of the
    batch (early and late game alike), and the transformer still skips the padding.
    Returns [[(width, row indices), ...] per minibatch]."""
    n = len(lengths)
    if n == 0:
        return []
    perm = rng.permutation(n)
    k = max(1, round(n / minibatch))
    return [[(w, part[li]) for w, li in _groups(lengths[part], buckets, max(1, len(part) // 8))]
            for part in np.array_split(perm, k)]


def _clip_step(opt, params: list, clip: float):
    """Clip the accumulated gradient and step. A gradient whose norm is not finite
    (one overflowing row is enough) is dropped instead of applied: a single such
    step would put NaN in every weight, and the next checkpoint would keep it.
    Returns (gradient norm, 0 for a dropped step; steps dropped)."""
    gn = torch.nn.utils.clip_grad_norm_(params, clip)
    if not bool(torch.isfinite(gn)):
        opt.zero_grad(set_to_none=True)
        return torch.zeros_like(gn), 1
    opt.step()
    return gn.detach(), 0


def _to_dev(a: np.ndarray, dev) -> torch.Tensor:
    """One host->device index copy per epoch (pinned, so it does not block the host
    on the GPU queue); every micro-batch is a slice of it."""
    t = torch.from_numpy(np.ascontiguousarray(a, dtype=np.int64))
    if dev.type == "cuda":
        t = t.pin_memory()
    return t.to(dev, non_blocking=True)


def ppo_update(batch, actor, critic, opt_actor, opt_critic, cfg, ent_coef: float,
               it: int = 0) -> dict:
    """One PPO update. Each optimizer step is a uniform random minibatch, run as
    per-bucket micro-batches at the bucket's width (cfg.token_buckets, see _plan) so
    the transformer skips most of the padding."""
    dev = device_of(actor)
    rng = np.random.default_rng(it)
    zero = torch.zeros((), device=dev)

    # ---- actor: choice rows only --------------------------------------------------
    choice = np.flatnonzero(batch["has_choice"].numpy())
    Ma = len(choice)
    sel = torch.from_numpy(choice)

    def rows(name):                      # index each column on its own device
        col = batch[name]
        return col[sel.to(col.device)].to(dev, non_blocking=True)
    xa, ma, act, old, adv = (rows(k) for k in ("x_act", "mask", "action", "old_logp", "adv"))
    lens_a = token_lengths(xa).cpu().numpy()
    log_probs = _fn(actor, "log_probs", cfg)
    params_a = [p for p in actor.parameters() if p.requires_grad]
    probe = cfg.gns_every > 0 and it % cfg.gns_every == 0
    g_sum = g_sq = None
    g_n = g_rows = 0
    acc_a = None
    n_a = 0
    dropped = 0                          # optimizer steps skipped for a non-finite gradient
    for epoch in range(cfg.ppo_epochs):
        plan = _plan(lens_a, cfg.minibatch, cfg.token_buckets, rng)
        if not plan:
            break
        idx_d = _to_dev(np.concatenate([i for mb in plan for _w, i in mb]), dev)
        off = 0
        for micros in plan:
            n_mb = sum(len(i) for _w, i in micros)
            opt_actor.zero_grad(set_to_none=True)
            st = None
            for w, i in micros:                 # gradients accumulate over the micros
                mb = idx_d[off:off + len(i)]
                off += len(i)
                f = len(i) / n_mb
                with _autocast(cfg, dev):
                    logp_all = log_probs(xa[mb], ma[mb], w)
                ploss, ent, kl, cf = ppo_actor_loss(logp_all, act[mb], old[mb], adv[mb],
                                                    cfg.clip)
                ((ploss - ent_coef * ent) * f).backward()
                part = torch.stack([ploss.detach(), ent.detach(), kl, cf]) * f
                st = part if st is None else st + part
            flat = None
            if probe and epoch == 0:                 # the gradient before clipping
                with torch.no_grad():
                    flat = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p))
                                      .reshape(-1) for p in params_a])
            gn, bad = _clip_step(opt_actor, params_a, cfg.grad_clip_actor)
            dropped += bad
            if bad:
                continue
            if flat is not None:
                g_sum = flat if g_sum is None else g_sum.add_(flat)
                sq = flat.dot(flat)
                g_sq = sq if g_sq is None else g_sq + sq
                g_n += 1
                g_rows += n_mb
            st = torch.cat([st, gn.reshape(1)])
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
    here = nxt = np.zeros(0, dtype=np.int64)
    if consist_w > 0:
        det_next = batch["det_next"].numpy()
        here = np.flatnonzero(det_next >= 0)          # consecutive steps of one payment
        nxt = det_next[here]
    n_pairs = len(here)
    pair_len = np.maximum(lens[here], lens[nxt]) if n_pairs else np.zeros(0, dtype=np.int64)
    widths = np.asarray(_widths(cfg.token_buckets))
    fwd = _fn(critic, "forward_with_aux", cfg)
    params_c = [p for p in critic.parameters() if p.requires_grad]
    acc_c = None
    n_c = 0
    for _epoch in range(cfg.critic_epochs):
        plan = _plan(lens, cfg.minibatch, cfg.token_buckets, rng)
        if not plan:
            break
        # consistency pairs: shuffled, one near-equal chunk per minibatch, each pair in
        # the narrowest micro wide enough for both rows (the widest micro widens if
        # none is). Each minibatch is laid out [its rows | pair heads | pair tails].
        chunks = np.array_split(rng.permutation(n_pairs), len(plan))
        # the penalty is a pair SUM over the mean pairs per minibatch, so each pair
        # weighs the same whichever minibatch or micro it rides in
        pairs_per_mb = max(n_pairs / len(plan), 1.0)
        flat, layout = [], []
        off = 0
        for micros, pch in zip(plan, chunks):
            mw = [w for w, _i in micros]
            pg = np.minimum(np.searchsorted(mw, pair_len[pch], side="left"), len(mw) - 1)
            n_mb = sum(len(i) for _w, i in micros)
            flat += [i for _w, i in micros]
            rows_off, p_off = off, off + n_mb
            mbl = []
            for g, (w, i) in enumerate(micros):
                sel = pch[pg == g]
                if len(sel):
                    w = max(w, int(widths[np.searchsorted(widths, pair_len[sel].max())]))
                mbl.append((w, rows_off, len(i), p_off, len(sel)))
                flat += [here[sel], nxt[sel]]
                rows_off += len(i)
                p_off += 2 * len(sel)
            layout.append((off, n_mb, mbl))
            off = p_off
        idx_d = _to_dev(np.concatenate(flat), dev)
        for off, n_mb, mbl in layout:
            mb_all = idx_d[off:off + n_mb]
            dv = valid[mb_all].sum().clamp(min=1.0)
            dd = dvalid[mb_all].sum().clamp(min=1.0) if aux_w > 0 else None
            opt_critic.zero_grad(set_to_none=True)
            closs = aux = consist = zero
            for w, r0, b, p0, k in mbl:
                rows_ = idx_d[r0:r0 + b] if not k else torch.cat(
                    [idx_d[r0:r0 + b], idx_d[p0:p0 + 2 * k]])
                mb = rows_[:b]
                with _autocast(cfg, dev):                # one forward: rows + pairs
                    logit, aux_logit = fwd(crit[rows_], w)
                logit, aux_logit = logit.float(), aux_logit.float()
                c = outcome_bce_sum(logit[:b], y[mb], valid[mb]) / dv
                loss = c
                closs = closs + c.detach()
                if aux_w > 0:
                    a = outcome_bce_sum(aux_logit[:b], y[mb], dvalid[mb]) / dd
                    loss = loss + aux_w * a
                    aux = aux + a.detach()
                if k:
                    p = torch.sigmoid(logit[b:])
                    cs = ((p[:k] - p[k:]) ** 2).sum() / pairs_per_mb
                    loss = loss + consist_w * cs
                    consist = consist + cs.detach()
                loss.backward()
            gn, bad = _clip_step(opt_critic, params_c, cfg.grad_clip_critic)
            dropped += bad
            if bad:
                continue
            st = torch.stack([closs, aux, consist, gn])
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
           "n": n_a, "n_critic": n_c, "dropped_steps": dropped, "choice_rows": Ma, "rows": M, "consist_pairs": n_pairs,
           "gns_tr_sigma": float("nan"), "gns_g2": float("nan"), "gns_b": float("nan")}
    if g_n >= 2 and Ma > cfg.minibatch:
        e_gb2, gB2 = v[9], v[10]
        b_mb = g_rows / g_n                               # mean probed minibatch size
        tr_sigma = (e_gb2 - gB2) / (1.0 / b_mb - 1.0 / Ma)
        g2 = gB2 - tr_sigma / Ma
        out.update(gns_tr_sigma=tr_sigma, gns_g2=g2,
                   gns_b=(tr_sigma / g2) if g2 > 0 else float("inf"))
    return out
