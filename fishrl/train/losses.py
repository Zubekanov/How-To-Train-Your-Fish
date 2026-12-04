"""Loss functions for the policy and critic heads."""
from __future__ import annotations

import torch
import torch.nn.functional as Fn

from fishrl.models.policy import MaskedActor


def ppo_actor_loss(logp_all, action, old_logp, adv, clip):
    """Masked PPO clip objective + mean entropy (over legal actions) + the clip
    fraction (share of ratios outside 1±clip — the standard "how hard is the
    trust region working" health signal)."""
    logp = logp_all.gather(-1, action.unsqueeze(-1)).squeeze(-1)
    ratio = torch.exp(logp - old_logp)
    unclipped = ratio * adv
    clipped = torch.clamp(ratio, 1 - clip, 1 + clip) * adv
    policy_loss = -torch.min(unclipped, clipped).mean()
    entropy = MaskedActor.entropy(logp_all).mean()
    # KL(old || new) from the sampled actions as mean((r - 1) - log r): never
    # negative, and lower variance than mean(-log r)
    approx_kl = ((ratio - 1.0) - (logp - old_logp)).mean().detach()
    clip_frac = ((ratio - 1.0).abs() > clip).float().mean().detach()
    return policy_loss, entropy, approx_kl, clip_frac


def outcome_bce(logit, y_p1, valid):
    """BCE of P(p1 win) vs the terminal winner, masked to decided games."""
    per = Fn.binary_cross_entropy_with_logits(logit, y_p1, reduction="none")
    w = valid.sum().clamp(min=1.0)
    return (per * valid).sum() / w



def outcome_bce_sum(logit, y_p1, valid):
    """outcome_bce's numerator: the masked SUM (the caller divides by the minibatch's
    valid count, so micro-batches of one minibatch add up to its mean)."""
    per = Fn.binary_cross_entropy_with_logits(logit, y_p1, reduction="none")
    return (per * valid).sum()
