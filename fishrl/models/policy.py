"""Masked actor: card-token backbone + pointer action head over Discrete(A.N).

Slot-indexed actions are scored from their target card's contextualised token
rather than from a pooled board summary:

  * hand slot i      -> token(hand i)      -> (PLAY_HAND, PLAY_HAND_ALT, CYCLE_HAND)
  * battlefield i    -> token(bf i)        -> (TAP_LAND, ACTIVATE ability 0, ability 1)
  * PICK_SINGLE k    -> token(single k)    (name_card: the embedding of name k after
                                           it attends over the card tokens, so it can
                                           find e.g. the known top library card)
  * PICK_A k / B k   -> token(a k) / token(b k)
  * everything else  -> a linear head on the context vector g_ctx

Every per-slot head reads [token, g_ctx] through a small MLP shared across slots, so
a card's slot index carries no meaning of its own. The pieces are assembled into
the standard (B, A.N) logit tensor in action-space order and masked.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as Fn

from fishrl.models.backbone import Backbone
from fishrl.obs import encoder as E
from fishrl.spaces import action_space as A

_NEG = -1e9           # masked logit in fp32: exp() underflows to exactly 0, no inf * 0

# action blocks scored by the pointer heads; every other block is a "global" action
_POINTER_BLOCKS = {"PLAY_HAND", "PLAY_HAND_ALT", "CYCLE_HAND", "TAP_LAND", "ACTIVATE",
                   "PICK_SINGLE", "PICK_A", "PICK_B"}
N_GLOBAL = sum(size for name, size in A._LAYOUT if name not in _POINTER_BLOCKS)


def masked_log_softmax(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Log-softmax over legal actions only, in fp32 (illegal entries -> ~-1e9). An
    all-zero mask row (a CUDA-graph pad row) gives a finite uniform distribution."""
    logits = logits.float()
    return Fn.log_softmax(torch.where(mask > 0, logits, torch.full_like(logits, _NEG)), dim=-1)


class _SlotHead(nn.Module):
    def __init__(self, d: int, ctx_dim: int, n_out: int, hidden: int = 256):
        super().__init__()
        self.q = nn.Linear(ctx_dim, hidden)
        self.k = nn.Linear(d, hidden)
        self.out = nn.Sequential(nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, n_out))

    def forward(self, tok: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        return self.out(self.k(tok) + self.q(ctx).unsqueeze(1))          # (B, K, n_out)


class _NameAttend(nn.Module):
    """name_card candidates (name embeddings, (B, K, d)) cross-attend over the card
    tokens. A null key built from g_ctx is always valid, so a row with no tokens (a
    CUDA-graph pad row) still attends to something."""

    def __init__(self, d: int, ctx_dim: int, heads: int):
        super().__init__()
        self.h = heads
        self.ln = nn.LayerNorm(d)
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * d)
        self.null = nn.Linear(ctx_dim, d)
        self.proj = nn.Linear(d, d)

    def forward(self, names, h, occ, ctx):
        B, K, d = names.shape
        keys = torch.cat([self.null(ctx).unsqueeze(1), h], 1)                # (B, T+1, d)
        L = keys.shape[1]
        ok = torch.cat([occ.new_ones(B, 1), occ], 1)
        q = self.q(self.ln(names)).view(B, K, self.h, d // self.h).transpose(1, 2)
        k, v = self.kv(keys).view(B, L, 2, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        mask = torch.zeros(B, 1, 1, L, device=h.device, dtype=q.dtype)
        mask = mask.masked_fill(ok.view(B, 1, 1, L) == 0, float("-inf"))
        a = Fn.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return names + self.proj(a.transpose(1, 2).reshape(B, K, d))


def _gather(h: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Tokens at idx (B, K) from h (B, T, d); idx < 0 -> zero vector."""
    g = torch.gather(h, 1, idx.clamp(min=0).unsqueeze(-1).expand(-1, -1, h.shape[-1]))
    return g * (idx >= 0).unsqueeze(-1).to(g.dtype)


class MaskedActor(nn.Module):
    def __init__(self, d: int = 128, layers: int = 2, heads: int = 4, ctx_dim: int = 512):
        super().__init__()
        self.backbone = Backbone(E.ACTOR_G, d=d, layers=layers, heads=heads, ctx_dim=ctx_dim)
        self.global_head = nn.Linear(ctx_dim, N_GLOBAL)
        self.hand_head = _SlotHead(d, ctx_dim, 3)
        self.bf_head = _SlotHead(d, ctx_dim, 1 + A.ABIL_SLOTS)
        self.cand_head = _SlotHead(d, ctx_dim, 3)          # (single, A, B)
        self.name_attend = _NameAttend(d, ctx_dim, heads)
        self.name_head = _SlotHead(d, ctx_dim, 1)

    def forward(self, x: torch.Tensor, width: int | None = None) -> torch.Tensor:
        """Raw logits (B, A.N). `width`: see Backbone."""
        if x.dim() == 1:
            x = x.unsqueeze(0)
        h, ctx, occ = self.backbone(x, width)
        idx = x[:, E.OBS_INDEX:E.OBS_INDEX + E.INDEX_DIM].float().round().long()

        def sl(field):
            o, n = E.INDEX_FIELDS[field]
            return idx[:, o:o + n]

        hand = self.hand_head(_gather(h, sl("hand")), ctx)                  # (B, 12, 3)
        bf = self.bf_head(_gather(h, sl("bf")), ctx)                        # (B, 34, 3)
        # one cand_head pass over the single, A and B slots; each keeps its own column
        ks, ka = A.PICK_K, A.CMP_K
        cand = self.cand_head(torch.cat([_gather(h, sl("single")), _gather(h, sl("a")),
                                         _gather(h, sl("b"))], 1), ctx)  # (B, 104, 3)
        single = cand[:, :ks, 0]                                            # (B, 64)
        pa = cand[:, ks:ks + ka, 1]                                         # (B, 20)
        pb = cand[:, ks + ka:, 2]
        # name_card picks occupy the first N_NAMES single slots
        name_idx = sl("name")                                               # (B, 20)
        nv = self.name_attend(self.backbone.card.name_vectors(name_idx), h, occ, ctx)
        names = self.name_head(nv, ctx)[..., 0]
        nn_ = name_idx.shape[1]
        single = torch.cat([torch.where(name_idx >= 0, names, single[:, :nn_]),
                            single[:, nn_:]], 1)
        glob = self.global_head(ctx)
        B = x.shape[0]
        pointer = {
            "PLAY_HAND": hand[..., 0], "PLAY_HAND_ALT": hand[..., 1], "CYCLE_HAND": hand[..., 2],
            "TAP_LAND": bf[..., 0], "ACTIVATE": bf[..., 1:].reshape(B, A.BF * A.ABIL_SLOTS),
            "PICK_SINGLE": single, "PICK_A": pa, "PICK_B": pb,
        }
        parts, g = [], 0
        for name, size in A._LAYOUT:
            if name in pointer:
                parts.append(pointer[name])
            else:
                parts.append(glob[:, g:g + size])
                g += size
        return torch.cat(parts, dim=-1)

    def log_probs(self, x: torch.Tensor, mask: torch.Tensor,
                  width: int | None = None) -> torch.Tensor:
        return masked_log_softmax(self.forward(x, width), mask)

    @staticmethod
    def entropy(logp: torch.Tensor) -> torch.Tensor:
        """Entropy of a masked log-prob distribution (illegal terms are exactly 0)."""
        return -(logp.exp() * logp).sum(-1)
