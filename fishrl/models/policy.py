"""Masked actor: card-token backbone + pointer action head over Discrete(A.N).

Slot-indexed actions are scored from their target card's contextualised token
rather than from a pooled board summary:

  * hand slot i      -> token(hand i)      -> (PLAY_HAND, PLAY_HAND_ALT, CYCLE_HAND)
  * battlefield i    -> token(bf i)        -> (TAP_LAND, ACTIVATE ability 0, ability 1)
  * PICK_SINGLE k    -> token(single k)    (name_card: the embedding of name k after
                                           it attends over the card tokens, so it can
                                           find e.g. the known top library card)
  * PICK_A k / B k   -> token(a k) / token(b k)
  * FOF_CHOOSE p     -> g_ctx term + the sum over pile p's tokens
  * everything else  -> a linear head on the context vector g_ctx

One token head reads [token, g_ctx] through a small MLP and scores every token for
all nine pointer columns at once (hand x3, battlefield x3, single / A / B); each slot
then gathers its column from its target token. The head is pointwise over tokens,
so this equals scoring the gathered slots, at W tokens instead of 150 slots, and a
card's slot index carries no meaning of its own. The pieces are assembled into the
standard (B, A.N) logit tensor in action-space order and masked. Output layers
start near zero (orthogonal, gain 0.01): every legal action starts equally likely.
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


def _small_init(lin: nn.Linear) -> nn.Linear:
    nn.init.orthogonal_(lin.weight, gain=0.01)
    nn.init.zeros_(lin.bias)
    return lin


class _SlotHead(nn.Module):
    def __init__(self, d: int, ctx_dim: int, n_out: int, hidden: int = 256):
        super().__init__()
        self.q = nn.Linear(ctx_dim, hidden)
        self.k = nn.Linear(d, hidden)
        self.out = nn.Sequential(nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                                 _small_init(nn.Linear(hidden, n_out)))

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
    """Rows at idx (B, K) from h (B, T, C); idx < 0 -> zero vector."""
    g = torch.gather(h, 1, idx.clamp(min=0).unsqueeze(-1).expand(-1, -1, h.shape[-1]))
    return g * (idx >= 0).unsqueeze(-1).to(g.dtype)


# token-head columns: hand (PLAY_HAND, PLAY_HAND_ALT, CYCLE_HAND), battlefield
# (TAP_LAND, ACTIVATE x ABIL_SLOTS), then PICK_SINGLE, PICK_A, PICK_B
_HAND_C = slice(0, 3)
_BF_C = slice(3, 4 + A.ABIL_SLOTS)
_SINGLE_C, _A_C, _B_C = 4 + A.ABIL_SLOTS, 5 + A.ABIL_SLOTS, 6 + A.ABIL_SLOTS
_PILE_C = 7 + A.ABIL_SLOTS          # a card's worth in a Fact or Fiction pile
_TOKEN_COLS = 8 + A.ABIL_SLOTS
# fof_choose: pile 1 / pile 2 tokens (adjacent fields: a slice, not an index list,
# which would copy an index tensor to the GPU inside a CUDA-graph capture)
_PLACED = slice(E.F["placed_a"], E.F["placed_a"] + 2)
assert E.F["placed_b"] == E.F["placed_a"] + 1


class MaskedActor(nn.Module):
    def __init__(self, d: int = 128, layers: int = 3, heads: int = 4, ctx_dim: int = 256):
        super().__init__()
        self.backbone = Backbone(E.ACTOR_G, d=d, layers=layers, heads=heads, ctx_dim=ctx_dim)
        self.global_head = _small_init(nn.Linear(ctx_dim, N_GLOBAL))
        self.token_head = _SlotHead(d, ctx_dim, _TOKEN_COLS)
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

        tl = self.token_head(h, ctx)                                        # (B, W, 9)
        hand = _gather(tl[..., _HAND_C], sl("hand"))                        # (B, 12, 3)
        bf = _gather(tl[..., _BF_C], sl("bf"))                              # (B, 34, 3)
        single = _gather(tl[..., _SINGLE_C:_SINGLE_C + 1], sl("single"))[..., 0]  # (B, 64)
        pa = _gather(tl[..., _A_C:_A_C + 1], sl("a"))[..., 0]               # (B, 20)
        pb = _gather(tl[..., _B_C:_B_C + 1], sl("b"))[..., 0]
        # name_card picks occupy the first N_NAMES single slots
        name_idx = sl("name")                                               # (B, 20)
        nv = self.name_attend(self.backbone.card.name_vectors(name_idx), h, occ, ctx)
        names = self.name_head(nv, ctx)[..., 0]
        nn_ = name_idx.shape[1]
        single = torch.cat([torch.where(name_idx >= 0, names, single[:, :nn_]),
                            single[:, nn_:]], 1)
        glob = self.global_head(ctx)
        B, W = h.shape[0], h.shape[1]
        rows = x[:, :E.TOKENS_DIM].float().view(B, E.T_CARD, E.CARD_F)[:, :W]
        piles = torch.einsum("bw,bwp->bp", tl[..., _PILE_C], rows[..., _PLACED])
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
                parts.append(glob[:, g:g + size] + piles if name == "FOF_CHOOSE"
                             else glob[:, g:g + size])
                g += size
        return torch.cat(parts, dim=-1)

    def log_probs(self, x: torch.Tensor, mask: torch.Tensor,
                  width: int | None = None) -> torch.Tensor:
        return masked_log_softmax(self.forward(x, width), mask)

    @staticmethod
    def entropy(logp: torch.Tensor) -> torch.Tensor:
        """Entropy of a masked log-prob distribution (illegal terms are exactly 0)."""
        return -(logp.exp() * logp).sum(-1)
