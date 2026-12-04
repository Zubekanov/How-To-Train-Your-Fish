"""Card-token backbone shared (architecturally, not by weights) by actor and critic.

Input is the flat observation vector (see fishrl.obs.encoder): T_CARD packed card
tokens, a globals block and, for the actor, a slot-to-token index map.

  1. CardEncoder: name embedding + feature MLP (GELU), summed, then LayerNorm.
     Padding tokens are zeroed afterwards so nothing leaks from empty rows.
  2. [CLS] = a projection of the globals, prepended -> sequence length T_CARD + 1.
  3. n_layers Pre-LN transformer blocks (LN -> SDPA -> residual, LN -> FFN -> residual).
     Attention carries an exact relational bias: learned per-head scalars on the
     "stack object i targets token j" and "blocker i blocks attacker j" incidence
     matrices, which the encoder spells out as matching link ids. Padding keys are
     masked; [CLS] is always a valid key, so even an all-zero row (a CUDA-graph pad
     row) attends to something and never yields NaN.
  4. Context g_ctx: per-zone masked mean + max of the tokens, [CLS] and the globals
     through a residual MLP.

Tokens are front-packed, so every row's padding is a tail. ``width`` (optional)
runs only the first `width` token slots: exact as long as no row has more occupied
tokens than that (see token_lengths / bucket_width), and the PPO update uses it to
skip most of the padding. Shapes are otherwise static (no data-dependent
compaction), so the forward is CUDA-graph and torch.compile friendly.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as Fn

from fishrl.obs import encoder as E
from fishrl.obs import vocab as V

_N = V.N_NAMES
_OCC = (E.F_UNK, E.F_KNOWN)
_STK_ID = slice(E.F["stk_id"], E.F["stk_id"] + E.L_STACK)
_TGT_BY = slice(E.F["tgt_by"], E.F["tgt_by"] + E.L_STACK)
_ATK_ID = slice(E.F["atk_id"], E.F["atk_id"] + E.L_COMBAT)
_BLOCKS = slice(E.F["blocks"], E.F["blocks"] + E.L_COMBAT)
_ZONE = slice(E.F_ZONE, E.F_ZONE + E.N_ZONES)


def token_lengths(x: torch.Tensor) -> torch.Tensor:
    """Per-row token extent (B,) long: one past the last occupied token slot (0 for
    an empty row). `x` is a batch of flat actor or critic observations."""
    rows = x[:, :E.TOKENS_DIM].reshape(x.shape[0], E.T_CARD, E.CARD_F)
    occ = (rows[..., _OCC[0]] + rows[..., _OCC[1]]) > 0
    pos = torch.arange(1, E.T_CARD + 1, device=x.device)
    return (occ * pos).amax(1)


def bucket_width(n: int, buckets: tuple) -> int:
    """The smallest bucket width >= n (T_CARD past the last bucket)."""
    for w in buckets:
        if n <= w:
            return int(w)
    return E.T_CARD


class CardEncoder(nn.Module):
    """Card token row -> d. One encoder for every zone: a card's meaning is learned
    once (its zone is one of its features)."""

    def __init__(self, d: int):
        super().__init__()
        self.name = nn.Linear(_N, d, bias=False)            # embedding over the one-hot
        self.feat = nn.Sequential(nn.Linear(E.CARD_F - _N, d), nn.GELU(), nn.Linear(d, d))
        self.ln = nn.LayerNorm(d)

    def forward(self, rows: torch.Tensor) -> torch.Tensor:
        return self.ln(self.name(rows[..., :_N]) + self.feat(rows[..., _N:]))

    def name_vectors(self, idx: torch.Tensor) -> torch.Tensor:
        """Name embeddings for vocabulary indices (B, K) -> (B, K, d); idx < 0 -> 0.
        A one-hot through the same Linear rather than a row gather: the gather's
        backward scatters B*K rows into a 20-row table with contended atomics
        (~37 ms per 1024-row minibatch), the matmul's is one small GEMM."""
        hot = idx.unsqueeze(-1) == torch.arange(_N, device=idx.device)     # (B, K, N)
        return self.name(hot.to(self.name.weight.dtype))


class Block(nn.Module):
    """Pre-LN transformer block with an additive attention bias. Queries and keys are
    LayerNormed per head (QK-norm), which bounds the attention logits over a long
    run instead of letting them grow until the softmax saturates."""

    def __init__(self, d: int, heads: int, ffn_mult: int = 4):
        super().__init__()
        self.h = heads
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.q_ln = nn.LayerNorm(d // heads)
        self.k_ln = nn.LayerNorm(d // heads)
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, ffn_mult * d), nn.GELU(), nn.Linear(ffn_mult * d, d))

    def forward(self, x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        B, L, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, L, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        q, k = self.q_ln(q), self.k_ln(k)
        a = Fn.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype))
        x = x + self.proj(a.transpose(1, 2).reshape(B, L, d))
        return x + self.ffn(self.ln2(x))


class ResMLP(nn.Module):
    def __init__(self, d_in: int, d: int, n_blocks: int = 2):
        super().__init__()
        self.inp = nn.Linear(d_in, d)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
            for _ in range(n_blocks))
        self.out_ln = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.inp(x)
        for b in self.blocks:
            h = h + b(h)
        return self.out_ln(h)


class Backbone(nn.Module):
    """Flat observation -> (tokens (B, T, d), g_ctx (B, D), occupancy (B, T))."""

    N_REL = 4             # stack->target, target->stack, blocker->attacker, attacker->blocker

    def __init__(self, globals_dim: int, d: int = 128, layers: int = 3, heads: int = 4,
                 ctx_dim: int = 256):
        super().__init__()
        self.globals_dim = globals_dim
        self.d, self.heads = d, heads
        self.card = CardEncoder(d)
        # LayerNorm: [CLS] enters layer 0 at the card tokens' scale (CardEncoder ends in one)
        self.cls = nn.Sequential(nn.Linear(globals_dim, d), nn.LayerNorm(d))
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.rel = nn.Parameter(torch.zeros(layers, self.N_REL, heads))
        self.final_ln = nn.LayerNorm(d) if layers > 0 else nn.Identity()
        self.ctx = ResMLP(2 * E.N_ZONES * d + d + globals_dim, ctx_dim)
        self.ctx_dim = ctx_dim

    def split(self, x: torch.Tensor, width: int | None = None):
        x = x.float()                                         # fp16 storage -> fp32
        B = x.shape[0]
        rows = x[:, :E.TOKENS_DIM].view(B, E.T_CARD, E.CARD_F)
        if width is not None and width < E.T_CARD:
            rows = rows[:, :width]
        glob = x[:, E.TOKENS_DIM:E.TOKENS_DIM + self.globals_dim]
        return rows, glob

    def forward(self, x: torch.Tensor, width: int | None = None):
        """(tokens (B, W, d), g_ctx (B, D), occupancy (B, W)); W = width or T_CARD."""
        if x.dim() == 1:
            x = x.unsqueeze(0)
        rows, glob = self.split(x, width)
        B = rows.shape[0]
        occ = ((rows[..., _OCC[0]] + rows[..., _OCC[1]]) > 0).to(rows.dtype)    # (B, T)
        h = self.card(rows) * occ.unsqueeze(-1)
        cls = self.cls(glob).unsqueeze(1)
        if self.blocks:
            seq = torch.cat([cls, h], dim=1)                                    # (B, T+1, d)
            bias = self._bias(rows, occ)
            L = seq.shape[1]
            for li, blk in enumerate(self.blocks):
                # (B, H, 4) @ (B, 4, L*L) -> (B, H, L, L): one batched GEMM, contiguous
                # by construction (the fused SDPA kernels need the mask's last dim at
                # stride 1; an einsum to "bhij" leaves h innermost and falls back to
                # the math kernel), and bf16 under autocast
                w = self.rel[li].t().unsqueeze(0).expand(B, -1, -1)            # (B, H, 4)
                full = torch.bmm(w, bias["rel"]).view(B, -1, L, L)
                seq = blk(seq, full + bias["mask"].to(full.dtype))
            seq = self.final_ln(seq)
            cls, h = seq[:, :1], seq[:, 1:] * occ.unsqueeze(-1)
        zone = rows[..., _ZONE] * occ.unsqueeze(-1)                             # (B, T, Z)
        cnt = zone.sum(1).clamp(min=1.0)                                        # (B, Z)
        zmean = torch.einsum("btz,btd->bzd", zone, h) / cnt.unsqueeze(-1)
        # masked max per zone: each occupied token belongs to exactly one zone, so a
        # scatter-reduce over the zone index (padding goes to a dump slot Z) avoids a
        # (B, T, Z, d) broadcast
        Z = E.N_ZONES
        zid = torch.where(occ > 0, rows[..., _ZONE].argmax(-1), torch.full_like(occ, Z).long())
        neg = torch.finfo(h.dtype).min
        zmax = h.new_full((B, Z + 1, h.shape[-1]), neg).scatter_reduce(
            1, zid.unsqueeze(-1).expand(-1, -1, h.shape[-1]), h, reduce="amax")[:, :Z]
        zmax = torch.where(zmax == neg, torch.zeros_like(zmax), zmax)          # empty zone -> 0
        pooled = torch.cat([zmean.reshape(B, -1), zmax.reshape(B, -1), cls.squeeze(1), glob], -1)
        return h, self.ctx(pooled), occ

    def _bias(self, rows: torch.Tensor, occ: torch.Tensor) -> dict:
        """Key-padding mask (B, 1, L, L) and the relational incidence (B, 4, L*L)."""
        B, T = occ.shape
        L = T + 1
        key_ok = torch.cat([occ.new_ones(B, 1), occ], 1)                        # [CLS] valid
        mask = torch.zeros(B, 1, L, L, device=rows.device, dtype=rows.dtype)
        mask = mask.masked_fill(key_ok.view(B, 1, 1, L) == 0, float("-inf"))
        st = torch.einsum("bik,bjk->bij", rows[..., _STK_ID], rows[..., _TGT_BY])  # i targets j
        cb = torch.einsum("bik,bjk->bij", rows[..., _BLOCKS], rows[..., _ATK_ID])  # i blocks j
        rel = torch.stack([st, st.transpose(1, 2), cb, cb.transpose(1, 2)], 1)   # (B, 4, T, T)
        rel = Fn.pad(rel, (1, 0, 1, 0))                                          # [CLS] row/col
        return {"mask": mask, "rel": rel.reshape(B, self.N_REL, L * L)}
