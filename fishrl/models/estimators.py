"""The PPO critic: a logit for P(p1 wins) from the critic view.

Same card-token backbone as the actor (separate weights) over the critic
observation (fishrl.obs.encoder.encode_critic): p1-oriented, both hands visible,
every pending decision's context, exact per-name library counts, each seat's
controller and the scenario. The seat-frame
value used by GAE is derived from P(p1 win) by the sign convention in
fishrl.train.advantages.

A second 1-logit head predicts the DECKOUT winner (parity credit: the critic
barely moved on a parity flip that near-decides deckout endgames, so GAE could
not credit the draws that flip the clock). Both heads read the trunk's
penultimate layer, so the deckout loss shapes the value trunk itself. The aux
head always exists, so its loss weight (Config.critic_deckout_aux) is
resume-tunable; at weight 0 it contributes no gradient.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from fishrl.models.backbone import Backbone
from fishrl.obs import encoder as E


class Critic(nn.Module):
    def __init__(self, d: int = 128, layers: int = 3, heads: int = 4, ctx_dim: int = 256,
                 hidden: tuple = (512, 256)):
        super().__init__()
        self.backbone = Backbone(E.CRITIC_G, d=d, layers=layers, heads=heads, ctx_dim=ctx_dim)
        trunk, w = [], ctx_dim
        for hdim in hidden:
            trunk += [nn.Linear(w, hdim), nn.LayerNorm(hdim), nn.GELU()]
            w = hdim
        self.trunk = nn.Sequential(*trunk)
        self.value_head = nn.Linear(w, 1)
        self.aux_head = nn.Linear(w, 1)

    def forward_with_aux(self, x: torch.Tensor, width: int | None = None):
        """(value logit, deckout aux logit). `width`: see Backbone."""
        if x.dim() == 1:
            x = x.unsqueeze(0)
        _h, ctx, _occ = self.backbone(x, width)
        z = self.trunk(ctx)
        # The heads run in fp32 whatever the autocast mode: a bf16 logit has 8 bits
        # of mantissa, which quantises P(p1 win) into steps of up to 0.004 and
        # collapses it near certainty, and GAE differences those values.
        with torch.autocast(z.device.type, enabled=False):
            z = z.float()
            return self.value_head(z).squeeze(-1), self.aux_head(z).squeeze(-1)

    def forward(self, x: torch.Tensor, width: int | None = None) -> torch.Tensor:
        return self.forward_with_aux(x, width)[0]          # logit for P(p1 win)

    def p1_winprob(self, x: torch.Tensor, width: int | None = None) -> torch.Tensor:
        return torch.sigmoid(self.forward(x, width).float())
