"""Gradient-sensitivity gate for the pointer action head.

A slot action's logit must be driven by the card it refers to: the gradient of
logit[a] with respect to the input row of a's own token is non-zero and larger
than with respect to the token of any competing candidate in the same family.
This is what the pointer head buys over scoring slots from a pooled board
summary (where a slot's logit is equally sensitive to every card). Checked at
initialisation for every transformer depth the CLI offers, on real decisions.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from fishrl.env.aec_env import FishAEC
from fishrl.models.policy import MaskedActor
from fishrl.obs import encoder as E
from fishrl.spaces import action_space as A

FAMILIES = {
    "hand": (("PLAY_HAND",), "hand"),
    "bf": (("TAP_LAND",), "bf"),
    "single": (("PICK_SINGLE",), "single"),
    "a": (("PICK_A",), "a"),
    "b": (("PICK_B",), "b"),
}


def _family_tokens(obs, blocks, field):
    """{action: token} for the slots of one family that name distinct tokens. Legal or
    not: a compound decision is built one card at a time, so only one slot of a
    family may be legal, and the head scores every slot the index map fills."""
    x = obs["observation"]
    idx = x[E.OBS_INDEX:E.OBS_INDEX + E.INDEX_DIM]
    f0 = E.INDEX_FIELDS[field][0]
    out, seen = {}, set()
    for block in blocks:
        for local in range(A.block(block)[1]):
            tok = int(idx[f0 + local])
            if tok >= 0 and tok not in seen:
                out[A.aid(block, local)] = tok
                seen.add(tok)
    return out


@pytest.fixture(scope="module")
def decisions():
    """One real observation per family with at least two distinct slot tokens."""
    rng = np.random.default_rng(0)
    env = FishAEC(max_decisions=1500)
    found = {}
    for seed in range(20):
        env.reset(seed=seed)
        for seat in env.agent_iter(max_iter=8000):
            if env.terminations[seat] or env.truncations[seat]:
                env.step(None)
                continue
            obs = env.observe(seat)
            if env.g.pending is None or env.g.pending.type != "name_card":
                for fam, (blocks, field) in FAMILIES.items():
                    if fam not in found:
                        toks = _family_tokens(obs, blocks, field)
                        if len(toks) >= 2:
                            found[fam] = (obs["observation"].copy(), toks)
            if len(found) == len(FAMILIES):
                return found
            env.step(int(rng.choice(np.flatnonzero(obs["action_mask"]))))
    return found


@pytest.mark.parametrize("layers", [0, 1, 2])
def test_slot_logit_is_driven_by_its_own_card(decisions, layers):
    assert set(decisions) == set(FAMILIES), f"sweep missed families: {set(FAMILIES) - set(decisions)}"
    torch.manual_seed(0)
    actor = MaskedActor(d=64, layers=layers, heads=4, ctx_dim=128).eval()
    for fam, (x_np, toks) in decisions.items():
        for a, own in toks.items():
            x = torch.tensor(x_np).unsqueeze(0).requires_grad_(True)
            actor(x)[0, a].backward()
            g = x.grad[0, :E.TOKENS_DIM].view(E.T_CARD, E.CARD_F).norm(dim=-1)
            others = [t for t in toks.values() if t != own]
            assert g[own] > 0, (fam, layers, a)
            worst = max(float(g[t]) for t in others)
            assert float(g[own]) > worst, (fam, layers, a, float(g[own]), worst)
