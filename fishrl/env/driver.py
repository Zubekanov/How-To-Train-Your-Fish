"""Engine-driving configuration and helpers for the environment.

The engine, run as a two-human game (`new_multiplayer_game`, both seats
`is_ai=False`), pauses at every decision a controlled seat must make by setting
``g.pending`` and returning. The environment treats each learning agent as such a
seat: ``g.pending.player`` is the sole authority on whose turn it is (turn order
is NOT strictly alternating — the roll winner opens, blocks/splits/triggers can
belong to the non-active player, mulligan order follows `first_player`).
"""
from __future__ import annotations

from fishrl.forgetful_fish import engine as E

# All turn steps, for the "full" stops profile.
ALL_STEPS = list(E._STEPS)

# Priority-stop profiles seeded at reset via engine.set_player_stops.
#   "default" — act at own main phases + when responding to an opponent's stack
#               object (the engine's _human_should_stop default). Small decision
#               space; the agent is only asked when it can do something meaningful.
#   "full"    — take priority at every step (ablations / instant-heavy curricula).
STOPS_MODES = {
    "default": {"mine": ["main1", "main2"], "theirs": []},
    "full": {"mine": list(ALL_STEPS), "theirs": list(ALL_STEPS)},
}


def is_terminal(g) -> bool:
    return g.result.get("status") != "ongoing"


def terminal_winner(g):
    """Winning seat ("p1"/"p2") or None (draw / unfinished)."""
    return g.result.get("winner")


def abort_stranded_payment(g, text_change_mode: str) -> bool:
    """Cancel a pay decision that presents an empty mask; True if it did.

    An empty mask would make the masked policy uniform and sample an illegal action.
    If affordability gating ever lets a payment strand, every driver aborts it
    transparently: the agent never sees a cancel action, so this is not a reversible
    stall lever. Set FISH_DEBUG_STRAND to log each abort."""
    from fishrl.spaces.masking import atomic_mask
    pend = g.pending
    if pend is None or pend.type != "pay":
        return False
    if int(atomic_mask(g, pend.player, text_change_mode).sum()) != 0:
        return False
    import os
    if os.environ.get("FISH_DEBUG_STRAND"):
        print(f"[STRAND] aborting empty-mask payment: ctx={pend.context}", flush=True)
    E.cancel_payment(g, pend.player)
    return True
