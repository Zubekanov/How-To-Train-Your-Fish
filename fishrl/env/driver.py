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

# Priority-stop profiles seeded at reset via engine.set_player_stops. Besides its
# stops a seat is always asked when an opponent's object is on the stack.
#   "default" -- own upkeep (before the draw: a tutor or a mill decides what is
#                drawn), own main phases, own combat (after attackers and after
#                blockers are declared) and own end step (instants after the opponent
#                has passed in main 2), plus the windows of the opponent's turn a
#                player acts in: their upkeep (before the draw), their draw step (after
#                it: a Metamorphose there makes their fish the next draw), beginning of
#                combat (before attackers), after attackers, after blockers, and their
#                end step.
#   "full"    -- every step of both turns (ablations).
# A grant with nothing to choose never reaches the agent (see `pass_idle_priority`),
# so a stop only costs a decision when the seat could actually do something.
STOPS_MODES = {
    "default": {"mine": ["upkeep", "main1", "declare_attackers", "declare_blockers", "main2",
                         "end"],
                "theirs": ["upkeep", "draw", "begin_combat", "declare_attackers",
                           "declare_blockers", "end"]},
    "full": {"mine": list(ALL_STEPS), "theirs": list(ALL_STEPS)},
}
_COMBAT_STEPS = ("declare_attackers", "declare_blockers", "combat_damage")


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


def pass_idle_priority(g, text_change_mode: str):
    """Pass a priority grant that offers the seat nothing to decide; returns None if it
    passed, else the grant's legality mask (so the caller need not rebuild it).

    Idle means PASS is the only legal action, or the grant is a combat-step window of
    a combat with no attackers and an empty stack (nothing has changed since the
    window before it). Such grants are not decisions: they are not shown to the
    agent, not recorded, and do not count toward the decision cap."""
    from fishrl.spaces.masking import atomic_mask
    pend = g.pending
    idle = g.current_step in _COMBAT_STEPS and not g.combat.attackers and not g.stack
    mask = None
    if not idle:
        mask = atomic_mask(g, pend.player, text_change_mode)
        idle = int(mask.sum()) == 1                   # PASS is always legal at priority
    if not idle:
        return mask
    if not E.pass_priority(g, pend.player):
        raise AssertionError("engine refused a pass from the seat holding priority")
    return None
