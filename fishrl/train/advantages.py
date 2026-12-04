"""Per-seat credit assignment with a single, consistent sign convention.

The critic outputs P(p1 wins). Each seat's value/return/reward is expressed in that
**seat's own frame** so one shared policy+critic is consistent whether acting as p1
or p2:

    s(p1)=+1, s(p2)=-1
    V_seat = s(seat) * (2*P(p1 win) - 1)          # in [-1, +1]
    z_seat = +1 if winner==seat, -1 if winner==opp, 0 on draw/truncation

Because both seats read the SAME P(p1 win) with opposite sign, the critic is
zero-sum-consistent: V_p1(g) == -V_p2(g) for the same state. GAE is computed over
each seat's OWN ordered decision subsequence (reward is terminal-only).
"""
from __future__ import annotations

import numpy as np

SEAT_SIGN = {"p1": 1.0, "p2": -1.0}


def p1_winprob_to_seat_value(p_p1: float, seat: str) -> float:
    return SEAT_SIGN[seat] * (2.0 * float(p_p1) - 1.0)


def seat_outcome(winner, seat: str) -> float:
    if winner is None:
        return 0.0
    return 1.0 if winner == seat else -1.0


def gae(values: np.ndarray, rewards: np.ndarray, gamma: float, lam: float,
        bootstrap: float = 0.0, forced: np.ndarray | None = None):
    """GAE over one seat's ordered subsequence WITHIN one game. `values`/`rewards`
    are seat-frame. `bootstrap` is the value after the last decision: 0 for a
    finished game (the episode has ended), or the critic's estimate for a
    TRUNCATED one (decision cap) so the cut isn't scored as a draw.

    `forced` marks the steps with a single legal action. The trace does not decay
    across one (lambda is 1 on the link into it), which at gamma 1 is exactly the
    estimate with the forced step left out of the sequence: a choice's advantage
    does not depend on how many forced steps the env happened to record after it.
    Returns (advantages, returns)."""
    T = len(values)
    adv = np.zeros(T, dtype=np.float32)
    last = 0.0
    for t in reversed(range(T)):
        v_next = values[t + 1] if t + 1 < T else bootstrap
        delta = rewards[t] + gamma * v_next - values[t]
        skip = forced is not None and t + 1 < T and forced[t + 1]
        last = delta + gamma * (1.0 if skip else lam) * last
        adv[t] = last
    return adv, adv + values
