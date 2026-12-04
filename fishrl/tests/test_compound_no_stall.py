"""Compound builders must make monotonic progress, so the agent can't stall by
oscillating a combat selection forever (the declare_attackers PICK_A toggle was 87%
of a stalling game's decisions)."""
import numpy as np

from fishrl.spaces import action_space as A
from fishrl.spaces.compound import CompoundBuilder


def test_declare_attackers_is_add_only_in_list_order():
    b = CompoundBuilder(None, "p1", "declare_attackers", {"eligible": ["c0", "c1", "c2"]})
    m0 = b.mask()
    assert all(m0[A.aid("PICK_A", i)] for i in range(3)) and m0[A.aid("COMMIT")]
    b.feed(None, A.aid("PICK_A", 1))                 # attack with c1
    m1 = b.mask()
    # no toggle-off of c1, and c0 is behind it: {c0, c1} is built as c0 then c1 only
    assert [int(m1[A.aid("PICK_A", i)]) for i in range(3)] == [0, 0, 1] and m1[A.aid("COMMIT")]
    b.feed(None, A.aid("PICK_A", 2))
    mf = b.mask()
    assert not any(mf[A.aid("PICK_A", i)] for i in range(3)) and mf[A.aid("COMMIT")]
    assert b.attacking == ["c1", "c2"]


def test_declare_attackers_subactions_are_bounded():
    """Following any non-COMMIT legal action can only add attackers, so the builder
    finalises in at most (#creatures) steps -- no unbounded oscillation."""
    b = CompoundBuilder(None, "p1", "declare_attackers", {"eligible": ["c0", "c1", "c2"]})
    steps = 0
    while True:
        legal = np.flatnonzero(b.mask())
        pick = next((a for a in legal if A.decode(int(a))[0] != "COMMIT"), None)
        if pick is None:
            break
        b.feed(None, int(pick))
        steps += 1
        assert steps <= 3, "declare_attackers did not make monotonic progress"
    assert b.attacking == ["c0", "c1", "c2"]


def _legal(b):
    return sorted(A.decode(int(a)) for a in np.flatnonzero(b.mask()))


def test_declare_blockers_focus_commits_to_a_block_and_moves_forward():
    b = CompoundBuilder(None, "p1", "declare_blockers",
                        {"attackers": ["a0", "a1"], "eligible": ["b0", "b1"]})
    assert _legal(b) == [("COMMIT", 0), ("PICK_B", 0), ("PICK_B", 1)]
    b.feed(None, A.aid("PICK_B", 0))                 # focus attacker 0
    assert _legal(b) == [("PICK_A", 0), ("PICK_A", 1)]         # a focus is followed by a blocker
    b.feed(None, A.aid("PICK_A", 1))
    # a second blocker on a0, the next attacker, or done; never back to a0's focus
    assert _legal(b) == [("COMMIT", 0), ("PICK_A", 0), ("PICK_B", 1)]
    b.feed(None, A.aid("PICK_B", 1))
    b.feed(None, A.aid("PICK_A", 0))
    assert _legal(b) == [("COMMIT", 0)]              # no blocker left to assign
    assert b.blocks == {"a0": ["b1"], "a1": ["b0"]}


def test_discard_is_built_in_list_order():
    from fishrl.forgetful_fish.state import CardInstance, GameState, PlayerState
    g = GameState()
    g.players = {"p1": PlayerState(pid="p1"), "p2": PlayerState(pid="p2")}
    for k, name in enumerate(("Ponder", "Predict", "Brainstorm", "Memory Lapse")):
        g.objects[f"h{k}"] = CardInstance(instance_id=f"h{k}", name=name, type_line="Instant")
        g.players["p1"].hand.append(f"h{k}")
    b = CompoundBuilder(g, "p1", "discard", {"count": 2})
    assert _legal(b) == [("PICK_A", 0), ("PICK_A", 1), ("PICK_A", 2)]   # h3 leaves no second pick
    b.feed(None, A.aid("PICK_A", 1))
    assert _legal(b) == [("PICK_A", 2), ("PICK_A", 3)]


def test_fof_split_assigns_in_list_order_first_card_to_pile_one():
    b = CompoundBuilder(None, "p1", "fof_split", {"revealed": ["r0", "r1", "r2"]})
    assert _legal(b) == [("PICK_A", 0)]              # the piles are interchangeable
    b.assigned.add("r0")
    assert _legal(b) == [("PICK_A", 1), ("PICK_B", 1)]
