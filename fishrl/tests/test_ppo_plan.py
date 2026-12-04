"""The PPO update's epoch plan: uniform minibatches split into per-width micros."""
import numpy as np

from fishrl.obs.encoder import T_CARD
from fishrl.train.ppo import _plan


def test_plan_covers_every_row_once_with_mixed_phases():
    rng = np.random.default_rng(0)
    lens = np.concatenate([np.full(3000, 30), np.full(2000, 60), np.full(1000, 90)])
    plan = _plan(lens, 1024, (48, 72), rng)
    assert len(plan) == round(len(lens) / 1024)
    rows = np.concatenate([i for mb in plan for _w, i in mb])
    assert sorted(rows.tolist()) == list(range(len(lens)))
    for mb in plan:
        # every minibatch draws from all three phases, each micro at a width that fits
        assert {w for w, _i in mb} == {48, 72, T_CARD}
        for w, i in mb:
            assert lens[i].max() <= w


def test_plan_folds_slivers_into_a_wider_micro():
    """A handful of short rows ride in the wider micro (exact) instead of costing a
    forward of their own. (Only a sliver at full width stays: nothing is wider.)"""
    rng = np.random.default_rng(0)
    lens = np.concatenate([np.full(10, 30), np.full(1000, 90)])
    plan = _plan(lens, 1024, (48, 72), rng)
    assert len(plan) == 1 and [(w, len(i)) for w, i in plan[0]] == [(T_CARD, 1010)]
