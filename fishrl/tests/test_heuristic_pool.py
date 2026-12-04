"""The heuristic curriculum pool: the learning policy (p1) plays the engine
heuristic AI (p2), and ONLY p1's transitions are buffered (p2 is off-policy)."""
import numpy as np

from fishrl.data.buffer import RolloutBuffer
from fishrl.obs.encoder import CRITIC_DIM, OBS_DIM
from fishrl.spaces import action_space as A
from fishrl.train.collector import collect_heuristic_games
from fishrl.train.config import Config
from fishrl.train.train_loop import build_models, train


def _cfg(**kw):
    return Config(d_model=32, tf_layers=1, tf_heads=2, ctx_dim=64, critic_hidden=(32, 32),
                  minibatch=256, amp=False, gns_every=0, device="cpu", **kw)


def test_collect_heuristic_games_only_records_p1():
    m = build_models(_cfg())
    buf = collect_heuristic_games(m.actor, n_games=3, base_seed=0, critic=m.critic,
                                  max_decisions=400)
    assert isinstance(buf, RolloutBuffer)
    assert len(buf) > 0, "no p1 decisions collected"
    assert len(buf.games) == 3
    # Every recorded transition is the learning seat - never the heuristic's.
    assert all(s.seat == "p1" for s in buf.steps)
    for s in buf.steps:
        assert s.x_act.shape == (OBS_DIM,)
        assert s.crit.shape == (CRITIC_DIM,)
        assert s.mask.shape == (A.N,)
        assert int(s.mask.sum()) > 0                 # a real, legal decision
        assert s.mask[s.action] == 1                 # chosen action was legal
        assert -1.0 <= s.value <= 1.0                # filled by the critic pass
        assert s.winner in ("p1", "p2", None)        # back-filled per game
    assert any(s.value != 0.0 for s in buf.steps)


def test_buffer_computes_a_trainable_batch():
    m = build_models(_cfg())
    buf = collect_heuristic_games(m.actor, n_games=2, base_seed=1, critic=m.critic,
                                  max_decisions=400)
    batch = buf.compute(gamma=0.99, lam=0.95)
    n = len(buf)
    assert batch["x_act"].shape == (n, OBS_DIM)
    assert batch["crit"].shape == (n, CRITIC_DIM)
    assert (batch["seat_sign"] == 1.0).all()
    # every decided game labels its steps; only decision-cap cuts are unlabelled
    decided = sum(1 for s in buf.steps if not s.truncated)
    assert float(batch["valid"].sum()) == decided


def test_train_with_heuristic_pool_runs():
    """A tiny bounded run with a heuristic-only pool exercises the merged-buffer path."""
    cfg = _cfg(iters=2, games_per_iter=4, warmup_games=4, warmup_epochs=1,
               max_decisions=120, report_winrate_games=0, pool_frac=0.5,
               pfsp_anchors=("heuristic",), league_size=0)
    train(cfg, build_models(cfg), log=lambda *a, **k: None)
