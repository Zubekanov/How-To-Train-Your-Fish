"""PFSP: the priority weighting, the league sampler/bookkeeping and its checkpoint
round trip, the record-only-the-learner collector, and an end-to-end train with the
full league."""
import numpy as np
import torch

from fishrl.data.buffer import RolloutBuffer
from fishrl.obs.encoder import CRITIC_DIM, OBS_DIM
from fishrl.spaces import action_space as A
from fishrl.train.collector import collect_vs_opponent
from fishrl.train.config import Config
from fishrl.train.pfsp import LeagueMember, PFSPLeague, _FrozenSelf, priority
from fishrl.train.train_loop import build_models, make_actor, train


def _cfg(**kw):
    return Config(d_model=32, tf_layers=1, tf_heads=2, ctx_dim=64, critic_hidden=(32, 32),
                  minibatch=256, amp=False, gns_every=0, device="cpu", **kw)


def _learner(seed=0):
    return build_models(_cfg(seed=seed))


# ── priority weighting ────────────────────────────────────────────────────────
def test_priority_hard_prefers_losses():
    # You lose to A (wr 0.1) more than B (wr 0.9) -> A gets the higher weight.
    assert priority(0.1, "hard", 2.0) > priority(0.9, "hard", 2.0)
    assert priority(1.0, "hard", 2.0) == 0.0          # mastered -> zero (before eps floor)


def test_priority_var_prefers_even_matchups():
    assert priority(0.5, "var") > priority(0.1, "var")
    assert priority(0.5, "var") > priority(0.9, "var")


# ── league sampling + bookkeeping ─────────────────────────────────────────────
def test_league_from_config_has_anchors_and_ring():
    cfg = _cfg(pfsp_anchors=("random", "attacker", "heuristic"), league_size=2)
    lg = PFSPLeague.from_config(cfg)
    assert {m.name for m in lg.members()} == {"random", "attacker", "heuristic"}
    lg.add_snapshot(build_models(cfg), it=10)
    lg.add_snapshot(build_models(cfg), it=20)
    lg.add_snapshot(build_models(cfg), it=30)          # ring of 2 -> oldest evicted
    selves = [m for m in lg.members() if m.kind == "self"]
    assert [m.name for m in selves] == ["self@20", "self@30"]


def test_league_sampling_favours_hard_member():
    lg = PFSPLeague(mode="hard", p=2.0, eps=0.01,
                    anchors=[LeagueMember("easy", "random", wr=0.99),
                             LeagueMember("hard", "attacker", wr=0.05)])
    rng = np.random.default_rng(0)
    picks = [lg.sample(rng).name for _ in range(400)]
    assert picks.count("hard") > picks.count("easy") * 3


def test_league_update_moves_winrate():
    lg = PFSPLeague(wr_ema=0.5)
    m = LeagueMember("x", "random", wr=0.5)
    lg.update(m, learner_won=True)
    assert m.wr == 0.75 and m.games == 1
    lg.update(m, learner_won=False)
    assert m.wr == 0.375 and m.games == 2


def test_league_state_roundtrips_winrates_and_the_past_self_ring():
    cfg = _cfg(pfsp_anchors=("random", "attacker"), league_size=2)
    lg = PFSPLeague.from_config(cfg)
    lg.add_snapshot(_learner(seed=1), it=10)
    lg.add_snapshot(_learner(seed=2), it=20)
    rnd = next(m for m in lg.members() if m.name == "random")
    lg.update(rnd, learner_won=True)
    lg.update(lg.selves[1], learner_won=False)
    state = lg.state_dict()

    fresh = PFSPLeague.from_config(cfg)
    fresh.load_state_dict(state, make_nets=lambda: make_actor(cfg))
    got = {m.name: (m.wr, m.games) for m in fresh.members()}
    want = {m.name: (m.wr, m.games) for m in lg.members()}
    assert got == want
    assert [m.name for m in fresh.selves] == ["self@10", "self@20"]
    for a, b in zip(lg.selves, fresh.selves):
        sa, sb = a.models.actor.state_dict(), b.models.actor.state_dict()
        assert all(torch.equal(sa[k], sb[k]) for k in sa)
        assert not any(p.requires_grad for p in b.models.actor.parameters())   # frozen
    # without a net factory only the anchor EMAs come back; the ring refills later
    bare = PFSPLeague.from_config(cfg)
    bare.load_state_dict(state)
    assert not bare.selves
    assert next(m for m in bare.members() if m.name == "random").wr == rnd.wr


def test_empty_league_returns_none():
    assert PFSPLeague().sample(np.random.default_rng(0)) is None


def test_member_weight_biases_sampling():
    # Equal win-rates, but a 4x prior weight -> ~4x the picks.
    lg = PFSPLeague(mode="hard", p=2.0, eps=0.01,
                    anchors=[LeagueMember("a", "scenario", wr=0.5, weight=1.0),
                             LeagueMember("b", "scenario", wr=0.5, weight=4.0)])
    rng = np.random.default_rng(0)
    picks = [lg.sample(rng).name for _ in range(2000)]
    assert picks.count("b") > picks.count("a") * 2


# ── scenario PFSP league ──────────────────────────────────────────────────────
def test_scenario_league_filters_by_weight_and_carries_prior():
    cfg = _cfg()
    cfg.scenario_weights = {"known_threat": 1.0, "board_presence": 0.0, "deckout": 2.0}
    names = ["known_threat", "board_presence", "deckout", "unlisted"]
    sl = PFSPLeague.scenario_league(cfg, names)
    # board_presence (weight 0) is dropped; unlisted defaults to weight 1.0 and is kept.
    assert {m.name for m in sl.members()} == {"known_threat", "deckout", "unlisted"}
    assert all(m.kind == "scenario" for m in sl.members())
    assert {m.name: m.weight for m in sl.members()}["deckout"] == 2.0


def test_scenario_league_favours_the_losing_scenario():
    cfg = _cfg()
    sl = PFSPLeague.scenario_league(cfg, ["known_threat", "deckout"])
    hard = next(m for m in sl.members() if m.name == "deckout")
    easy = next(m for m in sl.members() if m.name == "known_threat")
    for _ in range(50):
        sl.update(hard, learner_won=False)   # the agent keeps losing 'deckout'
        sl.update(easy, learner_won=True)    # ...and mastering 'known_threat'
    rng = np.random.default_rng(0)
    picks = [sl.sample(rng).name for _ in range(2000)]
    assert picks.count("deckout") > picks.count("known_threat") * 3


# ── collector records only the learner, seat-balanced ─────────────────────────
def test_collect_vs_random_records_only_learner_p1():
    learner = _learner()
    opp = LeagueMember("random", "random")
    buf = collect_vs_opponent(learner.actor, opp, n_games=2, base_seed=0,
                              critic=learner.critic, max_decisions=200, learner_seat="p1")
    assert isinstance(buf, RolloutBuffer) and len(buf) > 0
    assert len(buf.games) == 2
    assert all(s.seat == "p1" for s in buf.steps)      # pinned seat honoured
    for s in buf.steps:
        assert s.x_act.shape == (OBS_DIM,) and s.crit.shape == (CRITIC_DIM,)
        assert s.mask.shape == (A.N,) and int(s.mask.sum()) > 0 and s.mask[s.action] == 1


def test_collect_vs_opponent_seat_balances_by_default():
    learner = _learner()
    opp = LeagueMember("attacker", "attacker")
    buf = collect_vs_opponent(learner.actor, opp, n_games=4, base_seed=3, max_decisions=200)
    seats = {s.seat for s in buf.steps}
    assert seats == {"p1", "p2"}                        # learner played both seats


def test_collect_vs_self_opponent():
    learner = _learner()
    frozen = _FrozenSelf(_learner(seed=5).actor)
    opp = LeagueMember("self@1", "self", models=frozen)
    buf = collect_vs_opponent(learner.actor, opp, n_games=2, base_seed=1,
                              critic=learner.critic, max_decisions=200)
    assert len(buf) > 0
    batch = buf.compute(gamma=0.99, lam=0.95)
    assert batch["x_act"].shape == (len(buf), OBS_DIM)
    assert batch["crit"].shape == (len(buf), CRITIC_DIM)


# ── end-to-end ────────────────────────────────────────────────────────────────
def test_train_with_full_pfsp_league_runs():
    cfg = _cfg(iters=2, games_per_iter=6, warmup_games=4, warmup_epochs=1,
               max_decisions=120, report_winrate_games=0, pool_frac=0.5,
               pfsp_anchors=("random", "attacker", "heuristic"), league_size=4)
    train(cfg, build_models(cfg), log=lambda *a, **k: None)
