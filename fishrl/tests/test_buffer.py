"""Rollout-buffer credit assignment: GAE must segment per (game, seat) - one game's
terminal reward never leaks into another - truncation bootstraps instead of drawing,
advantages normalise over choice rows only, and det_next links a mana-payment step to
the same seat's adjacent next decision."""
from __future__ import annotations

import numpy as np
import torch

from fishrl.data.buffer import OBS_DTYPE, RolloutBuffer, Step
from fishrl.env.aec_env import FishAEC
from fishrl.obs.encoder import OBS_DIM, OBS_IN_PAY
from fishrl.train.advantages import gae
from fishrl.train.collector import collect_games, random_act_fn


def _x(pay: bool = False) -> np.ndarray:
    x = np.zeros(OBS_DIM, dtype=OBS_DTYPE)
    x[OBS_IN_PAY] = 1.0 if pay else 0.0
    return x


def _step(seat, gid, winner, value=0.0, truncated=False, forced=False, pay=False):
    mask = np.array([1, 0] if forced else [1, 1], dtype=np.int8)
    return Step(seat=seat, x_act=_x(pay), mask=mask, action=0, logp=0.0, value=value,
                crit=np.zeros(3, dtype=OBS_DTYPE), winner=winner, game_id=gid,
                truncated=truncated)


# -- per-game GAE segmentation --
def test_gae_segments_per_game_no_cross_game_leak():
    # Two games for the same seat, opposite outcomes, zero critic values. With
    # gamma=lam=1 each game's advantage is its own terminal +-1 at every step.
    # The old seat-only partition scored game 0 as a draw whose tail bootstrapped
    # into game 1 - its steps would NOT carry +1.
    buf = RolloutBuffer()
    buf.steps = [_step("p1", 0, "p1") for _ in range(3)] + \
                [_step("p1", 1, "p2") for _ in range(3)]
    buf.games = ["p1", "p2"]
    batch = buf.compute(gamma=1.0, lam=1.0)
    a = batch["adv"].numpy()
    assert (a[:3] > 0).all(), "winning game's steps must all carry positive advantage"
    assert (a[3:] < 0).all(), "losing game's steps must all carry negative advantage"
    # pre-normalization the magnitudes are exactly 1 everywhere -> post-normalization
    # they stay equal; any cross-game bootstrap would skew the boundary steps
    assert np.allclose(np.abs(a), np.abs(a[0]))


def test_gae_seat_segments_within_game_still_separate():
    # One game, both seats interleaved: winner's steps positive, loser's negative.
    buf = RolloutBuffer()
    buf.steps = [_step("p1", 0, "p1"), _step("p2", 0, "p1"),
                 _step("p1", 0, "p1"), _step("p2", 0, "p1")]
    buf.games = ["p1"]
    a = buf.compute(gamma=1.0, lam=1.0)["adv"].numpy()
    assert (a[[0, 2]] > 0).all() and (a[[1, 3]] < 0).all()


def test_merge_renumbers_game_ids():
    a, b = RolloutBuffer(), RolloutBuffer()
    a.steps, a.games = [_step("p1", 0, "p1")], ["p1"]
    b.steps, b.games = [_step("p1", 0, "p2")], ["p2"]
    a.merge(b)
    assert [s.game_id for s in a.steps] == [0, 1]
    assert a.games == ["p1", "p2"]
    # and the segments stay separate: opposite signs even though both were game_id 0
    adv = a.compute(gamma=1.0, lam=1.0)["adv"].numpy()
    assert adv[0] > 0 > adv[1]


def test_truncated_game_bootstraps_instead_of_drawing():
    # A confident position (value 0.8) cut by the decision cap must NOT be scored
    # as a draw (reward 0, bootstrap 0 -> advantage ~ -0.8 at the tail).
    v = np.full(4, 0.8, dtype=np.float32)
    r = np.zeros(4, dtype=np.float32)
    adv_cut, _ = gae(v, r, gamma=0.99, lam=0.95, bootstrap=0.8)
    adv_draw, _ = gae(v, r, gamma=0.99, lam=0.95, bootstrap=0.0)
    assert abs(adv_cut[-1]) < 0.05          # ~neutral: outcome unknown, not "you drew"
    assert adv_draw[-1] < -0.7
    # end-to-end through compute(): normalization centres/rescales, so anchor the
    # scale with a symmetric win + loss pair and compare the SAME cut game scored
    # both ways. Bootstrapped, its advantages sit near the middle of the +-1
    # anchors; scored as a draw (truncated=False, winner None) they get dragged
    # down toward the loss cluster.
    def _mixed(truncated):
        buf = RolloutBuffer()
        buf.steps = ([_step("p1", 0, "p1", value=0.0) for _ in range(3)]
                     + [_step("p1", 1, None, value=0.8, truncated=truncated) for _ in range(3)]
                     + [_step("p1", 2, "p2", value=0.0) for _ in range(3)])
        buf.games = ["p1", None, "p2"]
        return buf.compute(gamma=0.99, lam=0.95)["adv"].numpy()

    a_boot, a_draw = _mixed(True), _mixed(False)
    cut_boot, cut_draw = a_boot[3:6], a_draw[3:6]
    win_b, loss_b = a_boot[:3].mean(), a_boot[6:].mean()
    # draw-scoring punishes the confident cut game; bootstrapping stays ~neutral
    assert (cut_boot > cut_draw + 0.3).all(), (cut_boot, cut_draw)
    assert abs(cut_boot.mean()) < 0.5 * abs(loss_b), (cut_boot, loss_b)
    assert cut_draw.mean() < 0.4 * loss_b < 0        # dragged toward the loss cluster


# -- per-seat advantage weighting --
def _seat_weight_buffer():
    """Balanced 1-step games so pre-normalization advantages are mean-zero: p1
    seg [0.8, -0.8], p2 seg [0.7, -0.7]. Mean-zero makes joint normalization a pure
    rescale, so the p1:p2 magnitude ratio is preserved exactly and p1_adv_weight
    scales it cleanly."""
    buf = RolloutBuffer()
    buf.steps = [_step("p1", 0, "p1", value=0.2),    # adv +0.8
                 _step("p1", 1, "p2", value=-0.2),   # adv -0.8
                 _step("p2", 2, "p2", value=0.3),    # adv +0.7
                 _step("p2", 3, "p1", value=-0.3)]   # adv -0.7
    buf.games = ["p1", "p2", "p2", "p1"]
    return buf


def test_p1_adv_weight_default_is_identity():
    a0 = _seat_weight_buffer().compute(gamma=1.0, lam=1.0)["adv"].numpy()
    a1 = _seat_weight_buffer().compute(gamma=1.0, lam=1.0, p1_adv_weight=1.0)["adv"].numpy()
    assert np.allclose(a0, a1), "p1_adv_weight=1.0 must reproduce the historic update"


def test_p1_adv_weight_scales_p1_relative_to_p2():
    def ratio(w):
        a = _seat_weight_buffer().compute(gamma=1.0, lam=1.0, p1_adv_weight=w)["adv"].numpy()
        return np.linalg.norm(a[:2]) / np.linalg.norm(a[2:])   # ||p1|| / ||p2||
    r1, r2 = ratio(1.0), ratio(2.0)
    assert r2 > r1                                    # p1 gets more gradient weight
    assert np.isclose(r2 / r1, 2.0, atol=1e-4)        # exactly 2x on mean-zero data
    # p2's own sign structure is untouched (still one win, one loss)
    a = _seat_weight_buffer().compute(gamma=1.0, lam=1.0, p1_adv_weight=2.0)["adv"].numpy()
    assert a[2] > 0 > a[3]


# -- choice-row normalisation --
def test_adv_normalised_over_choice_rows_only():
    # Forced steps (one legal action) carry no policy gradient, so they must not
    # shift the normalisation statistics: the choice rows alone are mean 0 / std 1.
    buf = RolloutBuffer()
    buf.steps = ([_step("p1", 0, "p1", value=0.1 * k) for k in range(3)]
                 + [_step("p1", 0, "p1", value=-0.9, forced=True) for _ in range(4)]
                 + [_step("p2", 0, "p1", value=0.2 * k) for k in range(3)])
    buf.games = ["p1"]
    batch = buf.compute(gamma=1.0, lam=1.0)
    hc = batch["has_choice"].numpy()
    assert hc.tolist() == [True] * 3 + [False] * 4 + [True] * 3
    a = batch["adv"].numpy()[hc]
    assert abs(a.mean()) < 1e-5 and abs(a.std() - 1.0) < 1e-4


# -- det_next pairs --
def test_det_next_links_payment_steps_to_the_adjacent_same_seat_step():
    buf = RolloutBuffer()
    buf.steps = [_step("p1", 0, "p1", pay=True),    # 0 -> 1 (adjacent, same seat)
                 _step("p1", 0, "p1"),              # 1: not a payment step
                 _step("p1", 0, "p1", pay=True),    # 2: next decision is the opponent's
                 _step("p2", 0, "p1", pay=True),    # 3 -> 4
                 _step("p2", 0, "p1", pay=True),    # 4: next p2 step is in another game
                 _step("p2", 1, "p2"),
                 _step("p1", 1, "p2", pay=True)]    # 6: last step of its segment
    buf.games = ["p1", "p2"]
    det = buf.compute(gamma=1.0, lam=1.0)["det_next"].numpy()
    assert det.tolist() == [1, -1, -1, 4, -1, -1, -1]


def test_batch_keys_and_labels():
    buf = RolloutBuffer()
    buf.steps = [_step("p1", 0, "p1"), _step("p2", 0, "p1"), _step("p1", 1, None, truncated=True)]
    buf.games = ["p1", None]
    batch = buf.compute(gamma=0.99, lam=0.95)
    assert set(batch) >= {"x_act", "crit", "mask", "action", "old_logp", "adv", "ret_p1",
                          "det_next", "has_choice", "value", "seat_sign", "y_p1", "valid",
                          "deckout_valid"}
    assert batch["seat_sign"].tolist() == [1.0, -1.0, 1.0]
    assert batch["y_p1"].tolist() == [1.0, 1.0, 0.0]
    assert batch["valid"].tolist() == [1.0, 1.0, 0.0]
    assert batch["x_act"].dtype == torch.float16 and batch["x_act"].shape == (3, OBS_DIM)


def test_collect_games_meta_carries_first_player_and_turns():
    # 2026-08-29 full-population telemetry: the per-game meta rides first_player,
    # end turn_number and the deckout flag so the trainer can aggregate
    # on-the-play winrate / game pace / ending mix over ALL training games.
    env = FishAEC(max_decisions=200)
    buf = collect_games(env, random_act_fn(np.random.default_rng(3)), 2, 20,
                        critic=None, max_decisions=200)
    assert len(buf.meta) == len(buf.games) == 2
    for gm in buf.meta:
        assert set(gm) >= {"truncated", "deckout", "first", "turns"}
        assert gm["first"] in ("p1", "p2")
        assert gm["turns"] >= 1
        assert isinstance(gm["deckout"], bool)


def test_collect_games_records_zero_step_games():
    # buf.games must carry one entry per game even if a game yields steps for only
    # one seat or ends early - league updates count games, not transitions.
    env = FishAEC(max_decisions=200)
    buf = collect_games(env, random_act_fn(np.random.default_rng(1)), 3, 10,
                        critic=None, max_decisions=200)
    assert len(buf.games) == 3
    assert all(w in ("p1", "p2", None) for w in buf.games)
    # every step's game_id indexes into games and matches its winner label
    for s in buf.steps:
        assert buf.games[s.game_id] == s.winner


def test_columnar_compute_matches_step_compute():
    """The trainer's Step-free path must produce the identical batch."""
    import torch
    from fishrl.data.buffer import RolloutBuffer, pack_steps
    rng = np.random.default_rng(0)

    def game(gid, seat_seq, winner, truncated=False):
        b = RolloutBuffer()
        for i, seat in enumerate(seat_seq):
            b.add(Step(seat=seat, x_act=rng.random(OBS_DIM).astype(OBS_DTYPE),
                       mask=np.array([1, i % 2, 1], np.int8), action=i % 3, logp=-0.3 * i,
                       value=float(rng.random() - 0.5),
                       crit=rng.random(3).astype(OBS_DTYPE), winner=winner, game_id=0,
                       truncated=truncated, deckout_end=winner == "p2"))
        b.games = [winner]; b.meta = [{"truncated": truncated}]
        return b

    games = [game(0, ["p1", "p1", "p2", "p1", "p2"], "p1"),
             game(1, ["p2", "p2", "p1"], "p2"),
             game(2, ["p1", "p2", "p2"], None, truncated=True)]
    # columnar merge from packed per-game dicts (pack BEFORE the Step merge mutates ids)
    c = RolloutBuffer()
    for g in games:
        d = pack_steps(g.steps); d["games"] = list(g.games); d["meta"] = list(g.meta)
        gb = RolloutBuffer(games=g.games, meta=g.meta); gb.set_cols([d])
        c.merge(gb)
    # Step-backed merge
    a = RolloutBuffer()
    for g in games:
        a.merge(g)
    assert c.columnar and len(c) == len(a) == 11 and c.games == a.games
    ba, bc = a.compute(0.99, 0.9, p1_adv_weight=1.5), c.compute(0.99, 0.9, p1_adv_weight=1.5)
    assert set(ba) == set(bc)
    for k in ba:
        assert torch.equal(ba[k], bc[k]), k
    # lazy Step materialisation still works for per-step consumers
    assert c.steps[5].seat == "p2" and c.steps[5].game_id == 1


def test_device_column_assembly_matches_host():
    """buf.device set -> columns are assembled into device tensors; values identical."""
    import torch
    from fishrl.data.buffer import RolloutBuffer, pack_steps
    rng = np.random.default_rng(1)
    c = RolloutBuffer()
    for g in range(3):
        b = RolloutBuffer()
        for i in range(4):
            b.add(Step(seat="p1", x_act=rng.random(OBS_DIM).astype(OBS_DTYPE),
                       mask=np.array([1, 1, 0], np.int8), action=i, logp=-0.1, value=0.2,
                       crit=rng.random(3).astype(OBS_DTYPE), winner="p1", game_id=0))
        b.games = ["p1"]; b.meta = [{"truncated": False}]
        d = pack_steps(b.steps); d["games"] = b.games; d["meta"] = b.meta
        gb = RolloutBuffer(games=b.games, meta=b.meta); gb.set_cols([d]); c.merge(gb)
    host = c.compute(0.99, 0.9)
    c._colcache = {}
    c.device = "cpu"                                     # exercises _dev_concat on CPU
    dev = c.compute(0.99, 0.9)
    for k in host:
        assert torch.equal(host[k], dev[k].cpu()), k
    assert torch.is_tensor(c.column("x_act")) and c.column("x_act").shape == (12, OBS_DIM)
