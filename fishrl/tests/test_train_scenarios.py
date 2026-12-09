"""Scenarios as PFSP league members in train(): scenario games merge into the PPO
buffer and the members' per-scenario EMAs update."""
from __future__ import annotations

from fishrl.train import scenarios as scn_mod
from fishrl.train.config import Config
from fishrl.train.scenarios.board_presence import BoardPresenceScenario
from fishrl.train.train_loop import build_models, train


def _small_pool(name: str, scn_cls):
    """Seed the scenario singleton cache with a small-pool instance so the train
    smoke test doesn't build the full 200-snapshot pool."""
    s = scn_cls()
    s.pool_n, s.pool_max_games = 4, 3000
    scn_mod._INSTANCES[name] = s
    return s


def _only(name: str) -> dict:
    """Weights whitelisting ONE scenario. Explicit zeros matter: a name missing
    from scenario_weights defaults to weight 1.0 (so newly registered scenarios
    auto-join in production), so a single-entry dict does NOT exclude the rest."""
    from fishrl.train.scenarios import scenario_names
    return {n: (1.0 if n == name else 0.0) for n in scenario_names()}


def test_train_scenarios_in_pool_mode():
    # Scenarios as MAIN-league members: with no other anchors and no past-self ring,
    # every pool draw is a scenario game, so the pool path must build the scenario
    # pool, count games into scen_mix (not opp_mix), and update the member's EMA.
    _small_pool("board_presence", BoardPresenceScenario)
    cfg = Config(iters=2, games_per_iter=4, warmup_games=2, warmup_epochs=1,
                 max_decisions=300, report_winrate_games=0,
                 pool_frac=0.5, pfsp_anchors=(), league_size=0,
                 scenarios_in_pool=True,
                 scenario_weights=_only("board_presence"))
    lines = []
    m = build_models(cfg)
    train(cfg, m, log=lines.append)
    assert scn_mod._INSTANCES["board_presence"]._pool
    # the final report carries the [scenario] line with the pool-mode counts/wr
    scen_lines = [ln for ln in lines if ln.startswith("[scenario")]
    assert scen_lines and "board_presence=" in scen_lines[-1]
    # 2 iters x 2 pool games each -> 4 scenario games counted
    assert "games=4" in scen_lines[-1]


def test_scripted_scenario_games_are_counted_by_bot(tmp_path):
    """Each decided scripted scenario game lands under the bot its seed drew; the
    per-bot counts add up to the window's scripted totals."""
    import json

    from fishrl.train import checkpoint as ckpt
    from fishrl.train import stats as stats_io
    from fishrl.train.scenarios.constructed import FishWar

    class TwoBots(FishWar):
        engine_profiles = ("heuristic_1_3", "heuristic_1_4")

    scn = _small_pool("fish_war", TwoBots)
    cfg = Config(iters=3, games_per_iter=8, warmup_games=2, warmup_epochs=1,
                 max_decisions=1500, report_winrate_games=0, report_every_seconds=1e9,
                 pool_frac=1.0, pfsp_anchors=(), league_size=0,
                 scenarios_in_pool=True, scenario_selfplay_frac=0.5,
                 scenario_weights=_only("fish_war"), ckpt_dir=str(tmp_path),
                 d_model=32, tf_layers=1, tf_heads=2, ctx_dim=64, critic_hidden=(32, 32),
                 amp=False, gns_every=0)
    lines = []
    try:
        train(cfg, build_models(cfg), log=lines.append,
              checkpoint_path=ckpt.latest_path(str(tmp_path)))
    finally:
        scn_mod.set_scenario_selfplay(0.0)
    with open(stats_io.stats_path(str(tmp_path))) as f:
        rec = json.load(f)["reports"][-1]
    by_bot = rec["scenario_bot_wr_win"]["fish_war"]
    mode = rec["scenario_selfplay"]
    assert set(by_bot) <= set(scn.engine_profiles) and mode["n_script"] > 0
    assert sum(g for _, g in by_bot.values()) == mode["n_script"]
    assert sum(w for w, _ in by_bot.values()) == round(mode["wr_script"] * mode["n_script"])
    scen_line = [ln for ln in lines if ln.startswith("[scenario")][-1]
    for bot, (w, g) in by_bot.items():
        token = "h" + bot.split("heuristic_")[1].replace("_", "")
        assert f" {token}={w / g:.2f}({g})" in scen_line, scen_line
