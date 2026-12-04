"""Checkpoint durability + resume continuity.

Pure-module tests (atomic write, milestone rotation) are instant; the train()-based tests
use a tiny config (few warmup games, short games, 1-game win-rate panel) to stay fast.
"""
import glob
import os

import pytest
import torch

from fishrl.obs.encoder import LAYOUT_ID
from fishrl.train import checkpoint as ckpt
from fishrl.train.config import Config
from fishrl.train.train_loop import _rng_state, _set_rng_state, build_models, train


def test_set_rng_state_survives_map_location_move():
    """Regression: resume loads the payload with map_location=cfg.device, so a
    --gpu resume hands _set_rng_state CUDA-moved ByteTensors -- torch requires
    CPU ones ("RNG state must be a torch.ByteTensor"). The restore must coerce;
    on CPU the coercion is a no-op (the ODROID path is bit-identical)."""
    rng = _rng_state("cpu")
    _set_rng_state(rng)                                  # CPU round trip
    if torch.cuda.is_available():
        moved = {"torch": rng["torch"].to("cuda"), "numpy": rng["numpy"]}
        _set_rng_state(moved)                            # the exact live crash case
        cuda_rng = _rng_state("cuda")
        cuda_rng["torch"] = cuda_rng["torch"].to("cuda")
        cuda_rng["cuda"] = [s.to("cuda") for s in cuda_rng["cuda"]]
        _set_rng_state(cuda_rng)
    # determinism survives the coercion
    before = _rng_state("cpu")
    a = torch.rand(4)
    _set_rng_state(before)
    b = torch.rand(4)
    assert torch.equal(a, b)

# The train()-based integration tests spin up warmup + a win-rate panel (~40s) and so are
# opt-in, matching the project's preference for a fast default suite. The pure-module tests
# below (atomic write, milestone rotation) are instant and always run.
slow = pytest.mark.skipif(
    not os.environ.get("FISHRL_SLOW_TESTS"),
    reason="slow train()-based test; set FISHRL_SLOW_TESTS=1 to run")


def _cfg(**kw) -> Config:
    # Aggressively tiny so the suite stays fast: short games, one warmup/collect game, and a
    # huge report interval so only ONE final win-rate panel runs per train() call (the panel
    # is the expensive part). checkpoint_every_seconds=0 still saves latest.pt every iter.
    # lr_warmup_iters=0 keeps the optimiser LR at exactly lr_actor / lr_critic.
    base = dict(warmup_games=1, warmup_epochs=1, games_per_iter=1, minibatch=128,
                max_decisions=20, report_winrate_games=1,
                report_every_seconds=1e9, checkpoint_every_seconds=0.0,
                d_model=32, tf_layers=1, tf_heads=2, ctx_dim=64, critic_hidden=(32, 32),
                lr_warmup_iters=0, amp=False, gns_every=0)
    base.update(kw)
    return Config(**base)


def test_atomic_write_leaves_no_temp(tmp_path):
    path = str(tmp_path / "latest.pt")
    ckpt.save_checkpoint(path, {"done": 7})
    assert ckpt.load_checkpoint(path)["done"] == 7
    assert not os.path.exists(path + ".tmp")


def test_milestone_rotation_keeps_last_n(tmp_path):
    for done in range(1, 6):
        ckpt.save_milestone(str(tmp_path), done, {"done": done}, keep_last=3)
    steps = sorted(os.path.basename(x) for x in glob.glob(str(tmp_path / "step_*.pt")))
    assert steps == ["step_00000003.pt", "step_00000004.pt", "step_00000005.pt"]


def test_archives_are_permanent_and_survive_milestone_pruning(tmp_path):
    # Archives write atomically and load back...
    apath = ckpt.save_archive(str(tmp_path), 10_000, {"done": 10_000})
    assert os.path.basename(apath) == "archive_00010000.pt"
    assert ckpt.load_checkpoint(apath)["done"] == 10_000
    assert not os.path.exists(apath + ".tmp")
    # ...and the milestone prune (glob step_*.pt) never touches them, no matter
    # how many milestones roll past.
    for done in range(1, 8):
        ckpt.save_milestone(str(tmp_path), done, {"done": done}, keep_last=2)
    assert os.path.exists(apath)
    assert len(glob.glob(str(tmp_path / "step_*.pt"))) == 2


def test_config_from_checkpoint_lr_and_league_every():
    """lr_actor / lr_critic / league_every are runtime knobs: the saved config does
    not pin them (they fall back to the defaults), and CLI-derived overrides win --
    the plumbing behind them being resume-tunable."""
    from fishrl.train.train_loop import _arch_record, config_from_checkpoint
    cd = _arch_record(Config(lr_actor=1e-5, league_every=4))
    cfg = config_from_checkpoint(cd)
    assert cfg.lr_actor == pytest.approx(3e-4) and cfg.lr_critic == pytest.approx(3e-4)
    assert cfg.league_every == 1
    cfg2 = config_from_checkpoint(cd, lr_actor=1.5e-4, lr_critic=1e-4, league_every=8)
    assert cfg2.lr_actor == pytest.approx(1.5e-4) and cfg2.lr_critic == pytest.approx(1e-4)
    assert cfg2.league_every == 8


@slow
def test_resume_reasserts_lr_onto_loaded_optimizers(tmp_path):
    """The optimizer state_dicts carry the launch-time LRs; a resume must re-assert
    the config's lr_actor / lr_critic onto the loaded param_groups (otherwise the LR
    flags are inert on every resumed lineage -- the 300h-at-3e-4 trap)."""
    def lrs(path):
        o = ckpt.load_checkpoint(path)["optim"]
        return o["actor"]["param_groups"][0]["lr"], o["critic"]["param_groups"][0]["lr"]

    latest = ckpt.latest_path(str(tmp_path))
    cfg = _cfg(iters=1, seed=5)
    train(cfg, build_models(cfg), checkpoint_path=latest)
    assert lrs(latest) == (pytest.approx(cfg.lr_actor), pytest.approx(cfg.lr_critic))

    cfg2 = _cfg(iters=2, seed=5, lr_actor=1.5e-4, lr_critic=1e-4)
    train(cfg2, build_models(cfg2), resume_path=latest, checkpoint_path=latest)
    assert lrs(latest) == (pytest.approx(1.5e-4), pytest.approx(1e-4))


@slow
def test_league_every_spaces_past_self_snapshots(tmp_path):
    """The past-self ring fills at every status report, then takes a snapshot only
    every league_every-th report. With report_every_seconds=0 every iteration
    reports: a 2-slot ring with league_every=3 over 6 iterations keeps the two
    newest snapshots, which are 3 reports apart once the ring is full (the fill-up
    pair would be 1 apart)."""
    latest = ckpt.latest_path(str(tmp_path))
    cfg = _cfg(iters=6, seed=5, report_every_seconds=0.0,
               report_winrate_games=0, league_size=2, league_every=3)
    train(cfg, build_models(cfg), checkpoint_path=latest)
    its = sorted(int(s["name"].split("@")[1])
                 for s in ckpt.load_checkpoint(latest)["league"]["selves"])
    assert len(its) == 2 and its[1] - its[0] == 3


@slow
def test_report_save_pairs_the_policy_with_the_previous_reports(tmp_path):
    """The eval panel plays a checkpoint's `models` against its `frozen`. A
    report-time save therefore carries the PREVIOUS report's policy as the anchor,
    and a run resumed from it goes on from the anchor the saving run rolled to."""
    latest = ckpt.latest_path(str(tmp_path))
    cfg = _cfg(iters=2, seed=5, report_every_seconds=0.0, report_winrate_games=0)
    train(cfg, build_models(cfg), checkpoint_path=latest)
    p = ckpt.load_checkpoint(latest)
    assert p["done"] == 2 and p["frozen_it"] == 1 and p["at_report"]
    assert any(not torch.equal(v, p["frozen"]["actor"][k])
               for k, v in p["models"]["actor"].items())
    policy_at_2 = p["models"]["actor"]

    # resumed and stopped before it trains again: the file still holds that pair
    train(cfg, build_models(cfg), resume_path=latest, checkpoint_path=latest)
    p = ckpt.load_checkpoint(latest)
    assert p["done"] == 2 and p["frozen_it"] == 1 and p["at_report"]
    assert any(not torch.equal(v, p["frozen"]["actor"][k])
               for k, v in p["models"]["actor"].items())

    cfg2 = _cfg(iters=3, seed=5, report_every_seconds=0.0, report_winrate_games=0)
    train(cfg2, build_models(cfg2), resume_path=latest, checkpoint_path=latest)
    p = ckpt.load_checkpoint(latest)
    assert p["done"] == 3 and p["frozen_it"] == 2
    assert all(torch.equal(v, policy_at_2[k]) for k, v in p["frozen"]["actor"].items())


@slow
def test_a_collection_failure_leaves_a_checkpoint_to_resume(tmp_path, monkeypatch):
    """When the collector gives up for good the session ends, but on a save of the
    state at that iteration boundary, so the launcher's restart loses nothing."""
    from fishrl.train.pcollect import ParallelCollector
    latest = ckpt.latest_path(str(tmp_path))
    real, calls = ParallelCollector.gather, []

    def gather(self, items, n):
        calls.append(n)
        if len(calls) == 3:
            raise BrokenPipeError("the inference server is gone")
        return real(self, items, n)
    monkeypatch.setattr(ParallelCollector, "gather", gather)
    cfg = _cfg(iters=5, seed=5, collect_workers=1, checkpoint_every_seconds=1e9,
               report_winrate_games=0)
    with pytest.raises(BrokenPipeError):
        train(cfg, build_models(cfg), checkpoint_path=latest)
    assert ckpt.load_checkpoint(latest)["done"] == 2


@slow
def test_too_many_game_errors_end_the_session_with_the_count_saved(tmp_path, monkeypatch):
    """One game of every iteration raises in its worker: each is skipped and logged,
    and past the limit the trainer saves, with the run's count in the checkpoint, and
    raises the error the launchers do not resume."""
    from fishrl.train.pcollect import ParallelCollector
    from fishrl.train.train_loop import TooManyGameErrors
    latest = ckpt.latest_path(str(tmp_path))
    real = ParallelCollector.submit

    def submit(self, m, specs, it, per_game=False):
        specs[1] = {"kind": "scenario", "name": "no_such_scenario", "seed": 1}
        return real(self, m, specs, it, per_game)
    monkeypatch.setattr(ParallelCollector, "submit", submit)
    cfg = _cfg(iters=20, seed=5, collect_workers=1, games_per_iter=2,
               checkpoint_every_seconds=1e9, report_winrate_games=0)
    lines: list = []
    with pytest.raises(TooManyGameErrors):
        train(cfg, build_models(cfg), checkpoint_path=latest, log=lines.append)
    assert sum("game skipped" in line for line in lines) == 5
    p = ckpt.load_checkpoint(latest)
    assert p["game_errors"] == 5 and p["done"] == 4


@slow
def test_resume_continues_iteration_and_restores_state(tmp_path):
    latest = ckpt.latest_path(str(tmp_path))
    cfg = _cfg(iters=1, seed=5)
    train(cfg, build_models(cfg), checkpoint_path=latest)
    p = ckpt.load_checkpoint(latest)
    assert p["done"] == 1
    assert p["optim"]["actor"]["state"]          # Adam moment buffers were persisted
    assert p["optim"]["critic"]["state"]
    assert p["config"]["layout_id"] == LAYOUT_ID
    assert set(p["rng"]) >= {"torch", "numpy"}
    assert p["warmup_done"] is True

    # resume to a higher cap -> continues the counter, does NOT restart from 0
    cfg2 = _cfg(iters=3, seed=5)
    train(cfg2, build_models(cfg2), resume_path=latest, checkpoint_path=latest)
    assert ckpt.load_checkpoint(latest)["done"] == 3
    # at most keep_last milestones survive
    assert len(glob.glob(str(tmp_path / "step_*.pt"))) <= cfg2.keep_last_checkpoints


@slow
def test_train_writes_stats_report(tmp_path):
    import json

    from fishrl.train import stats as stats_io

    latest = ckpt.latest_path(str(tmp_path))
    cfg = _cfg(iters=1, seed=5)                  # report_winrate_games=1 -> inline panel -> eval row
    train(cfg, build_models(cfg), checkpoint_path=latest)
    with open(stats_io.stats_path(str(tmp_path))) as f:
        data = json.load(f)
    assert len(data["reports"]) == 1            # the final emit() appended one datapoint
    rec = data["reports"][0]
    assert rec["it"] == 1 and rec["source"] == "live"
    for k in ("policy_loss", "critic_loss", "entropy", "critic_brier"):
        assert k in rec
    # win-rate POINT ESTIMATES are not on report rows (they live in "evals"); the
    # harvested [wins, games] counts (wr_train, since the relay work) are allowed.
    assert not any(k.startswith("wr_") for k in rec if k != "wr_train")
    assert len(data["evals"]) == 1              # the inline panel went to the eval array instead
    ev = data["evals"][0]
    assert ev["it"] == 1 and ev["source"] == "inline" and "heuristic" in ev


@slow
def test_resume_rejects_layout_mismatch(tmp_path):
    latest = ckpt.latest_path(str(tmp_path))
    cfg = _cfg(iters=1, seed=1)
    train(cfg, build_models(cfg), checkpoint_path=latest)
    p = ckpt.load_checkpoint(latest)
    p["config"]["layout_id"] = "000000000000"           # weights from another encoder layout
    ckpt.save_checkpoint(latest, p)
    cfg2 = _cfg(iters=2, seed=1)
    with pytest.raises(ValueError, match="layout"):
        train(cfg2, build_models(cfg2), resume_path=latest, checkpoint_path=latest)


@slow
def test_report_row_by_turn_calibration(tmp_path):
    """Report rows carry BOTH by-turn calibration series: critic_turn stays the last
    batch's (the high-variance visual read), critic_turn_win aggregates every batch
    scored in the window (3 iterations here) -- so its totals can only be larger."""
    import json

    from fishrl.train import stats as stats_io

    latest = ckpt.latest_path(str(tmp_path))
    # max_decisions must let games FINISH: truncated games carry no outcome (valid=0),
    # and with none finished critic_metrics returns {"n": 0} -> critic_turn null.
    cfg = _cfg(iters=3, seed=5, warmup_games=0, report_winrate_games=0,
               max_decisions=800)
    train(cfg, build_models(cfg), checkpoint_path=latest)
    with open(stats_io.stats_path(str(tmp_path))) as f:
        data = json.load(f)
    rec = data["reports"][-1]
    assert rec["iters"] == 3
    ct, ctw = rec["critic_turn"], rec["critic_turn_win"]
    # bucket keys are window-pooled like critic_turn_win (turn-0 rows pool in slots only)
    bucket_n = sum(rec[f"critic_n_{lbl}"] for lbl in ("t1_10", "t11_20", "t21_30", "t31p"))
    assert sum(ct["n"]) > 0 and sum(ct["n"]) <= sum(ctw["n"]) and bucket_n <= sum(ctw["n"])
    assert rec["critic_calib_n"] == sum(ctw["n"])
    # window series covers the per-batch one and never loses rows
    assert sum(ctw["n"]) >= sum(ct["n"])
    for arr in (ct, ctw):
        assert all((b is None) == (n == 0) for n, b in zip(arr["n"], arr["brier"]))
        assert all(b is None or 0.0 <= b <= 1.0 for b in arr["brier"])


@slow
def test_report_windows_tile_every_iteration_across_restarts(tmp_path):
    """No game goes unreported: the checkpoint carries the open report window, so a
    run resumed after a crash continues it (the closing report covers the carried
    iterations too), and the rows tile the iteration axis with games summing to the
    cumulative games_done."""
    import json

    from fishrl.eval.coverage import audit
    from fishrl.train import stats as stats_io

    latest = ckpt.latest_path(str(tmp_path))
    cfg = _cfg(iters=2, seed=5, games_per_iter=2, report_winrate_games=0)
    train(cfg, build_models(cfg), checkpoint_path=latest)
    p = ckpt.load_checkpoint(latest)
    assert p["games_done"] == 4 and p["window"]["win_iters"] == 0   # flushed by final emit

    # a crash mid-window: the checkpoint carries the open window, resume continues it
    p["window"]["win_iters"], p["window"]["gwin"]["games"] = 1, 2.0
    p["window"]["win_T"] = 5
    p["done"], p["games_done"] = 3, 6
    ckpt.save_checkpoint(latest, p)
    cfg2 = _cfg(iters=5, seed=5, games_per_iter=2, report_winrate_games=0)
    train(cfg2, build_models(cfg2), resume_path=latest, checkpoint_path=latest)
    with open(stats_io.stats_path(str(tmp_path))) as f:
        data = json.load(f)
    a = audit(data)
    assert a["gap_iters"] == 0 and not a["overlaps"]
    assert [r["iters"] for r in data["reports"]] == [2, 3]   # 1 carried + 2 new
    assert a["games_done"] == a["games_summed"] == 10


@slow
def test_stop_flushes_the_open_window_as_a_partial_report(tmp_path):
    """A STOP/signal shutdown mid-window writes the window as a `partial` report
    (it used to checkpoint and drop it), and the saved window is then empty so a
    resume does not count those iterations twice."""
    import json

    from fishrl.train import stats as stats_io

    latest = ckpt.latest_path(str(tmp_path))
    stop = tmp_path / "STOP"

    def log(line):                       # archive at it=2 -> drop STOP mid-window
        if line.startswith("[archive]"):
            stop.write_text("")

    cfg = _cfg(iters=10, seed=5, report_winrate_games=0, archive_every_iters=2)
    train(cfg, build_models(cfg), log=log, checkpoint_path=latest)
    with open(stats_io.stats_path(str(tmp_path))) as f:
        rows = json.load(f)["reports"]
    assert len(rows) == 1 and rows[0]["partial"] is True
    assert rows[0]["it"] == 2 and rows[0]["iters"] == 2 and rows[0]["games_done"] == 2
    p = ckpt.load_checkpoint(latest)
    assert p["done"] == 2 and p["window"]["win_iters"] == 0


def test_the_stall_watchdog_ends_a_loop_that_stopped_coming_round():
    import threading
    import time

    from fishrl.train.train_loop import STALL_EXIT, _stall_watchdog
    ended, hit = [], threading.Event()

    def end(code):
        ended.append(code)
        hit.set()

    beat = [time.monotonic()]
    off = _stall_watchdog(beat, 0.2, end=end)
    for _ in range(10):                          # a loop that comes round is left alone
        time.sleep(0.05)
        beat[0] = time.monotonic()
    assert not ended
    assert hit.wait(5.0) and ended == [STALL_EXIT]
    off.set()


def test_gpu_flag_without_cuda_exits_with_its_own_code(tmp_path):
    import subprocess
    import sys

    from fishrl.train.train_loop import NO_GPU_EXIT
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    r = subprocess.run([sys.executable, "-m", "fishrl.train", "--gpu", "--iters", "1",
                        "--ckpt-dir", str(tmp_path)], env=env, capture_output=True, text=True,
                       timeout=300)
    assert r.returncode == NO_GPU_EXIT, r.stdout + r.stderr
    assert "CUDA is not available" in r.stdout and not os.listdir(tmp_path)


def test_a_refused_second_trainer_leaves_the_stop_file_alone(tmp_path):
    """The STOP next to a running trainer is that trainer's; a second start on the
    directory is refused without touching it."""
    import subprocess
    import sys

    from fishrl.train.locks import hold_lockfile
    from fishrl.train.ownership import trainer_lock_path
    held = hold_lockfile(trainer_lock_path(str(tmp_path)))
    assert held is not None
    stop = tmp_path / "STOP"
    stop.write_text("")
    try:
        r = subprocess.run([sys.executable, "-m", "fishrl.train", "--iters", "1",
                            "--ckpt-dir", str(tmp_path)], capture_output=True, text=True,
                           timeout=300)
        assert r.returncode == 1 and "trainer.lock is held" in r.stderr + r.stdout
        assert stop.exists()
    finally:
        held.close()
