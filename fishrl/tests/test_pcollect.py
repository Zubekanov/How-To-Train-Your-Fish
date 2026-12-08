"""Parallel collection (collect_workers > 0) must be a wall-clock change only:
the same games are sampled (same RNG streams/seeds/seat parity as the serial
branch), every buffer comes back, and the telemetry counts match the serial
path. Spawning real worker processes costs a few seconds -- kept to one test."""
from __future__ import annotations

import re

import pytest

from fishrl.train.config import Config
from fishrl.train.pcollect import ParallelCollector, parse_affinity
from fishrl.train.train_loop import build_models, train

# a tiny model: these tests exercise the collection plumbing, not the network
TINY = dict(d_model=32, tf_layers=1, tf_heads=2, ctx_dim=64, critic_hidden=(32, 32),
            amp=False, gns_every=0)

def _run(workers: int, affinity: str = "") -> dict:
    cfg = Config(**TINY, iters=2, games_per_iter=6, warmup_games=2, warmup_epochs=1,
                 max_decisions=300, report_winrate_games=0,
                 pool_frac=0.5, league_size=2,
                 pfsp_anchors=("random", "attacker", "heuristic"),
                 collect_workers=workers, collect_affinity=affinity, seed=0)
    lines: list = []
    train(cfg, build_models(cfg), log=lines.append)
    status = next(line for line in reversed(lines) if line.startswith("[status"))
    league = next((line for line in reversed(lines) if line.startswith("[league")), "")
    out = {"games": int(re.search(r"games=(\d+)", status).group(1)),
           "T": int(re.search(r"T=(\d+)", status).group(1)),
           # member NAMES only (a set: the table is sorted by window win rate,
           # which legitimately differs run-to-run with game outcomes)
           "members": frozenset(re.findall(r"([\w@.]+)=(?:\d\.\d\d|nan)\(", league))}
    m = re.search(r"games=(\d+) trained", league)
    out["league_games"] = int(m.group(1)) if m else 0
    return out


def test_affinity_spec_parses_strictly():
    assert parse_affinity("") == [] and parse_affinity(None) == []
    assert parse_affinity("0,2,4") == [0, 2, 4]
    assert parse_affinity("4, 2,2") == [2, 4]            # order/dupes normalized
    with pytest.raises(ValueError):                      # typo fails at startup,
        parse_affinity("0,x")                            # never silently unpinned


def test_pipeline_flag_ignored_without_workers():
    """--pipeline-collect on a serial trainer must warn and fall back, never crash
    (the ODROID path if the flag ever leaks into train.args)."""
    cfg = Config(**TINY, iters=1, games_per_iter=2, warmup_games=1, warmup_epochs=1,
                 max_decisions=100, report_winrate_games=0, pool_frac=0.0,
                 collect_workers=0, pipeline_collect=True, seed=3)
    lines: list = []
    train(cfg, build_models(cfg), log=lines.append)
    assert any("--pipeline-collect ignored" in line for line in lines)
    status = next(line for line in reversed(lines) if line.startswith("[status"))
    assert int(re.search(r"games=(\d+)", status).group(1)) == 2


def test_pipelined_run_completes_with_full_game_accounting():
    """Pipelined collection changes WHEN games are played (overlapped with the
    update, one-update-stale weights), never HOW MANY: every iteration's games
    must all arrive and be booked. League evolution legitimately differs from
    serial (sampling sees EMAs one iteration late), so only counts are pinned."""
    cfg = Config(**TINY, iters=3, games_per_iter=4, warmup_games=2, warmup_epochs=1,
                 max_decisions=200, report_winrate_games=0,
                 pool_frac=0.5, league_size=2,
                 pfsp_anchors=("random", "attacker"),
                 collect_workers=2, pipeline_collect=True, seed=1)
    lines: list = []
    train(cfg, build_models(cfg), log=lines.append)
    assert any("PIPELINED" in line for line in lines)
    status = next(line for line in reversed(lines) if line.startswith("[status"))
    assert int(re.search(r"games=(\d+)", status).group(1)) == 12   # 3 iters x 4 games
    assert int(re.search(r"T=(\d+)", status).group(1)) > 100


def _collector(monkeypatch, workers: int = 2, **kw):
    import time
    monkeypatch.setattr(time, "sleep", lambda *a, **k: None)   # skip the backoff
    cfg = Config(**TINY, device="cpu", collect_workers=workers, max_decisions=200,
                 pool_frac=0.0, seed=0)
    return cfg, build_models(cfg), ParallelCollector(cfg, workers, **kw)


def test_gather_rebuilds_a_poisoned_pool_once(monkeypatch):
    """A worker death poisons the whole ProcessPoolExecutor: every chunk in flight
    raises BrokenProcessPool. gather rebuilds the pool once and replays all of them
    on the new one."""
    from concurrent.futures import Future
    from concurrent.futures.process import BrokenProcessPool

    cfg, m, pc = _collector(monkeypatch)
    try:
        specs = [{"kind": "self", "seed": 7}, {"kind": "self", "seed": 8}]
        pc.gather(pc.submit(m, specs, it=1), 2)        # happy path primes the weights
        poisoned, gen = pc._ex, pc._gen
        poisoned.shutdown(wait=False, cancel_futures=True)
        items = []
        for i, sp in enumerate(specs):                 # both chunks died with the pool
            fut = Future()
            fut.pool_gen = gen
            fut.set_exception(BrokenProcessPool("simulated worker death"))
            items.append((fut, [dict(sp, idx=i)], 7 + i))
        bufs = pc.gather(items, 2)
        assert pc._ex is not poisoned and pc._gen == gen + 1     # one rebuild for both
        assert all(b.steps for b in bufs)
    finally:
        pc.close()


def test_submit_rebuilds_a_pool_that_died_idle(monkeypatch):
    cfg, m, pc = _collector(monkeypatch)
    try:
        specs = [{"kind": "self", "seed": 7}]
        pc.gather(pc.submit(m, specs, it=1), 1)
        dead = pc._ex
        dead._broken = "a worker was killed between iterations"
        bufs = pc.gather(pc.submit(m, specs, it=2), 1)
        assert pc._ex is not dead and bufs[0].steps
    finally:
        pc.close()


def test_retry_honors_stop_during_backoff(monkeypatch):
    """A stop requested while a resource storm holds the collector in recovery must
    break out promptly (CollectorStopped), not wait out the whole backoff."""
    from concurrent.futures import Future

    from fishrl.train.pcollect import CollectorStopped

    cfg, m, pc = _collector(monkeypatch, should_stop=lambda: True)   # stop already requested
    try:
        fut = Future()
        fut.set_exception(MemoryError("storm"))
        with pytest.raises(CollectorStopped):
            pc.gather([(fut, [{"kind": "self", "seed": 0, "idx": 0}], 0)], 1)
    finally:
        pc.close()


def test_a_game_that_raises_comes_back_empty_with_its_traceback(monkeypatch):
    """A game that raises in a worker would raise again on every replay of its seed.
    The chunk's other games still arrive; the failed one is an empty buffer and its
    spec and traceback are handed to the trainer."""
    cfg, m, pc = _collector(monkeypatch)
    try:
        specs = [{"kind": "self", "seed": 7},
                 {"kind": "scenario", "name": "no_such_scenario", "seed": 9}]
        bufs = pc.gather(pc.submit(m, specs, it=1), 2)
        assert bufs[0].steps and not bufs[1].steps and not bufs[1].games
        fails = pc.pop_failures()
        assert len(fails) == 1 and fails[0]["spec"]["name"] == "no_such_scenario"
        assert "Traceback" in fails[0]["error"]
        assert pc.pop_failures() == []
    finally:
        pc.close()


def test_parallel_matches_serial_game_accounting():
    serial = _run(0)
    # affinity "0,1": LPs that exist on any machine -- exercises the pin path in
    # the real workers (placement only; results must still match serial).
    par = _run(2, affinity="0,1")
    # Identical sampling decisions -> identical game counts, same league members
    # seen in the same composition. Transitions differ (independent action-RNG
    # streams) but must exist in quantity.
    assert par["games"] == serial["games"] == 12          # 2 iters x 6 games
    assert par["league_games"] == serial["league_games"]
    assert par["members"] == serial["members"]
    assert par["T"] > 200 and serial["T"] > 200


def test_streamed_run_completes_with_full_game_accounting():
    """Streamed collection: one task per game, stream_depth sets in flight, games
    consumed in completion order. Every iteration still books exactly
    games_per_iter games; the pool is left holding stream_depth sets' worth."""
    cfg = Config(**TINY, iters=3, games_per_iter=4, warmup_games=2, warmup_epochs=1,
                 max_decisions=200, report_winrate_games=0,
                 pool_frac=0.5, league_size=2,
                 pfsp_anchors=("random", "attacker"),
                 collect_workers=2, pipeline_collect=True, collect_stream=True,
                 stream_depth=2, seed=1)
    lines: list = []
    train(cfg, build_models(cfg), log=lines.append)
    assert any("STREAMED" in line for line in lines)
    status = next(line for line in reversed(lines) if line.startswith("[status"))
    assert int(re.search(r"games=(\d+)", status).group(1)) == 12   # 3 iters x 4 games
    assert int(re.search(r"T=(\d+)", status).group(1)) > 100


def test_take_returns_completion_order_and_keeps_rest():
    cfg = Config(**TINY, device="cpu", collect_workers=2, max_decisions=120, pool_frac=0.0, seed=0)
    m = build_models(cfg)
    pc = ParallelCollector(cfg, 2)
    try:
        specs = [{"kind": "self", "seed": 100 + i} for i in range(5)]
        items = pc.submit(m, specs, it=1, per_game=True)
        assert len(items) == 5 and all(len(c) == 1 for _f, c, _s in items)
        got, rest = pc.take(items, 3)
        assert len(got) == 3 and len(rest) == 2
        assert {i for i, _b in got}.isdisjoint({items.index(r) for r in rest})
        got2, rest2 = pc.take(rest, 2)
        assert len(got2) == 2 and rest2 == []
        assert all(len(b.games) == 1 for _i, b in got + got2)
    finally:
        pc.close()


def test_weights_ring_versions_and_torn_read_guard():
    """Tasks carry a ring stamp, not the blob; an overwritten slot resolves to the
    newest version instead of a torn read."""
    from fishrl.train.pcollect import _ring_read
    cfg = Config(**TINY, device="cpu", collect_workers=1, max_decisions=60, pool_frac=0.0, seed=0)
    m = build_models(cfg)
    pc = ParallelCollector(cfg, 1)
    try:
        refs = [pc._ring_write(bytes([i]) * (1000 + i)) for i in range(6)]   # 6 writes, 4 slots
        assert [r[-1] for r in refs] == [1, 2, 3, 4, 5, 6]
        tag, name, nbuf, cap, _ = refs[-1]
        assert _ring_read(name, nbuf, cap, 6) == bytes([5]) * 1005
        assert _ring_read(name, nbuf, cap, 3) == bytes([2]) * 1002          # still resident
        newest = _ring_read(name, nbuf, cap, 1)                             # overwritten by 5
        assert newest == bytes([5]) * 1005
        # end-to-end: a real game through the ring path
        specs = [{"kind": "self", "seed": 3}]
        bufs = pc.gather(pc.submit(m, specs, it=2), 1)
        assert len(bufs[0].games) == 1
    finally:
        pc.close()


def test_pack_unpack_roundtrip_is_exact():
    import numpy as np
    from fishrl.data.buffer import RolloutBuffer, Step
    from fishrl.train.pcollect import _pack_buf, _unpack_buf
    crit0 = np.zeros(3, dtype=np.float16)
    buf = RolloutBuffer()
    for i in range(5):
        buf.add(Step(seat="p1" if i % 2 == 0 else "p2", x_act=np.full(4, i, np.float16),
                     mask=np.array([1, 0, i % 2], np.int8), action=i, logp=-0.1 * i, value=0.2 * i,
                     crit=crit0 if i in (0, 4) else np.full(3, -i, np.float16),
                     winner="p1" if i < 3 else None, game_id=7, truncated=i == 4, deckout_end=i == 1))
    buf.games = ["p1"]; buf.meta = [{"truncated": False}]
    back = _unpack_buf(_pack_buf(buf))
    assert back.games == buf.games and back.meta == buf.meta and len(back.steps) == 5
    for a, b in zip(buf.steps, back.steps):
        for f in ("seat", "action", "logp", "value", "winner", "game_id", "truncated", "deckout_end"):
            assert getattr(a, f) == getattr(b, f), f
        for f in ("x_act", "mask", "crit"):
            assert np.array_equal(getattr(a, f), getattr(b, f)), f
            assert getattr(b, f).dtype == getattr(a, f).dtype, f
    assert len(_unpack_buf(_pack_buf(RolloutBuffer())).steps) == 0


@pytest.mark.skipif(not __import__("os").name == "posix", reason="POSIX shared memory only")
def test_shm_transport_roundtrip():
    import numpy as np
    from fishrl.data.buffer import RolloutBuffer, Step
    from fishrl.train.pcollect import _decode, _pack_buf, _shm_pack
    buf = RolloutBuffer()
    for i in range(4):
        buf.add(Step(seat="p1", x_act=np.full(6, i, np.float16), mask=np.array([1, 0], np.int8),
                     action=i, logp=-0.5, value=0.1, crit=np.full(2, -i, np.float16),
                     winner="p2", game_id=0))
    buf.games = ["p2"]
    blob = _shm_pack([(0, _pack_buf(buf)), (-1, {"gap": 0.0, "play": 1.0, "pid": 1})])
    got = _decode(blob)
    assert got[0][0] == 0 and got[1][0] == -1
    back = got[0][1]
    assert back.cols and np.array_equal(back.column("x_act"), np.stack([s.x_act for s in buf.steps]))
    assert np.array_equal(back.steps[3].crit, np.full(2, -3, np.float16))


@pytest.mark.skipif(not __import__("os").name == "posix", reason="POSIX shared memory only")
def test_shm_pool_roundtrip_and_recycle():
    cfg = Config(**TINY, device="cpu", collect_workers=2, max_decisions=120, pool_frac=0.0, seed=0,
                 shm_pool_blocks=3, shm_block_mb=16)
    m = build_models(cfg)
    pc = ParallelCollector(cfg, 2)
    try:
        assert len(pc._pool) == 3
        specs = [{"kind": "self", "seed": 50 + i} for i in range(5)]   # > pool: fallback path too
        bufs = pc.gather(pc.submit(m, specs, it=1, per_game=True), 5)
        ids = [c["_blk"] for b in bufs for c in b.cols if "_blk" in c]
        assert len(ids) == 3 and len(set(ids)) == 3          # pool of 3, 2 games fell back
        merged = bufs[0]
        for b in bufs[1:]:
            merged.merge(b)
        batch = merged.compute(0.99, 0.95)
        assert batch["x_act"].shape[0] == len(merged.steps)
        got = merged.release()
        assert sorted(got) == sorted(ids)
        pc.recycle(got)
        bufs = pc.gather(pc.submit(m, specs[:2], it=2, per_game=True), 2)   # blocks reusable
        assert all(len(b.games) == 1 for b in bufs)
    finally:
        pc.close()


def test_workers_are_replaced_between_sets_and_keep_their_number(monkeypatch):
    """Worker renewal is a whole new pool built while nothing is in flight, so the
    pool never runs short of workers and the next set plays as usual."""
    cfg, m, pc = _collector(monkeypatch)
    try:
        specs = [{"kind": "self", "seed": 7}, {"kind": "self", "seed": 8}]
        pc.gather(pc.submit(m, specs, it=1), 2)
        first = pc._ex
        assert pc.between_sets() is False            # not old enough
        old = set(first._processes)
        monkeypatch.setattr(ParallelCollector, "RENEW_EVERY_S", 0.0)
        assert pc.between_sets() is True and pc._ex is not first
        monkeypatch.undo()
        bufs = pc.gather(pc.submit(m, specs, it=2), 2)
        assert all(b.steps for b in bufs)
        assert len(pc._ex._processes) == 2 and not old & set(pc._ex._processes)
        assert pc.between_sets() is False            # the new workers' clock starts over
    finally:
        pc.close()


def _made_in_parent():
    from fishrl.train import pcollect
    return pcollect._G.get("made_in_parent", False)


def test_workers_are_spawned(monkeypatch):
    """A forked worker would carry the trainer's memory and its threads' locks, and
    miss the thread-count environment the collector pins for it."""
    from fishrl.train import pcollect
    cfg, m, pc = _collector(monkeypatch)
    monkeypatch.setitem(pcollect._G, "made_in_parent", True)
    try:
        assert pc._ex.submit(_made_in_parent).result(120) is False
        assert pc.between_sets() is False
    finally:
        pc.close()


@pytest.mark.skipif(not __import__("os").name == "posix", reason="POSIX shared memory only")
def test_a_block_that_died_with_its_worker_returns_to_the_pool(monkeypatch):
    """A worker killed after borrowing a block and before delivering it: the block is
    back on the free list at the next moment nothing is in flight, and blocks the
    trainer holds are left alone."""
    import time
    monkeypatch.setattr(time, "sleep", lambda *a, **k: None)
    cfg = Config(**TINY, device="cpu", collect_workers=2, max_decisions=120, pool_frac=0.0, seed=0,
                 shm_pool_blocks=3, shm_block_mb=16)
    m = build_models(cfg)
    pc = ParallelCollector(cfg, 2)
    try:
        specs = [{"kind": "self", "seed": 50 + i} for i in range(2)]
        bufs = pc.gather(pc.submit(m, specs, it=1, per_game=True), 2)
        mine = sorted(c["_blk"] for b in bufs for c in b.cols if "_blk" in c)
        assert len(mine) == 2 and [int(pc._lease[b]) for b in mine] == [-1, -1]
        victim = next(iter(pc._ex._processes.values()))
        lost = pc._pool_free.get(timeout=5)             # the third block, as the worker
        pc._lease[lost] = victim.pid                    # borrows it in _pool_block
        victim.kill()
        victim.join(10)
        pc.between_sets()                               # the pool has not been replaced yet
        assert int(pc._lease[lost]) == victim.pid
        pc._rebuild()
        pc.between_sets()
        assert int(pc._lease[lost]) == 0 and pc._pool_free.get(timeout=5) == lost
        assert [int(pc._lease[b]) for b in mine] == [-1, -1]
        pc._pool_free.put(lost)
        for b in bufs:
            pc.recycle(b.release())
        assert not pc._lease.any()
        bufs = pc.gather(pc.submit(m, specs + [{"kind": "self", "seed": 60}], it=2, per_game=True), 3)
        assert sorted(c["_blk"] for b in bufs for c in b.cols if "_blk" in c) == [0, 1, 2]
    finally:
        pc.close()


@pytest.mark.skipif(not __import__("os").name == "posix", reason="POSIX shared memory only")
def test_a_worker_killed_inside_the_free_list_does_not_take_the_pool_with_it(monkeypatch):
    """A worker that dies inside the free list's get() holds the queue's reader lock
    for good. The rebuilt pool gets a new queue with every free block on it."""
    import time
    monkeypatch.setattr(time, "sleep", lambda *a, **k: None)
    cfg = Config(**TINY, device="cpu", collect_workers=2, max_decisions=120, pool_frac=0.0, seed=0,
                 shm_pool_blocks=3, shm_block_mb=16)
    m = build_models(cfg)
    pc = ParallelCollector(cfg, 2)
    try:
        specs = [{"kind": "self", "seed": 50 + i} for i in range(2)]
        bufs = pc.gather(pc.submit(m, specs, it=1, per_game=True), 2)
        for b in bufs:
            pc.recycle(b.release())
        dead = pc._pool_free
        dead._rlock.acquire()                           # as that worker left it
        pc._rebuild()
        assert pc._pool_free is not dead
        bufs = pc.gather(pc.submit(m, specs, it=2, per_game=True), 2)
        ids = [c["_blk"] for b in bufs for c in b.cols if "_blk" in c]
        assert len(ids) == 2 and len(set(ids)) == 2
        for b in bufs:
            pc.recycle(b.release())
        assert not pc._lease.any()
    finally:
        pc.close()


def test_a_set_that_never_comes_back_ends_in_collector_hung(monkeypatch):
    """A task no worker will ever finish: gather gives up after SET_TIMEOUT_S, kills
    the workers (so the interpreter can exit) and raises for the trainer to save."""
    from concurrent.futures import Future

    from fishrl.train.pcollect import CollectorHung

    cfg, m, pc = _collector(monkeypatch)
    try:
        specs = [{"kind": "self", "seed": 7}]
        pc.gather(pc.submit(m, specs, it=1), 1)
        procs = list(pc._ex._processes.values())
        monkeypatch.setattr(ParallelCollector, "SET_TIMEOUT_S", 0.2)
        with pytest.raises(CollectorHung):
            pc.gather([(Future(), [dict(specs[0], idx=0)], 7)], 1)
        import time
        deadline = time.monotonic() + 10.0     # the pool's own thread reaps them too
        while any(p.is_alive() for p in procs) and time.monotonic() < deadline:
            procs[0].join(0.05)
        assert procs and not any(p.is_alive() for p in procs)
    finally:
        pc.close()
