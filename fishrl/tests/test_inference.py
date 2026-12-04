"""Batched-inference server (fishrl.train.inference): the served actor must be
drop-in equal to the local net (same weights, same math on a CPU server), the
per-iteration weight push must be exact and ACKed, concurrent clients must not
cross answers, and a dead/absent server must degrade to a timeout the workers
can catch - never a hang."""
from __future__ import annotations

import pickle
import threading

import numpy as np
import pytest
import torch

from fishrl.models.policy import MaskedActor
from fishrl.obs.encoder import OBS_DIM
from fishrl.spaces import action_space as A
from fishrl.train.inference import (InferenceServer, InferenceTimeout, ServedActor, _Client,
                                    load_np_state, np_state, slot_bytes)

LITE = {"d_model": 32, "tf_layers": 1, "tf_heads": 2, "ctx_dim": 64, "amp": False,
        "device": "cpu"}


def _actor(seed: int = 0):
    torch.manual_seed(seed)
    actor = MaskedActor(d=LITE["d_model"], layers=LITE["tf_layers"], heads=LITE["tf_heads"],
                        ctx_dim=LITE["ctx_dim"])
    return actor.eval()


def _blob(actor) -> bytes:
    # numpy transport, same as ParallelCollector.submit -- NEVER raw state_dicts:
    # plain-pickled torch tensors leak their storage on unpickle (torch 2.12.1)
    return pickle.dumps({"actor": np_state(actor)})


def _inputs(rng, n=6):
    """Real (observation, mask) pairs from a random-play game, skipping forced
    decisions so the log-probs carry information."""
    from fishrl.env.aec_env import FishAEC
    env = FishAEC(max_decisions=400)
    env.reset(seed=int(rng.integers(1 << 30)))
    xs, ms = [], []
    for agent in env.agent_iter(max_iter=2000):
        if env.terminations[agent] or env.truncations[agent]:
            env.step(None)
            continue
        obs = env.observe(agent)
        legal = np.flatnonzero(obs["action_mask"])
        if legal.size > 1:
            xs.append(obs["observation"]); ms.append(obs["action_mask"].astype(np.float32))
            if len(xs) == n:
                break
        env.step(int(rng.choice(legal)))
    return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ms))


def _legal_close(got, want, mask, **tol):
    legal = mask > 0
    return torch.allclose(got[legal], want[legal], **tol)


@pytest.fixture(scope="module")
def server():
    srv = InferenceServer(LITE, workers=3)
    yield srv
    srv.close()


def test_served_equals_local_and_weight_swap(server):
    actor = _actor(0)
    server.push_weights(_blob(actor))
    cl = _Client(server.shm.name, server.nslots, server.claim_lock, timeout=30.0)
    sa = ServedActor(cl)
    rng = np.random.default_rng(1)
    xs, masks = _inputs(rng)
    try:
        with torch.no_grad():
            for i in range(xs.shape[0]):
                want = actor.log_probs(xs[i:i + 1], masks[i:i + 1])
                got = sa.log_probs(xs[i:i + 1], masks[i:i + 1])
                assert got.shape == want.shape == (1, A.N)
                assert _legal_close(got, want, masks[i:i + 1], atol=1e-5)
                assert float(got[masks[i:i + 1] == 0].exp().sum()) < 1e-6  # same legal support
            # swap to different weights: answers must track the NEW net exactly
            actor2 = _actor(7)
            server.push_weights(_blob(actor2))
            want = actor2.log_probs(xs[:1], masks[:1])
            got = sa.log_probs(xs[:1], masks[:1])
            assert _legal_close(got, want, masks[:1], atol=1e-5)
            old = actor.log_probs(xs[:1], masks[:1])
            assert not _legal_close(got, old, masks[:1], atol=1e-4)
    finally:
        cl.release()


def test_concurrent_clients_get_their_own_answers(server):
    actor = _actor(3)
    server.push_weights(_blob(actor))
    rng = np.random.default_rng(2)
    xs, masks = _inputs(rng, n=3)
    errs = []

    def hammer(i: int):
        try:
            cl = _Client(server.shm.name, server.nslots, server.claim_lock, timeout=30.0)
            sa = ServedActor(cl)
            with torch.no_grad():
                want = actor.log_probs(xs[i:i + 1], masks[i:i + 1])
                for _ in range(50):
                    got = sa.log_probs(xs[i:i + 1], masks[i:i + 1])
                    assert _legal_close(got, want, masks[i:i + 1], atol=1e-5)
            cl.release()
        except Exception as e:                            # noqa: BLE001
            errs.append(e)

    ts = [threading.Thread(target=hammer, args=(i,)) for i in range(3)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert not errs, errs


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_graphed_server_matches_local():
    """The live server runs CUDA-graph replays; their outputs drift from eager
    only by kernel-selection float noise - assert they track the local net
    through a weight swap within that tolerance."""
    srv = InferenceServer(LITE | {"device": "cuda"}, workers=1)
    try:
        actor = _actor(5)
        srv.push_weights(_blob(actor))
        cl = _Client(srv.shm.name, srv.nslots, srv.claim_lock, timeout=60.0)
        sa = ServedActor(cl)
        rng = np.random.default_rng(9)
        xs, masks = _inputs(rng, n=4)
        with torch.no_grad():
            for i in range(4):
                want = actor.log_probs(xs[i:i + 1], masks[i:i + 1])
                got = sa.log_probs(xs[i:i + 1], masks[i:i + 1])
                assert _legal_close(got, want, masks[i:i + 1], rtol=1e-3, atol=1e-2)
            actor2 = _actor(6)
            srv.push_weights(_blob(actor2))               # in-place load keeps graphs valid
            want = actor2.log_probs(xs[:1], masks[:1])
            assert _legal_close(sa.log_probs(xs[:1], masks[:1]), want, masks[:1],
                                rtol=1e-3, atol=1e-2)
        cl.release()
    finally:
        srv.close()


def test_weight_transport_is_numpy_only_and_roundtrips_exactly():
    """Plain-pickled torch CPU tensors LEAK their storage on unpickle (torch
    2.12.1; C-level, gc-immune, linear). Every weight-transport surface must
    therefore ship numpy."""
    from types import SimpleNamespace

    from fishrl.train.pcollect import ParallelCollector, _cpu_state

    actor = _actor(0)
    member = SimpleNamespace(models=SimpleNamespace(actor=actor))
    surfaces = [np_state(actor), _cpu_state(actor), ParallelCollector.opp_state_for(member)]
    for st in surfaces:
        assert st and all(isinstance(v, np.ndarray) for v in st.values()), \
            "torch tensor in the weight-transport format"
    # and the pickle round trip restores weights EXACTLY
    actor2 = _actor(7)
    load_np_state(actor2, pickle.loads(pickle.dumps(np_state(actor))))
    for k, want in actor.state_dict().items():
        assert torch.equal(actor2.state_dict()[k], want), k


def test_no_server_times_out_not_hangs():
    from multiprocessing import shared_memory
    shm = shared_memory.SharedMemory(create=True, size=4 * slot_bytes())
    try:
        buf = np.ndarray((shm.size // 4,), dtype=np.int32, buffer=shm.buf)
        buf[:] = 0
        cl = _Client(shm.name, 4, threading.Lock(), timeout=0.3)
        sa = ServedActor(cl)
        with pytest.raises(InferenceTimeout):
            sa.log_probs(torch.zeros(1, OBS_DIM), torch.ones(1, A.N))
        cl.release()
    finally:
        shm.close()
        shm.unlink()


def test_end_to_end_parallel_collection_with_server():
    """Real ParallelCollector path: 2 workers + a CPU server, mirror + heuristic
    specs. Games must complete and produce valid, mask-legal buffers."""
    from types import SimpleNamespace

    from fishrl.train.config import Config
    from fishrl.train.pcollect import ParallelCollector

    cfg = Config(device="cpu", collect_workers=2, infer_server=True, max_decisions=120,
                 d_model=LITE["d_model"], tf_layers=LITE["tf_layers"],
                 tf_heads=LITE["tf_heads"], ctx_dim=LITE["ctx_dim"], amp=False)
    m = SimpleNamespace(actor=_actor(11))
    pcol = ParallelCollector(cfg, 2)
    try:
        specs = [{"kind": "self", "seed": 100 + i} for i in range(2)] + \
                [{"kind": "heuristic", "profile": "heuristic_1_2", "seed": 300}]
        bufs = pcol.collect(m, specs, it=0)
        assert len(bufs) == 3
        for buf in bufs:
            assert len(buf.games) == 1
            for s in buf.steps:
                assert s.mask[s.action] == 1, "illegal action recorded"
    finally:
        pcol.close()


def _claim_in_child(shm_name, nslots, lock, slow, go, out, done):
    from fishrl.train import inference as I
    if slow:                                   # descheduled between reading a slot's owner
        alive = I._pid_alive                   # and writing its own pid

        def slow_alive(pid):
            import time
            time.sleep(0.02)
            return alive(pid)
        I._pid_alive = slow_alive
    go.wait(60)                                # both at once
    cl = I._Client(shm_name, nslots, lock)
    out.put(cl.slot)
    done.wait(60)                              # hold the slot until both have claimed


def test_two_workers_starting_together_take_different_slots():
    """Both slots belong to workers that have exited; the two new workers see that at
    the same moment, one of them slowly."""
    import multiprocessing
    import subprocess
    import sys
    from multiprocessing import shared_memory

    from fishrl.train.inference import _views
    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    gone.wait()
    ctx = multiprocessing.get_context("spawn")
    shm = shared_memory.SharedMemory(create=True, size=2 * slot_bytes())
    try:
        hdr, _req, _rsp = _views(shm, 2)
        hdr[:] = 0
        hdr[:, 0] = gone.pid
        lock, go, out, done = ctx.Lock(), ctx.Barrier(2), ctx.Queue(), ctx.Event()
        ps = [ctx.Process(target=_claim_in_child,
                          args=(shm.name, 2, lock, slow, go, out, done))
              for slow in (False, True)]
        for p in ps:
            p.start()
        slots = sorted(out.get(timeout=120) for _ in ps)
        done.set()
        for p in ps:
            p.join(30)
        assert slots == [0, 1]
        del hdr, _req, _rsp
    finally:
        shm.close()
        shm.unlink()


def test_reset_claims_frees_every_slot_and_the_lock():
    from fishrl.train.inference import _views
    srv = InferenceServer(LITE, workers=1)
    try:
        cls = [_Client(srv.shm.name, srv.nslots, srv.claim_lock) for _ in range(3)]
        assert sorted(c.slot for c in cls) == [0, 1, 2]
        held = srv.claim_lock
        held.acquire()                         # a worker killed inside its claim
        srv.reset_claims()
        hdr, _req, _rsp = _views(srv.shm, srv.nslots)
        assert not hdr[:, 0].any() and srv.claim_lock is not held
        del hdr, _req, _rsp
        again = _Client(srv.shm.name, srv.nslots, srv.claim_lock)
        assert again.slot == 0
        for c in cls + [again]:
            c.hdr = c.req = c.rsp = None
            c.shm.close()
    finally:
        srv.close()


@pytest.mark.skipif(not __import__("os").name == "posix", reason="SIGSTOP")
def test_a_server_that_stops_reading_is_killed_not_waited_for():
    """The weights are far larger than the pipe buffer, so the send itself blocks on a
    server that has stopped reading."""
    import os
    import signal
    srv = InferenceServer(LITE, workers=1)
    try:
        blob = pickle.dumps({"actor": np_state(_actor(0)), "pad": bytes(4 << 20)})
        srv.push_weights(blob)
        os.kill(srv.proc.pid, signal.SIGSTOP)
        with pytest.raises(InferenceTimeout):
            srv.push_weights(blob, timeout=1.0)
        srv.proc.join(10)
        assert not srv.proc.is_alive()
    finally:
        srv.close()
