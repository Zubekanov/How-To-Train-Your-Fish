"""Parallel local game collection: fan one iteration's games across persistent
worker processes.

Collection is per-decision, batch-1, single-threaded Python — on a many-core
box it uses one core while the rest idle (measured 62% of iteration wall-clock
at 20 cores). This module keeps a pool of collector processes alive across
iterations. `collect` plays every game of an iteration with the CURRENT learner
weights (strictly on-policy, exactly like the serial path); `submit` / `gather`
let a pipelined trainer play iteration N+1's games during N's update, with the
weights as they stood at submit. Either way transitions come back as ordinary
RolloutBuffers in spec order, and ALL bookkeeping (league EMAs, harvest counts,
telemetry) stays on the main thread.

Weights: the learner's actor is written once per submit into a shared-memory
ring that every chunk reads by version stamp; a frozen past-self's weights ride
through the executor pipe with each pool-game spec against one. Results come
back through pooled shared-memory blocks. Workers pin torch to one thread each
(parallelism is across processes) and play on CPU; with an inference server
(fishrl.train.inference) the learner's forwards are batched on the trainer's
device instead.

Opt-in via Config.collect_workers / --collect-workers (default 0 = the serial
path, byte-identical for the ODROID service).
"""
from __future__ import annotations

import os
import pickle
import time
import zlib

import numpy as np
from concurrent.futures import (FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor,
                                TimeoutError as _FutTimeout, wait as _fwait)
from concurrent.futures.process import BrokenProcessPool
from types import SimpleNamespace

# ── worker side ───────────────────────────────────────────────────────────────
_G: dict = {}


def parse_affinity(spec: str) -> list:
    """'0,2,4' -> [0, 2, 4]; ''/None -> []. Raises ValueError on junk so a typo
    fails the trainer at startup, not silently unpinned."""
    if not spec:
        return []
    return sorted({int(tok) for tok in str(spec).split(",") if tok.strip() != ""})


def _apply_affinity(lps: list) -> None:
    """Restrict THIS process to the given logical processors. Every worker gets
    the same mask; with >= as many LPs as workers the scheduler settles one
    each. Purpose: hybrid Intel parts under Windows 10 (whose scheduler is not
    hybrid-aware) drift collector workers onto E-cores measured 2.3x slower per
    decision. Best-effort: an invalid mask warns rather than kills the worker."""
    if not lps:
        return
    try:
        import os
        if hasattr(os, "sched_setaffinity"):            # POSIX
            os.sched_setaffinity(0, set(lps))
            return
        import ctypes                                   # Windows
        mask = 0
        for lp in lps:
            mask |= 1 << lp
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        k32.SetProcessAffinityMask.restype = ctypes.c_size_t
        if not k32.SetProcessAffinityMask(k32.GetCurrentProcess(), mask):
            raise OSError(f"SetProcessAffinityMask({mask:#x}) failed")
    except Exception as e:                              # noqa: BLE001 -- best-effort
        print(f"[pcollect] affinity {lps} not applied ({e}); worker runs unpinned",
              flush=True)


def die_with_parent() -> None:
    """In a multiprocessing child: exit the moment the parent does, however it exits.
    A gracefully stopped trainer shuts its pool down, but a hard-killed one leaves the
    workers orphaned -- observed as 16 stray torch processes after two killed runs."""
    import multiprocessing
    import threading
    parent = multiprocessing.parent_process()
    if parent is not None:
        def _watch():
            parent.join()
            os._exit(0)
        threading.Thread(target=_watch, daemon=True).start()


def _winit(lite: dict) -> None:
    """Once per worker: skeleton nets to load state into (learner + one opponent
    slot) and the fixed collection settings. Torch pinned to 1 thread.

    Scenario snapshot pools are built HERE, up front and in parallel across the
    workers -- built lazily instead, each worker stalls ~4s the first time it is
    handed each scenario type, which shows up as unpredictable mid-training
    iteration spikes (measured: recurring 4-5s collect outliers)."""
    import signal

    import torch

    from fishrl.models.policy import MaskedActor

    die_with_parent()
    # Ctrl-C and a terminal's hangup reach every process of its foreground group;
    # the games in flight finish and the trainer stops at the iteration boundary
    for sig in (signal.SIGINT, getattr(signal, "SIGHUP", None)):
        if sig is not None:
            signal.signal(sig, signal.SIG_IGN)
    torch.set_num_threads(1)
    _apply_affinity(lite.get("affinity") or [])
    from fishrl.train.scenarios import set_scenario_selfplay
    set_scenario_selfplay(lite.get("scenario_selfplay_frac", 0.0))
    _G["owner_pid"] = int(lite.get("owner_pid", 0))
    _G["pool_names"] = list(lite.get("pool_names") or [])
    _G["pool_bytes"] = int(lite.get("pool_bytes", 0))
    _G["pool_free"] = lite.get("pool_free")            # mp.Queue of free block ids
    lease = lite.get("pool_lease")                     # who holds each block (see _pool_block)
    _G["pool_lease"] = None if lease is None else np.frombuffer(lease, dtype=np.int32)
    _G["pool_open"] = {}                               # id -> SharedMemory (attached lazily)
    def net():
        return MaskedActor(d=lite["d_model"], layers=lite["tf_layers"],
                           heads=lite["tf_heads"], ctx_dim=lite["ctx_dim"])
    _G.update(lite=lite, actor=net(), opp_actor=net())
    if lite.get("serve_shm"):
        # Batched-inference client: the LEARNER's forwards go to the central
        # server (fishrl.train.inference); local nets stay loaded as the
        # fallback and for frozen opponents. A failed claim just means this
        # worker runs local -- never fatal.
        try:
            from fishrl.train.inference import ServedActor, _Client
            cl = _Client(lite["serve_shm"], lite["serve_nslots"], lite["serve_lock"])
            _G.update(served_actor=ServedActor(cl))
        except Exception as e:                            # noqa: BLE001 -- degrade, don't die
            print(f"[infer] worker slot claim failed ({e!r}); running local", flush=True)
    if lite["scenario_names"]:
        from fishrl.train.scenarios import get_scenario
        for name in lite["scenario_names"]:
            get_scenario(name).ensure_pool()


def _collect_one(spec: dict):
    """One game per the spec; mirrors the serial train-loop branches exactly.
    With a live inference server, the learner's nets are the served proxies;
    an InferenceTimeout marks the server dead for this worker (sticky) and
    replays the game with the local nets."""
    from fishrl.train.inference import InferenceTimeout

    if _G.get("served_actor") is not None and not _G.get("serve_dead"):
        try:
            return _collect_one_with(spec, _G["served_actor"])
        except InferenceTimeout as e:
            _G["serve_dead"] = True
            print(f"[infer] server timeout ({e}); worker falls back to local nets",
                  flush=True)
    return _collect_one_with(spec, _G["actor"])


def _collect_one_with(spec: dict, actor):
    from fishrl.train.collector import play_spec

    lite = _G["lite"]
    member = None
    if spec["kind"] == "opponent":            # random / attacker / frozen past-self
        models = None
        if spec["okind"] == "self":
            from fishrl.train.inference import load_np_state
            load_np_state(_G["opp_actor"], spec["opp_state"])   # frozen net rides with the spec
            models = SimpleNamespace(actor=_G["opp_actor"])
        member = SimpleNamespace(kind=spec["okind"], models=models)
    return play_spec(spec, actor, member, max_decisions=lite["max_decisions"],
                     text_change_mode=lite["text_change_mode"])


_TIMING, _FAILED = -1, -2          # pseudo-row indices riding in a chunk's result
_WRING = {"shm": None, "name": None, "ver": -1}
_WT = {"last_done": None}          # worker-side timing: when the previous task returned


def _ring_read(name: str, nbuf: int, cap: int, ver: int) -> bytes:
    """Read the learner blob stamped `ver` (or newer) from the weights ring. The
    writer stamps [ver, len] AFTER the bytes; we re-check the stamp after the copy
    so a buffer being overwritten underneath us is detected and re-read from the
    newest slot (a newer blob is always acceptable: served forwards are newer still)."""
    from multiprocessing import shared_memory
    if _WRING["name"] != name:              # first read, or main reallocated a bigger ring
        if _WRING["shm"] is not None:
            _WRING["shm"].close()
        _WRING["shm"] = shared_memory.SharedMemory(name=name)   # main owns/unlinks it
        _WRING["name"] = name
    buf = _WRING["shm"].buf
    hdr = np.ndarray((nbuf, 2), dtype=np.int64, buffer=buf)            # [ver, len] per slot
    base = nbuf * 16
    for _attempt in range(50):
        v, n = int(hdr[ver % nbuf, 0]), int(hdr[ver % nbuf, 1])
        if v < ver:                                                     # not written yet
            time.sleep(0.001); continue
        if v > ver:                                                     # overwritten: take newest
            ver = int(hdr[:, 0].max())
            continue
        off = base + (ver % nbuf) * cap
        data = bytes(buf[off:off + n])
        if int(hdr[ver % nbuf, 0]) == v:
            return data
    raise RuntimeError("weights ring: could not get a consistent read")


def _pack_buf(buf) -> dict:
    """Columnar transport form of a per-game RolloutBuffer (see buffer.pack_steps)."""
    from fishrl.data.buffer import pack_steps
    d = pack_steps(buf.steps)
    d["games"] = list(buf.games); d["meta"] = list(buf.meta)
    return d


def _unpack_buf(d: dict):
    """Columnar dict -> RolloutBuffer with columnar backing (no Step objects)."""
    from fishrl.data.buffer import RolloutBuffer
    buf = RolloutBuffer(games=d.get("games", []), meta=d.get("meta", []))
    if int(d.get("n", 0)) or "_blk" in d:     # a stepless game still holds its pooled block
        buf.set_cols([d])
    return buf


def _raise_fd_limit(want: int = 65536) -> None:
    """Zero-copy decode keeps one fd per mapped game block until its views die
    (the mmap dup's the fd); two iterations of 360 games overlap at the take() seam,
    plus ~300 worker pipes -- the default 1024 soft limit crashed the trainer
    (2026-08-22). Lift the soft limit toward the hard one."""
    if os.name != "posix":
        return
    try:
        import resource
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        new = min(max(soft, want), hard) if hard != resource.RLIM_INFINITY else max(soft, want)
        if new > soft:
            resource.setrlimit(resource.RLIMIT_NOFILE, (new, hard))
            print(f"[pcollect] RLIMIT_NOFILE {soft} -> {new}", flush=True)
    except Exception as e:                         # noqa: BLE001
        print(f"[pcollect] could not raise RLIMIT_NOFILE: {e!r}", flush=True)


_SHM_SEQ = [0]
_SHM_TRANSPORT = os.name == "posix"           # POSIX shm persists until unlink; Windows
_SHM_KEYS = ("x_act", "mask", "crit")                # frees it with the last handle


def sweep_stale_shm(root: str = "/dev/shm") -> int:
    """Unlink fishrl_<owner>_<worker>_<n> blocks whose owner trainer is dead."""
    if os.name != "posix" or not os.path.isdir(root):
        return 0
    n = 0
    for fn in os.listdir(root):
        if not fn.startswith("fishrl_"):
            continue
        try:
            owner = int(fn.split("_")[1])
        except (IndexError, ValueError):
            continue
        alive = True
        try:
            os.kill(owner, 0)
        except ProcessLookupError:
            alive = False
        except PermissionError:
            alive = True
        if owner == os.getpid() or not alive:
            try:
                os.unlink(os.path.join(root, fn)); n += 1
            except OSError:
                pass
    if n:
        print(f"[pcollect] swept {n} stale shared-memory block(s)", flush=True)
    return n


def _untrack(shm) -> None:
    """An ATTACHING process must not let its resource tracker reap the block."""
    from multiprocessing import resource_tracker
    try:
        resource_tracker.unregister(shm._name, "shared_memory")
    except Exception:                                  # noqa: BLE001
        pass


def _pool_block(total: int):
    """Borrow a pooled block (id, SharedMemory) that fits `total` bytes, or None."""
    q = _G.get("pool_free")
    if q is None or total > _G.get("pool_bytes", 0):
        return None
    try:
        bid = q.get(timeout=2.0)
    except Exception:                                  # noqa: BLE001 -- Empty: pool exhausted
        return None
    # the borrower's pid until the trainer has the block (-1) and returns it (0): a
    # block still under the pid of a worker that died never reached the trainer
    _G["pool_lease"][bid] = os.getpid()
    shm = _G["pool_open"].get(bid)
    if shm is None:
        from multiprocessing import shared_memory
        shm = shared_memory.SharedMemory(name=_G["pool_names"][bid])   # main owns/unlinks
        _G["pool_open"][bid] = shm
    return bid, shm


def _shm_pack(items: list) -> bytes:
    """Put every big array of the chunk's packed games into ONE shared-memory block
    and return a small pickle carrying its name + descriptors. The trainer's decode
    is then a memcpy per array (GIL released) instead of unpickling ~20 MB/game."""
    from multiprocessing import resource_tracker, shared_memory
    descs, total = [], 0
    for _idx, d in items:
        if not isinstance(d, dict) or "x_act" not in d:
            continue
        for k in _SHM_KEYS:
            a = np.ascontiguousarray(d[k])
            descs.append((d, k, a, total)); total += a.nbytes
    if total == 0:
        return pickle.dumps({"shm": None, "items": items}, protocol=pickle.HIGHEST_PROTOCOL)
    pooled = _pool_block(total)
    if pooled is not None:
        # Pooled block: pages stay mapped + resident in both processes across reuse --
        # no first-touch faults here, no munmap/page-free storm on the trainer
        # (measured 2026-08-22: ~1.5 s per 360 games, 20% of the iteration).
        bid, shm = pooled
        for d, k, a, off in descs:
            view = np.frombuffer(shm.buf, dtype=a.dtype, count=a.size, offset=off).reshape(a.shape)
            view[...] = a
            d[k] = ("shm", off, a.shape, a.dtype.str)
        del view, descs
        return pickle.dumps({"shm": None, "pool": bid, "items": items},
                            protocol=pickle.HIGHEST_PROTOCOL)
    # name carries the TRAINER's pid (shipped in _G) so a restart can sweep blocks whose
    # owner died with results unread (a STOP mid-flight leaked ~14 GB per restart)
    _SHM_SEQ[0] += 1
    name = f"fishrl_{_G.get('owner_pid', 0)}_{os.getpid()}_{_SHM_SEQ[0]}"
    shm = shared_memory.SharedMemory(name=name, create=True, size=total)
    for d, k, a, off in descs:
        view = np.frombuffer(shm.buf, dtype=a.dtype, count=a.size, offset=off).reshape(a.shape)
        view[...] = a
        d[k] = ("shm", off, a.shape, a.dtype.str)
    del view, descs                                # views of shm.buf must die before close()
    name = shm.name
    try:                                          # the TRAINER unlinks; this worker must
        resource_tracker.unregister(shm._name, "shared_memory")   # not reap it on recycle
    except Exception:                             # noqa: BLE001
        pass
    shm.close()
    return pickle.dumps({"shm": name, "items": items}, protocol=pickle.HIGHEST_PROTOCOL)


def _decode(blob: bytes, pool: list | None = None, lease=None) -> list:
    """Result blob -> [(idx, RolloutBuffer | timing dict)]. Both the zlib path and
    the shm memcpy path release the GIL, so gather/take run this in a thread pool.
    A pooled block the blob arrived in is marked as the trainer's in `lease`."""
    if blob[:1] == b"x":                          # zlib header: pickled-arrays transport
        items = pickle.loads(zlib.decompress(blob))
    else:
        from multiprocessing import shared_memory
        msg = pickle.loads(blob)
        items = msg["items"]
        if msg.get("pool") is not None and pool is not None:
            bid = int(msg["pool"])
            if lease is not None:
                lease[bid] = -1
            buf = pool[bid].buf
            for _idx, d in items:
                if not isinstance(d, dict):
                    continue
                for k in _SHM_KEYS:
                    v = d.get(k)
                    if isinstance(v, tuple) and v and v[0] == "shm":
                        _t, off, shape, dt = v
                        d[k] = np.frombuffer(buf, dtype=np.dtype(dt),
                                             count=int(np.prod(shape)), offset=off).reshape(shape)
                d["_blk"] = bid                      # returned to the pool by recycle()
            del buf
        elif msg["shm"] is not None:
            # Zero-copy: the column arrays are VIEWS into the block; the one copy left
            # is column()'s assembly into the batch. Lifetime: unlink now (POSIX keeps
            # the mapping valid), hand the memoryview + mmap to the arrays, and strip
            # them off the SharedMemory object so its close()/__del__ never sees
            # exported pointers. The mapping is released when the last view dies
            # (the RolloutBuffer of this iteration).
            shm = shared_memory.SharedMemory(name=msg["shm"])
            buf = shm.buf
            try:
                shm.unlink()
            except FileNotFoundError:
                pass
            shm._buf = None
            shm._mmap = None
            shm.close()                               # just the fd; mapping stays
            for _idx, d in items:
                if not isinstance(d, dict):
                    continue
                for k in _SHM_KEYS:
                    v = d.get(k)
                    if isinstance(v, tuple) and v and v[0] == "shm":
                        _t, off, shape, dt = v
                        d[k] = np.frombuffer(buf, dtype=np.dtype(dt),
                                             count=int(np.prod(shape)), offset=off).reshape(shape)
            del buf
    out = []
    for idx, item in items:
        out.append((idx, _unpack_buf(item) if idx >= 0 else item))
    return out


def _collect_chunk(learner_blob, specs: list, torch_seed: int) -> bytes:
    """Load this iteration's learner weights once, then play the chunk's games.
    Returns [(spec_index, RolloutBuffer), ...] as a COMPRESSED pickle. The
    weights arrive PRE-PICKLED: the main process serializes the 14 MB state
    dict once per iteration instead of once per chunk (the executor then only
    memcpys bytes per submit). The result is compressed HERE because the raw
    buffers are large (~90 KB/step, dominated by mostly-zero obs vectors that
    zlib crushes ~10x) -- shrinking both the queue traffic and the commit
    spike whose allocation failure once killed a whole session (MemoryError
    inside the executor's own result pickling, where no user code can catch)."""
    import torch
    from fishrl.train.inference import load_np_state
    torch.manual_seed(torch_seed)                      # reproducible action sampling per chunk
    if isinstance(learner_blob, tuple):                # ("ring", name, nbuf, cap, ver): weights
        _tag, name, nbuf, cap, ver = learner_blob      # live in shared memory, one write per
        if _WRING["ver"] >= ver:                       # iteration; skip if already at/above
            learner_blob = None
        else:
            learner_blob = _ring_read(name, nbuf, cap, ver)
            _WRING["ver"] = ver
    if learner_blob is not None:
        learner_state = pickle.loads(learner_blob)     # numpy arrays only (see np_state):
        load_np_state(_G["actor"], learner_state["actor"])    # plain-pickled torch tensors
                                                              # leak their storage on loads
    t0 = time.perf_counter()
    gap = (t0 - _WT["last_done"]) if _WT["last_done"] is not None else 0.0
    out = []
    for spec in specs:
        try:
            out.append((spec["idx"], _pack_buf(_collect_one(spec))))
        except Exception:                              # noqa: BLE001 -- reported to the trainer
            # A game that raises (an engine or env bug in a rare position) would fail
            # again on every replay of the same seed. It is returned empty with the
            # traceback; the trainer logs it and decides whether the run goes on.
            import traceback
            from fishrl.data.buffer import RolloutBuffer
            out.append((spec["idx"], _pack_buf(RolloutBuffer())))
            out.append((_FAILED, {"spec": {k: v for k, v in spec.items() if k != "opp_state"},
                                  "error": traceback.format_exc()}))
    play = time.perf_counter() - t0
    # worker timing rides along as a pseudo-row: gap = idle between tasks (task
    # feeding / result draining), play = inside the games (engine + forwards)
    out.append((_TIMING, {"gap": gap, "play": play, "pid": os.getpid()}))
    if _SHM_TRANSPORT:
        blob = _shm_pack(out)
    else:
        blob = zlib.compress(pickle.dumps(out, protocol=pickle.HIGHEST_PROTOCOL), 1)
    _WT["last_done"] = time.perf_counter()
    return blob


# ── main-process side ─────────────────────────────────────────────────────────

def _cpu_state(net) -> dict:
    """Weight-transport snapshot. NUMPY, not torch: see inference.np_state for
    the unpickle leak this dodges (workers' recycle creep + the server's fatal
    unbounded version of the same)."""
    from fishrl.train.inference import np_state
    return np_state(net)


class CollectorHung(RuntimeError):
    """A set of games did not come back within ParallelCollector.SET_TIMEOUT_S. The
    workers have been killed; the trainer saves and exits, and the launcher resumes."""


class CollectorStopped(Exception):
    """Raised out of gather/collect when a stop is requested DURING recovery, so a
    resource storm's backoff doesn't swallow the End-session button: the trainer
    only polls STOP at the iteration boundary, and a multi-minute pool-recovery
    would otherwise hold the loop there for minutes. The trainer catches this and
    checkpoints-and-exits like any other stop."""


class ParallelCollector:
    """Persistent collector pool. `collect(m, specs, it)` plays every spec with
    the CURRENT weights of `m` and returns the RolloutBuffers in spec order."""

    def __init__(self, cfg, workers: int, should_stop=None):
        self.workers = workers
        self._should_stop = should_stop           # () -> bool: honored during recovery backoff
        self._last_blob: bytes = b""
        scen_names: list = []
        if cfg.scenarios_in_pool:
            from fishrl.train.scenarios import scenario_names
            scen_names = [n for n in scenario_names()
                          if cfg.scenario_weights.get(n, 1.0) > 0]
        lite = {"d_model": cfg.d_model, "tf_layers": cfg.tf_layers, "tf_heads": cfg.tf_heads,
                "ctx_dim": cfg.ctx_dim, "amp": cfg.amp, "max_decisions": cfg.max_decisions,
                "text_change_mode": cfg.text_change_mode,
                "scenario_selfplay_frac": float(cfg.scenario_selfplay_frac),
                "scenario_names": scen_names,
                "owner_pid": os.getpid(),
                "affinity": parse_affinity(cfg.collect_affinity)}
        self._server = None
        if cfg.infer_server:
            from fishrl.train.inference import InferenceServer
            self._server = InferenceServer(lite | {"device": cfg.device}, workers)
            lite = lite | {"serve_shm": self._server.shm.name,
                           "serve_nslots": self._server.nslots,
                           "serve_lock": self._server.claim_lock}
            print(f"[infer] batched inference server on {cfg.device} "
                  f"({self._server.nslots} slots)", flush=True)
        self._lite = lite                              # kept so a poisoned pool can be rebuilt
        sweep_stale_shm()
        _raise_fd_limit()
        # Workers are single-threaded BY DESIGN (one game each, batch-1 / served
        # forwards). torch.set_num_threads(1) in _winit is too late for the OpenBLAS /
        # OpenMP pools numpy spins up at import: a host env of OMP_NUM_THREADS=62
        # (the Vast.ai image, 2026-08-22) gave 120 workers x 62 BLAS threads, every
        # tiny per-decision numpy op paying a 62-thread futex barrier (workers at
        # ~19% CPU, asleep in futex_wait). Spawned children inherit os.environ, so
        # pin it HERE, before the pool exists. The parent's own pools are untouched.
        for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                  "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            os.environ[k] = "1"
        # Pooled result blocks (POSIX): created here, borrowed by workers through a
        # free-list queue, returned by recycle() once the batch tensors exist.
        self._pool: list = []
        self._pool_free = None
        self._lease = None             # per block: 0 free, a worker's pid, -1 the trainer
        self._blocks_adrift = False    # a killed pool may have taken blocks with it
        n_blocks = int(cfg.shm_pool_blocks or 0)
        if _SHM_TRANSPORT and n_blocks > 0:
            import multiprocessing
            from multiprocessing import shared_memory
            ctx = multiprocessing.get_context("spawn")
            self._pool_ctx = ctx
            self._pool_free = ctx.Queue()
            lease = ctx.RawArray("i", n_blocks)
            self._lease = np.frombuffer(lease, dtype=np.int32)
            block_bytes = int(cfg.shm_block_mb) << 20
            for i in range(n_blocks):
                self._pool.append(shared_memory.SharedMemory(
                    name=f"fishrl_{os.getpid()}_pool_{i}", create=True, size=block_bytes))
                self._pool_free.put(i)
            lite = lite | {"pool_names": [b.name for b in self._pool], "pool_bytes": block_bytes,
                           "pool_free": self._pool_free, "pool_lease": lease}
            self._lite = lite
            print(f"[pcollect] shm result pool: {n_blocks} x {block_bytes >> 20} MB "
                  f"(pages allocated on first use)", flush=True)
        self._gen = 0                  # pool generation (see _submit)
        self.failures: list = []       # games a worker returned empty (see pop_failures)
        self._ex = self._new_executor()
        # Weights ring: the per-iteration learner blob is written ONCE into shared
        # memory and tasks carry a version stamp, instead of every task hauling the
        # ~10 MB blob through the executor's single feeder pipe (120 tasks/iter =
        # 1.2 GB/iter serialised behind the main thread's GIL -- workers sat at ~19%
        # CPU blocked on that pipe, 2026-08-22). 4 slots so in-flight tasks from
        # older sets still find their stamp; a worker that misses reads the newest.
        self._ring = None
        self._ring_n = 4
        self._ring_cap = 0
        self._ring_ver = 0
        self.timing = {"gap_s": 0.0, "play_s": 0.0, "n": 0}
        self._dec = ThreadPoolExecutor(max_workers=12, thread_name_prefix="pcollect-decode")

    # A set of games normally takes seconds, a pool warm-up under a minute and the
    # retry backoffs four: past this the set is not coming back.
    SET_TIMEOUT_S = 900.0
    # Workers are replaced this often as a backstop against a slow leak in a worker
    # (the one known leak, torch tensor unpickling of the weights, is fixed at the
    # source by the numpy transport format; see inference.np_state). A fresh pool
    # rebuilds every scenario pool in every worker (~50 s for 16 of them), so this
    # is set where that is rare.
    RENEW_EVERY_S = 5 * 3600.0

    def _new_executor(self) -> ProcessPoolExecutor:
        # Spawned, never forked: the trainer has dozens of threads (CUDA, decode,
        # buffer copies) whose locks a forked child would inherit mid-held, and a
        # spawned worker reads the thread-count environment pinned above at import.
        # No max_tasks_per_child: on CPython 3.12 a worker that retires is replaced
        # only if no other worker is idle at that moment, so the pool shrinks and can
        # be left with queued tasks and no worker at all.
        import multiprocessing
        self._gen += 1
        self._born = time.monotonic()
        return ProcessPoolExecutor(max_workers=self.workers,
                                   mp_context=multiprocessing.get_context("spawn"),
                                   initializer=_winit, initargs=(self._lite,))

    def between_sets(self) -> bool:
        """Housekeeping for the moment nothing is in flight (between a gather and the
        next submit): blocks lost with a killed pool go back on the free list, and the
        worker processes are replaced once they are RENEW_EVERY_S old. True if they
        were."""
        self._return_lost_blocks()
        if time.monotonic() - self._born < self.RENEW_EVERY_S:
            return False
        self._ex.shutdown(wait=True)
        self._free_inference_slots()
        self._ex = self._new_executor()
        return True

    def _free_inference_slots(self) -> None:
        """With no worker alive: every slot free and a claim lock nobody holds."""
        if self._server is not None:
            self._server.reset_claims()
            self._lite = self._lite | {"serve_lock": self._server.claim_lock}

    def _return_lost_blocks(self) -> None:
        """Pooled blocks a killed worker had borrowed and never delivered go back on
        the free list. Only with nothing in flight: every block that did arrive has
        been decoded by then and is marked as the trainer's."""
        if not self._blocks_adrift or self._lease is None:
            return
        from fishrl.train.inference import _pid_alive
        held = [int(b) for b in np.flatnonzero(self._lease > 0)]
        for bid in held:
            if not _pid_alive(int(self._lease[bid])):
                self._lease[bid] = 0
                self._pool_free.put(bid)
        self._blocks_adrift = bool((self._lease > 0).any())

    def _await(self, fut, deadline: float):
        """The task's result, or CollectorHung if it is not done by `deadline`."""
        try:
            return fut.result(timeout=max(0.0, deadline - time.monotonic()))
        except _FutTimeout:
            if fut.done():                             # a TimeoutError the task raised
                raise
            self._abandon("a collector task")

    def _abandon(self, what: str):
        """Kill the workers of a pool that stopped answering (a live worker would keep
        the interpreter from exiting) and raise CollectorHung."""
        for proc in list(getattr(self._ex, "_processes", {}).values()):
            try:
                proc.kill()
            except Exception:                          # noqa: BLE001
                pass
        try:
            self._ex.shutdown(wait=False, cancel_futures=True)
        except Exception:                              # noqa: BLE001
            pass
        raise CollectorHung(f"{what} not back after {self.SET_TIMEOUT_S:.0f} s; workers killed")

    def _rebuild(self) -> None:
        """Replace a pool a dead worker has poisoned (every later submit or result
        on it raises BrokenProcessPool). Its surviving workers are killed first, so
        nothing of the old pool can still be holding an inference slot, the claim
        lock or the block queue's lock; the new pool gets fresh ones."""
        from multiprocessing.connection import wait as _mpwait
        procs = list((getattr(self._ex, "_processes", None) or {}).values())
        try:
            self._ex.shutdown(wait=False, cancel_futures=True)
        except Exception:                              # noqa: BLE001 -- a dead pool may refuse
            pass
        for proc in procs:
            try:
                proc.kill()
            except Exception:                          # noqa: BLE001
                pass
        # by sentinel, not join(): the pool's own thread reaps the same processes
        alive, deadline = [p.sentinel for p in procs], time.monotonic() + 10.0
        while alive and time.monotonic() < deadline:
            gone = _mpwait(alive, timeout=max(0.0, deadline - time.monotonic()))
            alive = [s for s in alive if s not in gone]
        if not alive:
            self._free_inference_slots()
            self._new_free_list()
        self._blocks_adrift = self._lease is not None
        self._ex = self._new_executor()

    def _new_free_list(self) -> None:
        """With no worker alive: a new free-list queue holding every block nobody
        has. A worker killed inside the old queue's get() died holding its reader
        lock, after which no worker could take a block from it again. Blocks under a
        dead worker's pid are not put on it here: a blob that was delivered and is
        not decoded yet may still name one (see _return_lost_blocks)."""
        if self._lease is None:
            return
        self._pool_free = self._pool_ctx.Queue()
        for bid in np.flatnonzero(self._lease == 0):
            self._pool_free.put(int(bid))
        self._lite = self._lite | {"pool_free": self._pool_free}

    def _submit(self, ref, chunk: list, seed: int):
        """One chunk onto the pool; the future remembers which pool it rode on, so a
        failure that pool's death caused does not rebuild its replacement."""
        try:
            fut = self._ex.submit(_collect_chunk, ref, chunk, seed)
        except BrokenProcessPool as e:                 # a worker died while the pool idled
            print(f"[pcollect] pool not usable at submit ({e!r}); rebuilding", flush=True)
            self._rebuild()
            fut = self._ex.submit(_collect_chunk, ref, chunk, seed)
        fut.pool_gen = self._gen
        return fut

    @staticmethod
    def opp_state_for(member) -> dict:
        """A frozen past-self's actor as a numpy state_dict, shipped WITH its spec.
        Workers are anonymous under ProcessPoolExecutor, so a ship-once cache
        can't guarantee coverage."""
        return _cpu_state(member.models.actor)

    def submit(self, m, specs: list, it: int, per_game: bool = False) -> list:
        """Ship the CURRENT weights of `m` and start the specs' games on the pool;
        returns [(future, chunk, seed), ...] work items (gather needs the args to
        resubmit a failed chunk). Round-robin chunking, or with `per_game` one task
        per game, full games ahead of the shorter scenario starts: a set is then as
        slow as its longest game and no worker idles behind a neighbour's chunk. One
        weights shipment per set. Split from `gather` so a pipelined trainer can overlap the games
        with the GPU update -- the weights are snapshotted HERE, so what the games
        are played with is fixed at submit time regardless of later updates to `m`."""
        for i, s in enumerate(specs):
            s["idx"] = i
        learner_blob = pickle.dumps({"actor": _cpu_state(m.actor)},
                                    protocol=pickle.HIGHEST_PROTOCOL)          # serialize ONCE, memcpy per chunk
        self._last_blob = learner_blob                 # for gather's resubmit path
        ring_ref = self._ring_write(learner_blob)
        if self._server is not None:
            # Same blob, applied + ACKed before any chunk starts: served forwards
            # are exactly as fresh as the worker-local weights they replace.
            self._server.push_weights(learner_blob)
        items = []
        chunks = ([[s] for s in specs] if per_game else
                  [specs[w::self.workers] for w in range(self.workers)])
        order = (sorted(range(len(chunks)), key=lambda w: chunks[w][0]["kind"] == "scenario")
                 if per_game else range(len(chunks)))
        for w in order:
            chunk = chunks[w]
            if chunk:
                seed = (it * 1009 + w) % (2**31)
                items.append((self._submit(ring_ref, chunk, seed), chunk, seed))
        return items

    def _ring_write(self, blob: bytes) -> tuple:
        """Write `blob` into the next ring slot; returns the task-side reference."""
        from multiprocessing import shared_memory
        if self._ring is None or len(blob) > self._ring_cap:
            if self._ring is not None:
                try:
                    self._ring.close(); self._ring.unlink()
                except Exception:                      # noqa: BLE001
                    pass
            self._ring_cap = int(len(blob) * 1.25) + 4096
            self._ring = shared_memory.SharedMemory(
                create=True, size=self._ring_n * 16 + self._ring_n * self._ring_cap)
            np.ndarray((self._ring_n, 2), dtype=np.int64, buffer=self._ring.buf)[:] = -1
        self._ring_ver += 1
        ver = self._ring_ver
        slot = ver % self._ring_n
        hdr = np.ndarray((self._ring_n, 2), dtype=np.int64, buffer=self._ring.buf)
        hdr[slot, 0] = -1                              # invalidate while writing
        off = self._ring_n * 16 + slot * self._ring_cap
        self._ring.buf[off:off + len(blob)] = blob
        hdr[slot, 1] = len(blob)
        hdr[slot, 0] = ver                             # bytes first, stamp last
        return ("ring", self._ring.name, self._ring_n, self._ring_cap, ver)

    def gather(self, items: list, n_specs: int) -> list:
        """Block on the work items and return the RolloutBuffers in spec order.
        Failed chunks are replayed together (see `_retry_chunks`) rather than
        propagated, so a dead worker or a transient resource spike does not end a
        multi-day run."""
        out: dict = {}
        blobs: list = [None] * len(items)
        failed = []
        deadline = time.monotonic() + self.SET_TIMEOUT_S
        for k, (fut, chunk, seed) in enumerate(items):
            try:
                blobs[k] = self._await(fut, deadline)
            except CollectorHung:
                raise
            except Exception as e:                     # noqa: BLE001 -- retry ANY chunk failure
                failed.append((k, fut, chunk, seed, e))
        for k, blob in self._retry_chunks(failed):
            blobs[k] = blob
        for decoded in self._dec.map(lambda b: _decode(b, self._pool, self._lease), blobs):
            for idx, buf in decoded:
                if idx < 0:
                    self._note_pseudo(idx, buf); continue
                out[idx] = buf
        return [out[i] for i in range(n_specs)]

    def _note_pseudo(self, idx: int, row: dict) -> None:
        if idx == _FAILED:
            self.failures.append(row)
        else:
            self._note_timing(row)

    def pop_failures(self) -> list:
        """Games that raised in a worker since the last call, as
        [{"spec": ..., "error": traceback}]. Each came back as an empty buffer."""
        out, self.failures = self.failures, []
        return out

    def _note_timing(self, t: dict) -> None:
        self.timing["gap_s"] += t["gap"]; self.timing["play_s"] += t["play"]; self.timing["n"] += 1

    def pop_timing(self) -> dict:
        """Mean worker gap/play seconds per task since the last call."""
        t, n = self.timing, max(self.timing["n"], 1)
        out = {"worker_gap_s": t["gap_s"] / n, "worker_play_s": t["play_s"] / n, "worker_tasks": t["n"]}
        self.timing = {"gap_s": 0.0, "play_s": 0.0, "n": 0}
        return out

    def take(self, items: list, n: int) -> tuple:
        """Streamed gather: block until `n` of the single-game work items have
        finished and return ([(idx_in_items, RolloutBuffer), ...] in completion
        order, remaining items). Failures retry like `gather`."""
        pending = {fut: i for i, (fut, _c, _s) in enumerate(items)}
        got: list = []
        decoding: list = []                            # (i, future-of-decode)
        while len(got) + len(decoding) < n and pending:
            done, _ = _fwait(list(pending), timeout=self.SET_TIMEOUT_S,
                             return_when=FIRST_COMPLETED)
            if not done:
                self._abandon(f"{len(pending)} streamed games")
            # several may land together: take at most n overall, the rest stay pending
            for fut in sorted(done, key=pending.get)[:n - len(got) - len(decoding)]:
                i = pending.pop(fut)
                _f, chunk, seed = items[i]
                try:
                    blob = fut.result()
                except Exception as e:                 # noqa: BLE001 -- retry ANY failure
                    blob = self._retry_chunks([(i, fut, chunk, seed, e)])[0][1]
                decoding.append((i, self._dec.submit(_decode, blob, self._pool, self._lease)))
        for i, df in decoding:
            for idx, buf in df.result():
                if idx < 0:
                    self._note_pseudo(idx, buf); continue
                got.append((i, buf))
        rest = [items[i] for i in sorted(pending.values())]
        return got, rest

    # Escalating backoff (~3.9 min total) so recovery OUTLASTS a resource storm:
    # the eval-panel burst that triggers WinError 1450 lasts "a couple of minutes",
    # and the old 2x10s retry gave up inside it and crashed the run.
    _RETRY_BACKOFFS = (10, 20, 40, 60, 60, 60)

    def _sleep_or_stop(self, seconds: float) -> bool:
        """Sleep up to `seconds`, but wake early (returning True) the moment a stop
        is requested -- so the End-session button is honored during a recovery storm,
        not only at the loop boundary the trainer polls."""
        import time as _t
        if self._should_stop is None:
            _t.sleep(seconds)
            return False
        for _ in range(int(seconds * 10)):
            if self._should_stop():
                return True
            _t.sleep(0.1)
        return self._should_stop()

    def _retry_chunks(self, failed: list) -> list:
        """Replay failed chunks instead of losing the run to them; `failed` is
        [(key, future, chunk, seed, error)], the result [(key, blob)]. Two failure
        modes under system pressure:
          * a TRANSIENT allocation or pipe failure (MemoryError, 'insufficient system
            resources' mid-send): a gc and a backoff clear it;
          * a worker KILLED mid-task, which poisons the whole ProcessPoolExecutor
            (BrokenProcessPool on every chunk in flight): the pool is rebuilt ONCE
            and all of its chunks are resubmitted together, so recovery costs one
            worker warm-up, not one per chunk.
        Chunks whose pool was already replaced are resubmitted at once; otherwise the
        backoff escalates to outlast the storm. A stop requested mid-backoff raises
        CollectorStopped so the trainer can exit gracefully rather than wait out the
        whole schedule."""
        import gc
        out = []
        for attempt, wait in enumerate(self._RETRY_BACKOFFS, 1):
            if not failed:
                break
            stale = all(isinstance(e, BrokenProcessPool)
                        and getattr(f, "pool_gen", self._gen) != self._gen
                        for _k, f, _c, _s, e in failed)
            broken = bool(getattr(self._ex, "_broken", None)) or any(
                isinstance(e, BrokenProcessPool)
                and getattr(f, "pool_gen", self._gen) == self._gen
                for _k, f, _c, _s, e in failed)
            if not stale:
                print(f"[pcollect] {len(failed)} chunk(s) failed ({failed[0][4]!r}); "
                      f"{'rebuilding pool + ' if broken else ''}"
                      f"retry {attempt}/{len(self._RETRY_BACKOFFS)} after {wait}s", flush=True)
                gc.collect()
                if self._sleep_or_stop(wait):
                    raise CollectorStopped()
            if broken:
                self._rebuild()
            futs = [(k, self._submit(self._last_blob, chunk, seed), chunk, seed)
                    for k, _f, chunk, seed, _e in failed]
            failed = []
            deadline = time.monotonic() + self.SET_TIMEOUT_S
            for k, fut, chunk, seed in futs:
                try:
                    out.append((k, self._await(fut, deadline)))
                except CollectorHung:
                    raise
                except Exception as e:                 # noqa: BLE001
                    failed.append((k, fut, chunk, seed, e))
        if failed:
            raise failed[0][4]                         # backoff exhausted: the session ends
        return out

    def collect(self, m, specs: list, it: int) -> list:
        """Synchronous submit+gather: play every spec with the CURRENT weights of
        `m` (strictly on-policy, exactly like the serial path)."""
        self.between_sets()
        return self.gather(self.submit(m, specs, it), len(specs))

    def recycle(self, block_ids) -> None:
        """Return pooled blocks after every view into them is gone (buffer.release())."""
        if self._pool_free is None:
            return
        for bid in block_ids:
            self._lease[int(bid)] = 0
            self._pool_free.put(int(bid))

    def close(self) -> None:
        for b in self._pool:
            try:
                b.unlink()
            except Exception:                          # noqa: BLE001
                pass
            # Detach rather than close(): a view of a block may still be alive somewhere
            # (an in-flight decoded game at shutdown) and close() would raise BufferError
            # from __del__ at interpreter teardown. The mapping dies with the process.
            b._buf = None
            b._mmap = None
        self._pool = []
        if self._ring is not None:
            try:
                self._ring.close(); self._ring.unlink()
            except Exception:                          # noqa: BLE001
                pass
            self._ring = None
        self._ex.shutdown(wait=False, cancel_futures=True)
        self._dec.shutdown(wait=False)
        if self._server is not None:
            self._server.close()
