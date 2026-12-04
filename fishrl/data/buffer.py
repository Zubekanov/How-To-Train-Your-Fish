"""Rollout storage: per-transition records, per-seat GAE, and tensor batching.

Two backings, one API:
  * per-step `Step` objects (serial collectors, tests, eval tools) -- `add()`;
  * columnar (parallel collection): per-game dicts of stacked arrays (`cols`),
    each covering a contiguous run of decisions. The trainer's batch is built
    straight from these -- no per-step objects are ever created.
`steps` is a property: on a columnar buffer it materialises Step VIEWS lazily,
only for callers that actually index per-step objects.

Observation rows are stored as float16: every field is a 0/1 flag, a small
integer (token indices <= 95) or a /10../80-normalised count, all exact or well
inside fp16 precision, and it halves shared-memory, host and PCIe traffic. Models
cast to float32 on entry.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch

from fishrl.obs.encoder import OBS_IN_PAY
from fishrl.train.advantages import gae, seat_outcome

OBS_DTYPE = np.float16
_POOL = ThreadPoolExecutor(max_workers=8, thread_name_prefix="buffer-copy")


def _threaded_copy(out: np.ndarray, parts: list) -> None:
    """Copy `parts` back to back into `out` on the module thread pool: slice
    assignment releases the GIL, so the batch assembly runs at memory bandwidth."""
    offs = np.cumsum([0] + [p.shape[0] for p in parts[:-1]])

    def _cp(i):
        out[offs[i]:offs[i] + parts[i].shape[0]] = parts[i]
    list(_POOL.map(_cp, range(len(parts))))


def _pconcat(parts: list) -> np.ndarray:
    """np.concatenate for a few hundred large contiguous blocks (threaded when big)."""
    if len(parts) == 1:
        return np.array(parts[0])                       # copy: never hand out a pool view
    total = sum(p.shape[0] for p in parts)
    if total * parts[0][0].nbytes < (64 << 20):
        return np.concatenate(parts)
    out = np.empty((total,) + parts[0].shape[1:], dtype=parts[0].dtype)
    _threaded_copy(out, parts)
    return out


_PINNED: dict = {}      # (dtype, row_shape) -> persistent pinned staging tensor


def _dev_concat(parts: list, device) -> torch.Tensor:
    """Assemble per-game blocks into one device tensor: threaded memcpy into a
    persistent PINNED staging buffer, then a single pinned->device copy."""
    total = sum(p.shape[0] for p in parts)
    row_shape = tuple(parts[0].shape[1:])
    np_dtype = parts[0].dtype
    key = (np_dtype.str, row_shape)
    stage = _PINNED.get(key)
    if stage is None or stage.shape[0] < total:
        cap = int(total * 1.25) + 1
        stage = torch.empty((cap,) + row_shape, dtype=torch.from_numpy(np.empty(0, np_dtype)).dtype,
                            pin_memory=True)
        _PINNED[key] = stage
    host = stage[:total].numpy()
    if total * parts[0][0].nbytes < (64 << 20):
        off = 0
        for p in parts:
            host[off:off + p.shape[0]] = p
            off += p.shape[0]
    else:
        _threaded_copy(host, parts)
    return stage[:total].to(device, non_blocking=False, copy=True)   # sync + copy: the stage is reused


@dataclass
class Step:
    seat: str
    x_act: np.ndarray        # float16[OBS_DIM] actor observation
    mask: np.ndarray         # int8[A.N]
    action: int
    logp: float
    value: float             # seat-frame value from the (old) critic, filled post-collection
    crit: np.ndarray         # float16[CRITIC_DIM] critic observation
    winner: str | None = None
    game_id: int = 0         # buffer-local game index (renumbered by `merge`) so GAE
                             # never crosses a game boundary
    truncated: bool = False  # decision-cap cut (winner None but the game wasn't decided)
    deckout_end: bool = False  # the game ended by an empty-library draw (engine reason) --
                               # the label domain of the critic's parity aux head


_COLS = ("x_act", "mask", "crit")


def pack_steps(steps: list) -> dict:
    """Columnar form of a run of Steps (the parallel workers' transport format)."""
    st = steps
    if not st:
        return {"n": 0}
    return {
        "n": len(st),
        "seat": np.array([x.seat == "p1" for x in st], dtype=np.bool_),
        "x_act": np.stack([x.x_act for x in st]),
        "mask": np.stack([x.mask for x in st]),
        "crit": np.stack([x.crit for x in st]),
        "action": np.array([x.action for x in st], dtype=np.int64),
        "logp": np.array([x.logp for x in st], dtype=np.float64),
        "value": np.array([x.value for x in st], dtype=np.float64),
        "winner": [x.winner for x in st],
        "game_id": np.array([x.game_id for x in st], dtype=np.int64),
        "truncated": np.array([x.truncated for x in st], dtype=np.bool_),
        "deckout_end": np.array([x.deckout_end for x in st], dtype=np.bool_),
    }


def unpack_steps(d: dict) -> list:
    """Step VIEWS into one columnar dict (no array copies)."""
    n = int(d.get("n", 0))
    if n == 0:
        return []
    return [Step(
        seat="p1" if d["seat"][i] else "p2", x_act=d["x_act"][i], mask=d["mask"][i],
        action=int(d["action"][i]), logp=float(d["logp"][i]), value=float(d["value"][i]),
        crit=d["crit"][i], winner=d["winner"][i], game_id=int(d["game_id"][i]),
        truncated=bool(d["truncated"][i]), deckout_end=bool(d["deckout_end"][i]))
        for i in range(n)]


def _host(a) -> np.ndarray:
    return a.cpu().numpy() if isinstance(a, torch.Tensor) else np.asarray(a)


class RolloutBuffer:
    def __init__(self, steps: list | None = None, games: list | None = None,
                 meta: list | None = None):
        self._steps: list = list(steps) if steps else []
        self.games: list = list(games) if games else []   # per-game winner, indexed by game_id
        self.meta: list = list(meta) if meta else []      # per-game {"truncated", ...}
        self.cols: list = []                              # columnar backing (per-game dicts)
        self._colcache: dict = {}
        # When set (the trainer's update device), columnar `column()` assembles the big
        # arrays straight into a device tensor -- one copy per game block, no host concat,
        # no second host->device copy in fill_critic_values / ppo_update.
        self.device = None

    # ── backing ────────────────────────────────────────────────────────────────
    @property
    def columnar(self) -> bool:
        return bool(self.cols)

    @property
    def steps(self) -> list:
        """Per-step records; on a columnar buffer materialised lazily as views."""
        if self.cols and not self._steps:
            for c in self.cols:
                self._steps.extend(unpack_steps(c))
        return self._steps

    @steps.setter
    def steps(self, value: list) -> None:
        self._steps = list(value)
        self.cols = []
        self._colcache = {}

    def add(self, step: Step):
        if self.cols:                                     # fall back to per-step backing
            _ = self.steps
            self.cols = []
            self._colcache = {}
        self._steps.append(step)

    def set_cols(self, cols: list) -> None:
        """Adopt columnar backing (parallel collection)."""
        self.cols = list(cols)
        self._steps = []
        self._colcache = {}

    def __len__(self):
        if self.cols:
            return sum(int(c["n"]) for c in self.cols)
        return len(self._steps)

    def release(self) -> list:
        """Drop the per-step arrays and columnar backing (shared-memory views under
        parallel collection) once the batch tensors exist. Returns the pooled block
        ids the columns lived in (for ParallelCollector.recycle)."""
        ids = [c["_blk"] for c in self.cols if isinstance(c, dict) and "_blk" in c]
        self._steps = []
        self.cols = []
        self._colcache = {}
        return ids

    # ── columns ────────────────────────────────────────────────────────────────
    def column(self, name: str):
        """Stacked (T, ...) array for x_act / mask / crit -- numpy, or a torch tensor
        on `self.device` when that is set (columnar only)."""
        if self.cols:
            if name in self._colcache:
                return self._colcache[name]
            parts = [c[name] for c in self.cols if int(c["n"])]
            if not parts:
                out = np.zeros((0,), dtype=np.float32)
            elif self.device is not None:
                out = _dev_concat(parts, self.device)
            else:
                out = _pconcat(parts)
            self._colcache[name] = out
            return out
        return np.stack([getattr(s, name) for s in self._steps])

    def scalar(self, name: str) -> np.ndarray:
        """Per-step scalar column: seat (bool p1), action, logp, value, game_id,
        truncated, deckout_end, y_p1 (bool), valid (bool)."""
        if self.cols:
            if name in ("y_p1", "valid"):
                w = [x for c in self.cols if int(c["n"]) for x in c["winner"]]
                return (np.array([x == "p1" for x in w], dtype=np.bool_) if name == "y_p1"
                        else np.array([x is not None for x in w], dtype=np.bool_))
            parts = [np.asarray(c[name]) for c in self.cols if int(c["n"])]
            return np.concatenate(parts) if parts else np.zeros((0,))
        st = self._steps
        if name == "seat":
            return np.array([s.seat == "p1" for s in st], dtype=np.bool_)
        if name == "y_p1":
            return np.array([s.winner == "p1" for s in st], dtype=np.bool_)
        if name == "valid":
            return np.array([s.winner is not None for s in st], dtype=np.bool_)
        dt = {"action": np.int64, "game_id": np.int64, "truncated": np.bool_,
              "deckout_end": np.bool_}.get(name, np.float64)
        return np.array([getattr(s, name) for s in st], dtype=dt)

    def set_values(self, values: np.ndarray) -> None:
        """Write the critic's seat-frame values for every step (fill_critic_values)."""
        if self.cols:
            off = 0
            for c in self.cols:
                n = int(c["n"])
                if n:
                    c["value"] = np.asarray(values[off:off + n], dtype=np.float64)
                off += n
            return
        for s, v in zip(self._steps, values):
            s.value = float(v)

    # ── composition ────────────────────────────────────────────────────────────
    def merge(self, other: "RolloutBuffer") -> None:
        """Append another buffer's games, renumbering its game_ids so they stay
        unique -- GAE segments must never fuse across buffers that each started
        numbering at 0."""
        base = len(self.games)
        self._colcache = {}
        both_cols = other.cols and (self.cols or len(self) == 0)
        if both_cols:
            for c in other.cols:
                c = dict(c)
                if int(c["n"]):
                    c["game_id"] = np.asarray(c["game_id"], dtype=np.int64) + base
                self.cols.append(c)
            self._steps = []
        else:
            mine = self.steps                             # materialise if needed
            for s in other.steps:
                s.game_id += base
            mine.extend(other.steps)
            self.cols = []
        self.games.extend(other.games)
        self.meta.extend(other.meta)

    # ── batch ──────────────────────────────────────────────────────────────────
    def compute(self, gamma: float, lam: float, p1_adv_weight: float = 1.0) -> dict:
        """Per-(game, seat) GAE advantages and the stacked batch tensors.

        Advantages run over each seat's ordered subsequence WITHIN one game: the
        terminal +-1 lands on its own last decision and never bootstraps into the
        next game; a truncated game bootstraps its tail with the critic's own value.

        Forced steps (exactly one legal action) stay in the batch for GAE and the
        critic but carry no policy gradient (log pi of the only action is 0 for any
        parameters), so `has_choice` marks the rows the actor trains on, and the
        advantage normalisation runs over those rows only.

        `p1_adv_weight` (>1) scales p1-seat advantages before the normalisation,
        steering the shared policy's capacity toward the seat the vs-heuristic
        metric measures. 1.0 = symmetric."""
        T = len(self)
        seat_p1 = self.scalar("seat")
        value = self.scalar("value").astype(np.float32)
        game_id = self.scalar("game_id")
        truncated = self.scalar("truncated")
        winners = ([x for c in self.cols if int(c["n"]) for x in c["winner"]] if self.cols
                   else [s.winner for s in self._steps])
        x_act = self.column("x_act")
        mask = self.column("mask")
        has_choice = _host((mask != 0).sum(1) > 1) if T else np.zeros(0, dtype=np.bool_)
        in_pay = _host(x_act[:, OBS_IN_PAY] > 0.5) if T else np.zeros(0, dtype=np.bool_)
        adv = np.zeros(T, dtype=np.float32)
        # raw seat-frame lambda-return (adv + V, BEFORE the p1 weight and the
        # normalisation) in the p1 frame: the critic's bootstrapped target for
        # Config.critic_td_mix. Lives in [-1, 1] like the outcome it blends with.
        ret_p1 = np.zeros(T, dtype=np.float32)
        # index of the next decision of the SAME seat in the SAME game with no opponent
        # decision in between (steps are appended in decision order), when THIS step
        # is a mana-payment step; else -1. Paying a cost is information-free
        # bookkeeping, so V should not move across it (critic_consistency and the
        # critic-jump telemetry read these pairs).
        det_next = np.full(T, -1, dtype=np.int64)
        segments: dict[tuple, list[int]] = {}
        for i in range(T):
            segments.setdefault((int(game_id[i]), bool(seat_p1[i])), []).append(i)
        for (_gid, p1), idxs in segments.items():
            seat = "p1" if p1 else "p2"
            values = value[idxs]
            rewards = np.zeros(len(idxs), dtype=np.float32)
            last = idxs[-1]
            rewards[-1] = seat_outcome(winners[last], seat)
            bootstrap = values[-1] if truncated[last] else 0.0
            a, ret = gae(values, rewards, gamma, lam, bootstrap=bootstrap)
            ia = np.asarray(idxs)
            ret_p1[ia] = (1.0 if p1 else -1.0) * ret
            nxt, here = ia[1:], ia[:-1]
            adjacent = (nxt == here + 1) & in_pay[here]
            det_next[here[adjacent]] = nxt[adjacent]
            if p1 and p1_adv_weight != 1.0:
                a = a * p1_adv_weight
            adv[ia] = a
        if has_choice.any():
            sel = adv[has_choice]
            if sel.std() > 1e-6:
                adv = (adv - sel.mean()) / (sel.std() + 1e-8)
        y_p1 = self.scalar("y_p1")
        valid = self.scalar("valid")
        deckout = self.scalar("deckout_end")
        return {
            "x_act": torch.as_tensor(x_act),
            "crit": torch.as_tensor(self.column("crit")),
            "mask": torch.as_tensor(mask),
            "action": torch.as_tensor(self.scalar("action"), dtype=torch.long),
            "old_logp": torch.as_tensor(self.scalar("logp"), dtype=torch.float32),
            "adv": torch.as_tensor(adv, dtype=torch.float32),
            "ret_p1": torch.as_tensor(ret_p1, dtype=torch.float32),
            "det_next": torch.as_tensor(det_next, dtype=torch.long),
            "has_choice": torch.as_tensor(has_choice, dtype=torch.bool),
            # seat-frame critic value + seat sign: lets critic_metrics score the
            # pre-update critic from fill_critic_values' forward instead of redoing it
            "value": torch.as_tensor(value, dtype=torch.float32),
            "seat_sign": torch.as_tensor(np.where(seat_p1, 1.0, -1.0), dtype=torch.float32),
            "y_p1": torch.as_tensor(y_p1, dtype=torch.float32),
            "valid": torch.as_tensor(valid, dtype=torch.float32),
            # parity-aux label domain: decided games that ended by decking
            "deckout_valid": torch.as_tensor(deckout & valid, dtype=torch.float32),
        }
