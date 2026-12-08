"""Run every check on the clean code and under each seeded bug.

python -m fishrl.audit                 the matrix: which check catches which bug
python -m fishrl.audit --clean         the checks on the clean code only
python -m fishrl.audit --scale 0.5     half the game budget per check
python -m fishrl.audit --cross         every check under every bug

A check catches a seeded bug when it reports a finding the clean run does not, or
more of one. The clean run's own findings are printed first: they are the open
limits of the code as it stands. A seeded bug is run against the checks that
share its scope: the game (rules, observations, actions, returns), the trainer
(command line, restart, report rows) or its worker processes.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter

from fishrl.audit import checks, runs
from fishrl.audit.seeded import SEEDED

CHECKS = {**checks.CHECKS, **runs.CHECKS}
BUDGET = {"returns": 40, "aliasing": 30, "expressibility": 12, "seat_swap": 20, "progress": 40,
          **runs.BUDGET}
SCOPE = {"game": tuple(checks.CHECKS), "trainer": ("config", "resume", "telemetry"),
         "process": ("soak",)}


def run_checks(scale: float = 1.0, seed: int = 0, only=None) -> dict:
    out = {}
    for name, fn in CHECKS.items():
        if only and name not in only:
            continue
        t0 = time.time()
        try:
            r = fn(max(2, int(BUDGET[name] * scale)), seed)
        except Exception as exc:                       # a seeded bug may break a check outright
            r = {"findings": Counter({f"check crashed: {type(exc).__name__}: {exc}"[:160]: 1}),
                 "checked": 0, "games": 0}
        r["seconds"] = round(time.time() - t0, 1)
        out[name] = r
    return out


def new_findings(clean: dict, got: dict) -> dict:
    """Findings `got` has beyond the clean run's: a kind the clean run lacks, or
    over three times as many of one it has (a seeded bug changes which states the
    games reach, so counts of a standing finding move between runs)."""
    base = clean["findings"]
    return {k: v for k, v in got["findings"].items() if k not in base or v > 3 * base[k] + 3}


def matrix(scale: float = 1.0, seed: int = 0, bugs=None, cross: bool = False,
           on_clean=None, on_row=None) -> dict:
    chosen = {b: s for b, s in SEEDED.items() if not bugs or b in bugs}
    needed = None if cross else {c for s in chosen.values() for c in SCOPE[s["scope"]]}
    clean = run_checks(scale, seed, needed)
    if on_clean:
        on_clean(clean)
    rows = {}
    for bug, spec in chosen.items():
        with spec["cm"]():
            got = run_checks(scale, seed, None if cross else SCOPE[spec["scope"]])
        caught = {c: new_findings(clean[c], got[c]) for c in got}
        rows[bug] = {"class": spec["cls"], "origin": spec["origin"], "expect": spec["expect"],
                     "caught_by": {c: f for c, f in caught.items() if f},
                     "games": {c: got[c]["games"] for c in got},
                     "seconds": {c: got[c]["seconds"] for c in got}}
        if on_row:
            on_row(bug, rows[bug])
    return {"clean": clean, "bugs": rows}


def _print_clean(clean: dict) -> None:
    print("Clean code", flush=True)
    for name, r in clean.items():
        n = sum(r["findings"].values())
        print(f"  {name:15s} {r['games']:4d} games  {r['checked']:6d} checked  "
              f"{r['seconds']:6.1f} s  {n} findings")
        for k, v in r["findings"].most_common(12):
            print(f"      {v:5d}  {k}", flush=True)


def _print_row(bug: str, row: dict) -> None:
    by = row["caught_by"]
    verdict = ("caught by " + ", ".join(by)) if by else "MISSED"
    if by and row["expect"] not in by:
        verdict += f" (not by {row['expect']}, the check meant for it)"
    print(f"  {bug:26s} {row['class']:18s} {verdict}")
    for c, f in by.items():
        k, v = max(f.items(), key=lambda kv: kv[1])
        print(f"      {c}: {len(f)} kinds of finding, e.g. {v} x {k}  "
              f"({row['games'][c]} games, {row['seconds'][c]} s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Seeded-bug benchmark for the trainer's checks.")
    ap.add_argument("--scale", type=float, default=1.0, help="multiplier on each check's game budget")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clean", action="store_true", help="run the checks on the clean code only")
    ap.add_argument("--bug", action="append", help="seeded bug to run (repeatable; default all)")
    ap.add_argument("--cross", action="store_true",
                    help="run every check under every bug, not only those of the bug's scope")
    ap.add_argument("--json", help="also write the full result here")
    args = ap.parse_args()

    if args.clean:
        res = {"clean": run_checks(args.scale, args.seed), "bugs": {}}
        _print_clean(res["clean"])
    else:
        def on_clean(clean):
            _print_clean(clean)
            print("\nSeeded bugs", flush=True)

        res = matrix(args.scale, args.seed, args.bug, args.cross, on_clean, _print_row)
        caught = sum(1 for row in res["bugs"].values() if row["caught_by"])
        print(f"\n{caught}/{len(res['bugs'])} seeded bugs caught")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(res, f, indent=1, default=lambda o: dict(o))


if __name__ == "__main__":
    main()
