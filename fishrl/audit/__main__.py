"""Run every check on the clean code and under each seeded bug.

python -m fishrl.audit                 the matrix: which check catches which bug
python -m fishrl.audit --clean         the checks on the clean code only
python -m fishrl.audit --scale 0.5     half the game budget per check

A check catches a seeded bug when it reports a finding the clean run does not, or
more of one. The clean run's own findings are printed first: they are the open
limits of the code as it stands.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter

from fishrl.audit.checks import CHECKS
from fishrl.audit.seeded import SEEDED

BUDGET = {"returns": 40, "aliasing": 30, "expressibility": 12, "seat_swap": 20, "progress": 40}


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


def matrix(scale: float = 1.0, seed: int = 0, bugs=None) -> dict:
    clean = run_checks(scale, seed)
    rows = {}
    for bug, spec in SEEDED.items():
        if bugs and bug not in bugs:
            continue
        with spec["cm"]():
            got = run_checks(scale, seed)
        caught = {c: new_findings(clean[c], got[c]) for c in got}
        rows[bug] = {"class": spec["cls"], "origin": spec["origin"], "expect": spec["expect"],
                     "caught_by": {c: f for c, f in caught.items() if f},
                     "games": {c: got[c]["games"] for c in got},
                     "seconds": {c: got[c]["seconds"] for c in got}}
    return {"clean": clean, "bugs": rows}


def _print_clean(clean: dict) -> None:
    print("Clean code")
    for name, r in clean.items():
        n = sum(r["findings"].values())
        print(f"  {name:15s} {r['games']:4d} games  {r['checked']:6d} checked  "
              f"{r['seconds']:6.1f} s  {n} findings")
        for k, v in r["findings"].most_common(12):
            print(f"      {v:5d}  {k}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Seeded-bug benchmark for the trainer's checks.")
    ap.add_argument("--scale", type=float, default=1.0, help="multiplier on each check's game budget")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clean", action="store_true", help="run the checks on the clean code only")
    ap.add_argument("--bug", action="append", help="seeded bug to run (repeatable; default all)")
    ap.add_argument("--json", help="also write the full result here")
    args = ap.parse_args()

    if args.clean:
        res = {"clean": run_checks(args.scale, args.seed), "bugs": {}}
        _print_clean(res["clean"])
    else:
        res = matrix(args.scale, args.seed, args.bug)
        _print_clean(res["clean"])
        print("\nSeeded bugs")
        missed = 0
        for bug, row in res["bugs"].items():
            by = row["caught_by"]
            hit = row["expect"] in by
            missed += not by
            verdict = ("caught by " + ", ".join(by)) if by else "MISSED"
            if by and not hit:
                verdict += f" (not by {row['expect']}, the check meant for it)"
            print(f"  {bug:26s} {row['class']:18s} {verdict}")
            for c, f in by.items():
                k, v = max(f.items(), key=lambda kv: kv[1])
                print(f"      {c}: {len(f)} kinds of finding, e.g. {v} x {k}  "
                      f"({row['games'][c]} games, {row['seconds'][c]} s)")
        print(f"\n{len(res['bugs']) - missed}/{len(res['bugs'])} seeded bugs caught")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(res, f, indent=1, default=lambda o: dict(o))


if __name__ == "__main__":
    main()
