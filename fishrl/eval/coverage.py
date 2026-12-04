"""Sample-coverage audit of stats.json: did the recorded metrics see every game played?

Every report row is a window aggregate over ALL iterations since the previous row, so
the rows must tile the iteration axis with no gaps (each row's ``it - iters`` equals
the previous row's ``it``) and their ``games`` must add up to the trainer's cumulative
``games_done``. Per-metric sample counts (``play_n``, ``past_n``, ``critic_calib_n``,
``wr_train`` ...) are summed so the effective n behind each curve is visible, and the
eval harvest is reconciled: every harvested pool game is either consumed by an eval
(``anchor_n.train``), recorded as skipped (``harvest_skipped``), or still pending.

    python -m fishrl.eval.coverage --ckpt-dir checkpoints [--strict]

`--strict` exits 1 on any gap or games mismatch (CI / post-run check).
"""
from __future__ import annotations

import argparse
import sys

from fishrl.train import stats as stats_io

# report-row sample counts summed over the run: (label, key, what one unit is)
N_KEYS = (("games", "games", "games"),
          ("transitions", "transitions", "decisions"),
          ("critic calib", "critic_calib_n", "decisions"),
          ("critic jump", "critic_jump_n", "mana-payment pairs"),
          ("play_wr_train", "play_n", "decided mirror games"),
          ("past_wr", "past_n", "decided games vs past selves"),
          ("choose_first", "choose_n", "PLAY_ORDER decisions"),
          ("gns probe", "gns_n", "iterations"))


def audit(stats: dict) -> dict:
    """Pure function over a stats dict; see module docstring for the invariants."""
    rows = sorted((r for r in stats.get("reports", []) if r.get("it") is not None),
                  key=lambda r: int(r["it"]))
    out: dict = {"reports": len(rows), "gaps": [], "overlaps": [], "no_iters": 0}
    prev = None
    for r in rows:
        it, iters = int(r["it"]), r.get("iters")
        if iters is None:
            out["no_iters"] += 1
            prev = it
            continue
        start = it - int(iters)
        if prev is not None:
            if start > prev:
                out["gaps"].append((prev, start))
            elif start < prev:
                out["overlaps"].append((start, prev))
        prev = it
    first_start = (int(rows[0]["it"]) - int(rows[0].get("iters") or 0)) if rows else 0
    last_it = int(rows[-1]["it"]) if rows else 0
    gap_iters = sum(b - a for a, b in out["gaps"])
    out.update(first_it=first_start, last_it=last_it, gap_iters=gap_iters,
               covered_iters=sum(int(r.get("iters") or 0) for r in rows))

    # games_done reconciliation over the rows that carry the cumulative counter
    gd = [r for r in rows if r.get("games_done") is not None and r.get("games") is not None]
    if gd:
        base = int(gd[0]["games_done"]) - int(gd[0]["games"])
        summed = sum(int(r["games"]) for r in rows
                     if int(r["it"]) >= int(gd[0]["it"]) and r.get("games") is not None)
        out["games_done"] = int(gd[-1]["games_done"]) - base
        out["games_summed"] = summed
    out["n"] = {label: sum(int(r.get(k) or 0) for r in rows) for label, k, _u in N_KEYS}

    # harvest reconciliation: report wr_train vs eval consumption
    evals = stats.get("evals", [])
    hwm = max((int(e["harvest_from"]) for e in evals if e.get("harvest_from") is not None),
              default=-1)
    produced, consumed, skipped, pending = {}, {}, {}, {}
    for r in rows:
        for k, (_w, n) in (r.get("wr_train") or {}).items():
            produced[k] = produced.get(k, 0) + int(n)
            if int(r["it"]) > hwm:
                pending[k] = pending.get(k, 0) + int(n)
    for e in evals:
        for k, an in (e.get("anchor_n") or {}).items():
            consumed[k] = consumed.get(k, 0) + int(an.get("train") or 0)
        for k, (_w, n) in (e.get("harvest_skipped") or {}).items():
            skipped[k] = skipped.get(k, 0) + int(n)
    out["harvest"] = {k: {"produced": produced.get(k, 0), "consumed": consumed.get(k, 0),
                          "skipped": skipped.get(k, 0), "pending": pending.get(k, 0)}
                      for k in sorted(set(produced) | set(consumed))}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit stats.json sample coverage.")
    ap.add_argument("--ckpt-dir", default="checkpoints")
    ap.add_argument("--strict", action="store_true",
                    help="exit 1 on an iteration gap or a games_done mismatch")
    args = ap.parse_args()
    a = audit(stats_io.load(args.ckpt_dir))
    span = a["last_it"] - a["first_it"]
    print(f"reports={a['reports']} it {a['first_it']}..{a['last_it']} "
          f"covered={a['covered_iters']}/{span} gap_iters={a['gap_iters']} "
          f"({len(a['gaps'])} gaps, {len(a['overlaps'])} overlaps, "
          f"{a['no_iters']} rows without iters)")
    for g in a["gaps"][:20]:
        print(f"  gap: it {g[0]}..{g[1]} ({g[1] - g[0]} iterations never reported)")
    if "games_done" in a:
        ok = "ok" if a["games_done"] == a["games_summed"] else "MISMATCH"
        print(f"games: summed over reports={a['games_summed']} "
              f"vs games_done delta={a['games_done']} [{ok}]")
    print("samples behind each report metric (run totals):")
    for label, _k, unit in N_KEYS:
        print(f"  {label:<14} {a['n'][label]:>14,} {unit}")
    if a["harvest"]:
        print("harvest (pool games vs scripted anchors): produced = consumed + skipped + "
              "pending (+ rows before eval harvest existed)")
        for k, h in a["harvest"].items():
            print(f"  {k:<12} produced={h['produced']:>10,} consumed={h['consumed']:>10,} "
                  f"skipped={h['skipped']:>8,} pending={h['pending']:>8,}")
    bad = a["gap_iters"] > 0 or a.get("games_done", 0) != a.get("games_summed", 0)
    if args.strict and bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
