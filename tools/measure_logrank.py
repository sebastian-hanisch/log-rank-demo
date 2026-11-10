"""Messskript: wie oft verwirft der Log-Rank-Test und der Test der mittleren Lebenszeit (RMST)?

Rechnet jede Zelle (Welt x Container je Gruppe x Fensterende) mit `lrk_algorithm.rejection_study` (RUNS Läufe, Zufalls-Seed SEED_BASE + Lauf) und die Standardzelle
(100 Container je Gruppe, 20 Tage, alle drei Welten) noch einmal mit anderen Zufalls-Seeds als Gegenprobe. Das Ergebnis steht eingefroren in
`tools/messung_logrank.json`; die App liest es (Experiment 2 und 4), `tests/test_claims.py` hält es gegen eine Neurechnung einzelner Zellen.

Aufruf (Test-venv): python -X utf8 tools/measure_logrank.py [--out tools/messung_logrank.json]
Laufzeit: einige Minuten, ein Rechenprozess."""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import lrk_algorithm as A  # noqa: E402
import lrk_constants as C  # noqa: E402
import lrk_scenario as S  # noqa: E402

DEFAULT_OUT = ROOT / "tools" / "messung_logrank.json"


def cell_key(scenario: str, n: int, c: float) -> str:
    return f"{scenario}|{n}|{int(c)}"


def measure(runs: int = C.RUNS, runs_check: int = C.RUNS_CHECK, progress=None) -> dict:
    cells = {}
    for key in C.SCENARIO_ORDER:
        for n in C.N_GRID:
            for c in C.C_GRID:
                cells[cell_key(key, n, c)] = A.rejection_study(key, n, c, runs, C.SEED_BASE)
                if progress:
                    progress(cell_key(key, n, c))
    check = {}
    for key in C.SCENARIO_ORDER:
        check[cell_key(key, C.DEFAULT_N, C.DEFAULT_C)] = A.rejection_study(key, C.DEFAULT_N, C.DEFAULT_C, runs_check, C.SEED_BASE_CHECK)
    truth = {}
    for key in C.SCENARIO_ORDER:
        for c in C.C_GRID:
            taus = A.tau_grid(c)
            pairs = [S.true_rmst_pair(key, tau) for tau in taus]
            truth[f"{key}|{int(c)}"] = {"taus": taus, "area_a": [p[0] for p in pairs], "area_b": [p[1] for p in pairs]}
    return {
        "meta": {
            "beschreibung": "Verwerfensraten (Zählungen) je Welt, Container je Gruppe und Fensterende; Zufalls-Seed der Läufe SEED_BASE + r (SplitMix64).",
            "runs": runs, "runs_check": runs_check, "seed_base": C.SEED_BASE, "seed_base_check": C.SEED_BASE_CHECK,
            "tau_fracs": list(C.TAU_FRACS), "z_crit": C.Z_CRIT, "chi2_crit": C.CHI2_CRIT, "standard_tau": "Fensterende (letztes Element des τ-Rasters)",
        },
        "cells": cells,
        "check": check,
        "truth": truth,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--runs", type=int, default=C.RUNS)
    ap.add_argument("--runs-check", type=int, default=C.RUNS_CHECK)
    args = ap.parse_args()
    t0 = time.time()
    data = measure(args.runs, args.runs_check, progress=lambda k: print("  fertig:", k, flush=True))

    def fix(x):
        if isinstance(x, float):
            return round(x, 6)
        if isinstance(x, dict):
            return {k: fix(v) for k, v in x.items()}
        if isinstance(x, list):
            return [fix(v) for v in x]
        return x

    Path(args.out).write_text(json.dumps(fix(data), ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"geschrieben: {args.out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
