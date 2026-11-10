"""Claims: jede Zahl der README steht hier gegen die eingefrorene Messung (`tools/messung_logrank.json`) und, für zwei Zellen, gegen eine Neurechnung mit dem Code der Demo.

Aufbau: `_expect(text, wert)` verlangt, dass der Text (README-Schreibweise mit Dezimalkomma) in der README steht UND dass er mit dem berechneten Wert übereinstimmt. So kann
weder die README von der Messung noch die Messung von der README abweichen, ohne dass ein Test fällt. Was nicht hier steht, ist in der README als „Messung dieser README, nicht im Test“ oder als
Vormessung (`out_uz_*.txt` der Planung) gekennzeichnet."""

import json
from pathlib import Path

import numpy as np
import pytest

import lrk_algorithm as A
import lrk_constants as C
import lrk_core as K
import lrk_evaluation as E
import lrk_scenario as S

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
D = E.load_measurement()
CELLS, CHECK, TRUTH = D["cells"], D["check"], D["truth"]
GRID = {key: (n, c) for key in C.SCENARIO_ORDER for n in C.N_GRID for c in C.C_GRID}


def pct(count, runs, digits=1):
    return E.fmt(E.rate(count, runs), digits)


def lr(cell):
    return E.rate(cell["logrank"], cell["runs"])


def rm(cell, i):
    return E.rate(cell["rmst"][i], cell["runs"])


def _expect(text: str, value: str):
    assert text in README, f"{text!r} steht nicht in der README"
    assert text == value, f"README sagt {text!r}, die Messung gibt {value!r}"


def _cell(scenario, n=100, c=20):
    return CELLS[f"{scenario}|{n}|{c}"]


# ------------------------------------------------------------------------------------------------ Messung selbst


def test_messung_hat_36_zellen_mit_1000_laeufen_und_3_gegenprobenzellen_mit_2000():
    assert len(CELLS) == 36 and all(c["runs"] == 1000 and c["seed_base"] == 20000 for c in CELLS.values())
    assert len(CHECK) == 3 and all(c["runs"] == 2000 and c["seed_base"] == 90000 for c in CHECK.values())
    assert D["meta"]["runs"] == C.RUNS == 1000 and D["meta"]["runs_check"] == C.RUNS_CHECK == 2000


def test_messung_ist_gegen_neurechnung_zweier_zellen_stabil():
    """Die eingefrorene Datei gegen eine Neurechnung (kleine Zellen, rund zwei Sekunden): gleiche Zählungen bis auf ±2 Läufe (Gleitkomma am Schwellenwert auf anderer Plattform)."""
    for key, n, c in (("gleich", 30, 10), ("kreuzung", 30, 20)):
        fresh = A.rejection_study(key, n, c, 1000, C.SEED_BASE)
        frozen = CELLS[f"{key}|{n}|{c}"]
        assert abs(fresh["logrank"] - frozen["logrank"]) <= 2 and abs(fresh["best_tau"] - frozen["best_tau"]) <= 2
        assert all(abs(x - y) <= 2 for x, y in zip(fresh["rmst"], frozen["rmst"]))
        assert fresh["warn"] == frozen["warn"] and fresh["taus"] == frozen["taus"]


def test_wahre_flaechen_der_messung_stimmen_mit_der_berechnung_ueberein():
    for key in C.SCENARIO_ORDER:
        for c in C.C_GRID:
            t = TRUTH[f"{key}|{c}"]
            for tau, a, b in zip(t["taus"], t["area_a"], t["area_b"]):
                ta, tb = S.true_rmst_pair(key, tau)
                assert a == pytest.approx(ta, abs=1e-5) and b == pytest.approx(tb, abs=1e-5)


# ------------------------------------------------------------------------------------------------ Zahl → Test (Tabelle der README)


def test_claim_niveau():
    gl = [c for k, c in CELLS.items() if k.startswith("gleich")]
    assert len(gl) == 12
    _expect("**4,8 bis 6,2 %**", f"**{E.fmt(min(lr(c) for c in gl), 1)} bis {E.fmt(max(lr(c) for c in gl), 1)} %**")
    all_rm = [rm(c, i) for c in gl for i in range(6)]
    _expect("**4,6 bis 7,4 %**", f"**{E.fmt(min(all_rm), 1)} bis {E.fmt(max(all_rm), 1)} %**")
    c = _cell("gleich")
    _expect("**5,2 %**", f"**{E.fmt(lr(c), 1)} %**")
    _expect("**4,6 / 5,2 / 5,1 / 6,0 / 5,6 / 5,4 %**", "**" + " / ".join(E.fmt(rm(c, i), 1) for i in range(6)) + " %**")
    _expect("**5,5 %**", f"**{E.fmt(lr(CHECK['gleich|100|20']), 1)} %**")
    assert c["taus"] == [3.0, 5.0, 8.0, 10.0, 15.0, 20.0]
    # das Niveau liegt in jeder Zelle im Band 4 bis 8 % (Fehler rund 0,7 Prozentpunkte): kein Test verwirft bei gleichen Gruppen systematisch mehr
    assert all(4.0 <= lr(c) <= 8.0 for c in gl) and all(4.0 <= x <= 8.0 for x in all_rm)
    # „der größte Wert liegt 2,4 Prozentpunkte über dem Soll“
    assert E.fmt(max(all_rm) - 5.0, 1) == "2,4" and "2,4 Prozentpunkte über dem Soll von 5 %" in README


def test_claim_kreuzung_log_rank():
    c = _cell("kreuzung")
    _expect("**40,9 %**", f"**{E.fmt(lr(c), 1)} %**")
    _expect("Gegenprobe 41,1 %", f"Gegenprobe {E.fmt(lr(CHECK['kreuzung|100|20']), 1)} %")
    _expect("**16,5 / 24,1 / 40,9 / 71,2 %**", "**" + " / ".join(E.fmt(lr(_cell("kreuzung", n)), 1) for n in C.N_GRID) + " %**")
    _expect("59,1 %", E.fmt(100 - lr(c), 1) + " %")
    assert 100 - lr(c) == pytest.approx(59.1, abs=1e-9)


def test_claim_kreuzung_rmst_je_tau():
    c = _cell("kreuzung")
    _expect("**99,8 / 88,1 / 16,8 / 6,0 / 58,5 / 84,2 %**", "**" + " / ".join(E.fmt(rm(c, i), 1) for i in range(6)) + " %**")
    chk = CHECK["kreuzung|100|20"]
    _expect("99,6 / 88,0 / 14,9 / 6,7 / 58,4 / 84,5 %", " / ".join(E.fmt(rm(chk, i), 1) for i in range(6)) + " %")
    _expect("**84,2 %** gegen **40,9 %**", f"**{E.fmt(rm(c, 5), 1)} %** gegen **{E.fmt(lr(c), 1)} %**")
    _expect("6,0 bis 99,8 % je nach τ", f"{E.fmt(min(rm(c, i) for i in range(6)), 1)} bis {E.fmt(max(rm(c, i) for i in range(6)), 1)} % je nach τ")
    _expect("(99,8 % bzw. 84,2 % der Läufe)", f"({E.fmt(rm(c, 0), 1)} % bzw. {E.fmt(rm(c, 5), 1)} % der Läufe)")
    _expect("58,5 % statt 63,5 %", f"{E.fmt(rm(c, 4), 1)} % statt 63,5 %")   # 63,5 % ist die Zahl der Vormessung V15 (out_uz_v12_bis_v15.txt), keine Messung dieser Demo


def test_claim_fenster():
    k10, k40 = _cell("kreuzung", 100, 10), _cell("kreuzung", 100, 40)
    _expect("Fenster 10 Tage Log-Rank **7,4 %**", f"Fenster 10 Tage Log-Rank **{E.fmt(lr(k10), 1)} %**")
    _expect("Standard-τ (10 Tage) **6,4 %**", f"Standard-τ (10 Tage) **{E.fmt(rm(k10, 5), 1)} %**")
    _expect("τ = 1,5 Tage **100,0 %**", f"τ = {E.fmt_time(k10['taus'][0])} Tage **{E.fmt(rm(k10, 0), 1)} %**")
    _expect("Fenster 40 Tage Log-Rank **80,6 %**", f"Fenster 40 Tage Log-Rank **{E.fmt(lr(k40), 1)} %**")
    _expect("Standard-τ (40 Tage) **98,4 %**", f"Standard-τ (40 Tage) **{E.fmt(rm(k40, 5), 1)} %**")
    _expect("τ = 10 Tage **6,2 %**", f"τ = {E.fmt_time(k40['taus'][1])} Tage **{E.fmt(rm(k40, 1), 1)} %**")
    assert "(7,4 %)" in README and "(6,4 %)" in README and "100 %." in README


def test_claim_kreuzung_zellen():
    diffs = {k: rm(c, 5) - lr(c) for k, c in CELLS.items() if k.startswith("kreuzung")}
    assert len(diffs) == 12
    big = [k for k, v in diffs.items() if v >= 17.8 - 1e-9]
    c10 = [k for k, v in diffs.items() if k.endswith("|10")]
    assert len(big) == 7 and len(c10) == 4 and all(-2.5 - 1e-9 <= diffs[k] <= 0.9 + 1e-9 for k in c10)
    assert min(diffs[k] for k in big) == pytest.approx(17.8, abs=1e-9)
    rest = [k for k in diffs if k not in big and k not in c10]
    assert rest == ["kreuzung|200|40"] and E.fmt(diffs[rest[0]], 1) == "2,9" and rest[0] and CELLS[rest[0]]["logrank"] / 1000 > 0.95 and rm(CELLS[rest[0]], 5) > 99.0
    assert min(diffs[k] for k in c10) == pytest.approx(-2.5, abs=1e-9) and max(diffs[k] for k in c10) == pytest.approx(0.9, abs=1e-9)
    for text in ("in **sieben** mindestens 17,8 Prozentpunkte", "in **vier** (alle mit Fenster 10 Tage) höchstens 0,9 Punkte darüber und höchstens 2,5 darunter", "in **einer** (200 Container, Fenster 40 Tage, beide nahe 100 %) 2,9 darüber"):
        assert text in README


def test_claim_proportional():
    c = _cell("proportional")
    _expect("Log-Rank **95,6 %**", f"Log-Rank **{E.fmt(lr(c), 1)} %**")
    _expect("**57,3 / 83,6 / 93,7 / 95,4 / 95,6 / 93,7 %**", "**" + " / ".join(E.fmt(rm(c, i), 1) for i in range(6)) + " %**")
    over = [max(rm(cell, i) for i in range(6)) - lr(cell) for k, cell in CELLS.items() if k.startswith("proportional")]
    assert len(over) == 12
    _expect("**2,2 Prozentpunkte**", f"**{E.fmt(max(over), 1)} Prozentpunkte**")
    assert "2,2 Prozentpunkte" in README


def test_claim_beste_tau_wahl():
    c = _cell("gleich")
    _expect("**13,2 %** statt 5 %", f"**{pct(c['best_tau'], c['runs'])} %** statt 5 %")
    _expect("(Gegenprobe 12,8 %)", f"(Gegenprobe {pct(CHECK['gleich|100|20']['best_tau'], 2000)} %)")
    best = [E.rate(cell["best_tau"], cell["runs"]) for k, cell in CELLS.items() if k.startswith("gleich")]
    _expect("**9,3 bis 17,4 %**", f"**{E.fmt(min(best), 1)} bis {E.fmt(max(best), 1)} %**")
    k = _cell("kreuzung")
    _expect("**100,0 %**", f"**{pct(k['best_tau'], k['runs'])} %**")
    # das beste τ verwirft mindestens so oft wie jedes einzelne τ, in jeder Zelle
    assert all(cell["best_tau"] >= max(cell["rmst"]) for cell in CELLS.values())


def test_claim_tau_hinter_beobachtung():
    assert all(cell["warn"][-1] == cell["runs"] for cell in CELLS.values()) and all(cell["warn"][-1] == cell["runs"] for cell in CHECK.values())
    k = _cell("kreuzung")
    _expect("**95,7 %**", f"**{pct(k['warn'][4], k['runs'])} %**")
    assert k["taus"][4] == 15.0
    assert "36 Zellen" in README and "drei Gegenprobenzellen" in README


def test_claim_fortschreibung():
    k, p = _cell("kreuzung"), _cell("proportional")
    ta, tb = S.true_rmst_pair("kreuzung", 20.0)
    pa, pb = S.true_rmst_pair("proportional", 20.0)
    # die Zusätze „(± 0,03)“ und „(± 0,02)“ sind Standardfehler des Mittels aus einer Prüfrechnung (nicht in der Messdatei)
    _expect("**2,70 Tage** (± 0,03) gegen wahre **2,72**", f"**{E.fmt(k['diff_standard_mean'], 2)} Tage** (± 0,03) gegen wahre **{E.fmt(tb - ta, 2)}**")
    _expect("**−1,77** (± 0,02) gegen **−1,75**", f"**{E.fmt(p['diff_standard_mean'], 2)}** (± 0,02) gegen **{E.fmt(pb - pa, 2)}**")
    # „Abstand 0,02 Tage in beiden Welten“ (README, Ehrliche Grenzen)
    assert E.fmt(abs(k["diff_standard_mean"] - (tb - ta)), 2) == "0,02" and E.fmt(abs(p["diff_standard_mean"] - (pb - pa)), 2) == "0,02"
    assert "liegt der Abstand der mittleren geschätzten Differenz bis τ = 20 Tage zur wahren bei 0,02 Tage" in README


def test_claim_wahre_differenz_je_tau():
    t = TRUTH["kreuzung|20"]
    diffs = [b - a for a, b in zip(t["area_a"], t["area_b"])]
    text = " / ".join(("+" if d > 0 else "") + E.fmt(d, 2) for d in diffs)
    _expect("**−0,57 / −0,76 / −0,37 / +0,16 / +1,57 / +2,72**", f"**{text}**")
    assert t["taus"] == [3.0, 5.0, 8.0, 10.0, 15.0, 20.0]
    assert "bei τ = 3 Tage −0,57, bei τ = 20 Tage +2,72 Tage" in README
    # das Vorzeichen wechselt zwischen τ = 8 und τ = 10 (wahre Nullstelle der Differenz)
    assert diffs[2] < 0 < diffs[3]


def test_claim_welt_parameter_und_wahre_flaechen():
    a, b = S.true_rmst_pair("kreuzung", 20.0)
    _expect("5,32 Tage (A) gegen 8,04 Tage (B)", f"{E.fmt(a, 2)} Tage (A) gegen {E.fmt(b, 2)} Tage (B)")
    a, b = S.true_rmst_pair("proportional", 20.0)
    _expect("proportional 5,41 gegen 3,66 Tage", f"proportional {E.fmt(a, 2)} gegen {E.fmt(b, 2)} Tage")
    s = S.scenario("kreuzung")
    medians = [S.true_median(s.shape_a, s.scale_a), S.true_median(s.shape_b, s.scale_b)]
    assert all(E.fmt(m, 1) == "5,0" for m in medians) and "rund 5,0 Tage" in README
    f = lambda t: S.weibull_survival(t, s.shape_a, s.scale_a) - S.weibull_survival(t, s.shape_b, s.scale_b)  # noqa: E731
    lo, hi = 1.0, 10.0
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
    assert E.fmt(lo, 1) == "5,0" and "kreuzen sich bei Tag 5,0" in README
    assert S.scenario("proportional").scale_b == pytest.approx(6.0 / 1.8 ** (1 / 1.5), abs=1e-12)


def test_claim_handbeispiel():
    t, e, g = [1, 3, 5, 2, 4, 6], [1] * 6, [0, 0, 0, 1, 1, 1]
    tab = A.logrank_table(t, e, g, focus=0)
    assert (tab["O"], str(tab["E"]), str(tab["V"]), str(tab["chi2"])) == (3, "67/30", "1091/900", "529/1091")
    _expect("χ² = **529/1091 = 0,485**", f"χ² = **529/1091 = {E.fmt(float(tab['chi2']), 3)}**")
    _expect("p der Näherung **0,486**", f"p der Näherung **{E.fmt(tab['p'], 3)}**")
    assert A.permutation_pvalue_exact(t, e, g)[0] == pytest.approx(0.6, abs=1e-12) and "exakter Permutations-p-Wert **0,6** (12 von 20 Umordnungen)" in README
    assert "Beobachtet **3**, erwartet **67/30**, Varianz **1091/900**" in README


def test_claim_voreinstellung():
    a = E.analyse(E.Settings())
    row = E.rmst_at(a, 20.0)
    gap = A.curve_gap(a.km0, a.km1, 20.0)
    _expect("χ² = **1,45**", f"χ² = **{E.fmt(a.logrank['chi2'], 2)}**")
    _expect("p = **0,228**", f"p = **{E.fmt(a.logrank['p'], 3)}**")
    _expect("B minus A **2,92 Tage**", f"B minus A **{E.fmt(row['diff'], 2)} Tage**")
    half = C.Z_CRIT * row["se"]
    _expect("95-%-Band 1,04 bis 4,80", f"95-%-Band {E.fmt(row['diff'] - half, 2)} bis {E.fmt(row['diff'] + half, 2)}")
    _expect("p = **0,002**", f"p = **{E.fmt(row['p'], 3)}**")
    _expect("bei Tag **5,1**", f"bei Tag **{E.fmt(gap['t_cross'], 1)}**")
    _expect("Fläche davor **−0,84**, danach **+3,76** Tage", f"Fläche davor **{E.fmt(gap['area_before'], 2)}**, danach **+{E.fmt(gap['area_after'], 2)}** Tage")
    assert a.settings.seed == 15 and a.settings.scenario == "kreuzung"
    # in diesem Seed findet der Log-Rank-Test nichts und der Test der mittleren Lebenszeit etwas
    assert a.logrank["p"] >= 0.05 > row["p"]


def test_claim_seed_15_ist_nicht_der_erste_passende():
    """README: „nicht der erste passende“. Seeds 1 bis 14 der Standardzelle: mindestens einer davon hat dasselbe Muster (Log-Rank p ≥ 0,05, RMST p < 0,05 bei τ = 20 Tagen)."""
    earlier = []
    for seed in range(1, 15):
        a = E.analyse(E.Settings(seed=seed))
        earlier.append(a.logrank["p"] >= 0.05 > E.rmst_at(a, 20.0)["p"])
    assert any(earlier)


def test_claim_vormessung_zahlen_stehen_in_der_planung_nicht_hier():
    """Die Zahlen der Vormessung (46,0 %, 42,5 %, 63,5 %, 62,5 %, 16,0 %, 6,0 bis 8,0 %) sind Vergleichszahlen: Quelle `out_uz_*.txt` der Planung, Messung dieser README nicht im Test."""
    for text in ("46,0 %", "42,5 %", "63,5 %", "62,5 %", "16,0 %", "6,0 bis 8,0 %", "out_uz_v1_bis_v8.txt", "out_uz_v12_bis_v15.txt"):
        assert text in README
    src = ROOT.parent / "ueberlebenszeit-planung" / "vormessung"
    if src.exists():
        text = (src / "out_uz_v1_bis_v8.txt").read_text(encoding="utf-8") + (src / "out_uz_v12_bis_v15.txt").read_text(encoding="utf-8") + (src / "out_uz_v16_bis_v19.txt").read_text(encoding="utf-8")
        for number in ("46.0", "42.5", "63.5", "62.5", "16.0"):
            assert number in text


def test_readme_testzahl_stimmt_mit_der_suite_ueberein():
    import subprocess
    import sys

    out = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", str(ROOT / "tests")], capture_output=True, text=True, cwd=ROOT, check=False).stdout
    last = [ln for ln in out.splitlines() if "tests collected" in ln or " test collected" in ln]
    count = int(last[-1].split()[0])
    assert f"die Suite hat {count} Tests" in README


def test_level_aller_claims_ist_binomial_plausibel():
    """Fehlerangabe der README: Standardfehler einer Rate bei 5 % und 1000 Läufen rund 0,7, bei 50 % rund 1,6 Prozentpunkte."""
    assert E.fmt(E.rate_se(50, 1000), 1) == "0,7" and E.fmt(E.rate_se(500, 1000), 1) == "1,6"
    assert "rund 0,7 Prozentpunkte bei 5 % und rund 1,6 bei 50 %" in README
    assert "Fehler rund 3,5 Prozentpunkte" in README and E.fmt(E.rate_se(92, 200), 1) == "3,5"   # 46,0 % bei 200 Läufen
    assert "Fehler rund 2,6 Prozentpunkte" in README and E.fmt(E.rate_se(32, 200), 1) == "2,6"   # 16,0 % bei 200 Läufen
    assert np.isfinite(K.chi2_sf_1df(C.CHI2_CRIT)) and K.chi2_sf_1df(C.CHI2_CRIT) == pytest.approx(0.05, abs=1e-6)


def test_claim_vorzeichen_der_differenz_wechselt_mit_tau():
    """README (3): In der Standardzelle der Kreuzungswelt hat die geschätzte Differenz bei τ = 3 Tagen in fast jedem verwerfenden Lauf ein negatives, bei τ = 20 Tagen ein positives Vorzeichen (150 Läufe, Seeds ab 20000)."""
    signs_3, signs_20 = [], []
    for r in range(150):
        t, e, g = S.simulate("kreuzung", 100, 20, C.SEED_BASE + r)
        r3, r20 = A.rmst_over_taus(t, e, g, [3.0, 20.0])
        if r3["status"] == "ok" and abs(r3["z"]) > C.Z_CRIT:
            signs_3.append(r3["diff"] < 0)
        if r20["status"] == "ok" and abs(r20["z"]) > C.Z_CRIT:
            signs_20.append(r20["diff"] > 0)
    assert len(signs_3) >= 140 and len(signs_20) >= 110
    assert all(signs_3) and all(signs_20)
