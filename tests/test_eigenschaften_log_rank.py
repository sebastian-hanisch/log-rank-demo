"""Eigenschaftstests (ORACLE-PLAYBOOK §5.2): Beziehungen, die für Log-Rank und mittlere Lebenszeit gelten müssen, ohne dass man das richtige Ergebnis kennt.

Je Eigenschaft 20 bis 50 Zufallsinstanzen mit festem Seed (simulierte Welten, auch mit Gleichständen durch Runden); jede Eigenschaft ist eine Aussage über das Verfahren
mit ihren Voraussetzungen im Docstring."""

import math

import numpy as np
import pytest

import lrk_algorithm as A
import lrk_core as K
import lrk_scenario as S


def _instances(count=24, n=40):
    keys = ("gleich", "proportional", "kreuzung")
    for i in range(count):
        t, e, g = S.simulate(keys[i % 3], n, 20, 700 + i)
        yield np.maximum(np.round(t, 1), 0.1) if i % 2 else t, e, g  # jede zweite Instanz mit Gleichständen


def test_vertauschen_der_gruppen_aendert_chi2_nicht_und_dreht_die_flaechendifferenz():
    """Log-Rank-χ² ist für beide Gruppen dieselbe Statistik; die Differenz der mittleren Lebenszeit wechselt das Vorzeichen, |z| bleibt."""
    for t, e, g in _instances():
        a, b = K.logrank_test(t, e, g), K.logrank_test(t, e, 1 - g)
        assert a["chi2"] == pytest.approx(b["chi2"], rel=1e-10, abs=1e-12)
        r1, r2 = A.rmst_over_taus(t, e, g, [8.0])[0], A.rmst_over_taus(t, e, 1 - g, [8.0])[0]
        assert r1["diff"] == pytest.approx(-r2["diff"], abs=1e-12) and abs(r1["z"]) == pytest.approx(abs(r2["z"]), rel=1e-10)


def test_streng_monotone_umskalierung_der_zeit_aendert_den_log_rank_nicht():
    """Der Log-Rank-Test hängt nur von der Rangfolge der Zeiten ab (streng monoton wachsende Abbildung, Gleichstände bleiben Gleichstände): t → t², t → log(1 + t), t → 3t + 1."""
    for t, e, g in _instances():
        base = K.logrank_test(t, e, g)["chi2"]
        for f in (lambda x: x**2, lambda x: np.log1p(x), lambda x: 3 * x + 1):
            assert K.logrank_test(f(t), e, g)["chi2"] == pytest.approx(base, rel=1e-9, abs=1e-12)


def test_reihenfolge_der_beobachtungen_aendert_nichts():
    rng = np.random.default_rng(31)
    for t, e, g in _instances():
        order = rng.permutation(len(t))
        assert K.logrank_test(t[order], e[order], g[order])["chi2"] == pytest.approx(K.logrank_test(t, e, g)["chi2"], rel=1e-10, abs=1e-12)
        r1, r2 = A.rmst_over_taus(t, e, g, [10.0])[0], A.rmst_over_taus(t[order], e[order], g[order], [10.0])[0]
        assert r1["diff"] == pytest.approx(r2["diff"], abs=1e-12) and r1["se"] == pytest.approx(r2["se"], rel=1e-10)


def test_zeitskala_streckt_flaeche_und_standardfehler_aber_nicht_z():
    """Alle Zeiten und τ mit c > 0 malnehmen: Differenz und Standardfehler wachsen mit c, z und p bleiben (Skaleninvarianz des z-Tests)."""
    for t, e, g in _instances():
        r1 = A.rmst_over_taus(t, e, g, [8.0])[0]
        r2 = A.rmst_over_taus(2.5 * t, e, g, [20.0])[0]
        assert r2["diff"] == pytest.approx(2.5 * r1["diff"], rel=1e-9, abs=1e-12) and r2["se"] == pytest.approx(2.5 * r1["se"], rel=1e-9)
        assert r2["z"] == pytest.approx(r1["z"], rel=1e-9, abs=1e-12)


def test_identische_gruppen_geben_chi2_null_und_flaechendifferenz_null():
    """Beide Gruppen mit denselben Zeiten und denselben Ereignissen: O = E in jeder Zeile (n₁ = n/2, d₁ = d/2)."""
    for t, e, _ in _instances():
        tt, ee = np.concatenate([t, t]), np.concatenate([e, e])
        g = np.r_[np.zeros(len(t), dtype=int), np.ones(len(t), dtype=int)]
        assert K.logrank_test(tt, ee, g)["chi2"] == pytest.approx(0.0, abs=1e-12)
        row = A.rmst_over_taus(tt, ee, g, [10.0])[0]
        assert row["diff"] == pytest.approx(0.0, abs=1e-12)


def test_flaechendifferenz_ist_das_integral_der_differenz_der_schaetzkurven():
    """Differenz der mittleren Lebenszeit = ∫ (Ŝ_B − Ŝ_A) dt über [0, τ], hier als Summe über eine feine Gitterauswertung der beiden Treppen (Mittelpunktsregel, 20 000 Punkte)."""
    for t, e, g in list(_instances())[:8]:
        km0, km1 = A.km_pair(t, e, g)
        tau, m = 12.0, 20000
        xs = (np.arange(m) + 0.5) / m * tau
        diff = sum(K.survival_at(km1, x) - K.survival_at(km0, x) for x in xs[::10]) * 10 * tau / m
        assert A.rmst_over_taus(t, e, g, [tau])[0]["diff"] == pytest.approx(diff, abs=0.03)


def test_schaetzung_naehert_sich_der_wahrheit_bei_mehr_daten():
    """Mittel über 40 feste Stichproben der Kreuzungswelt: der Fehler der geschätzten Differenz bis τ = 20 sinkt von n = 30 auf n = 300 (Wahrheit 8,04 − 5,32)."""
    truth = S.true_rmst_pair("kreuzung", 20.0)
    truth_diff = truth[1] - truth[0]
    errs = {}
    for n in (30, 300):
        vals = []
        for seed in range(40):
            t, e, g = S.simulate("kreuzung", n, 20, 900 + seed)
            vals.append(A.rmst_over_taus(t, e, g, [20.0])[0]["diff"])
        errs[n] = abs(float(np.mean(vals)) - truth_diff), float(np.std(vals))
    assert errs[300][1] < errs[30][1] / 2.5      # die Streuung sinkt mit 1/√n (Faktor 3,2 bei zehnfachem n)
    assert errs[300][0] < 0.15


def test_gleiche_seeds_gleiche_ausgabe():
    r1 = A.rejection_study("proportional", 30, 10, 15, 77)
    r2 = A.rejection_study("proportional", 30, 10, 15, 77)
    assert r1 == r2


def test_zusaetzliche_ereignisse_in_gruppe_b_machen_b_nie_sicherer():
    """Ersetzt man in Gruppe B bei sonst gleichen Zeiten eine Zensierung durch ein Ereignis, kann die Kaplan–Meier-Kurve von B an keiner Stelle steigen (sie fällt weiter oder bleibt)."""
    for t, e, g in _instances():
        idx = np.where((g == 1) & (~e))[0]
        if idx.size == 0:
            continue
        e2 = e.copy()
        e2[idx[0]] = True
        _, km_b = A.km_pair(t, e, g)
        _, km_b2 = A.km_pair(t, e2, g)
        for x in np.linspace(0.5, 20, 40):
            assert K.survival_at(km_b2, x) <= K.survival_at(km_b, x) + 1e-12


def test_log_rank_p_wert_ist_gleichverteilt_unter_gleichen_gruppen_grob():
    """120 Studien mit gleichen Gruppen (n = 40 je Gruppe): der Anteil p < 0,5 liegt zwischen 40 und 60 % (die Näherung ist bei n = 40 grob, aber nicht schief)."""
    ps = [K.logrank_test(*S.simulate("gleich", 40, 20, 3000 + i))["p"] for i in range(120)]
    share = float(np.mean(np.array(ps) < 0.5))
    assert 0.40 <= share <= 0.60
    assert all(0.0 <= p <= 1.0 and math.isfinite(p) for p in ps)
