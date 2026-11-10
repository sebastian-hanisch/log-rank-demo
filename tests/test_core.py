"""Tests der kopierten Kernbibliothek `lrk_core.py` (Kopie aus ueberlebenszeit-planung/kern/uz_core.py, Stand 2026-11-10).

Übernommen sind die Tests der Vorlage, die zu den kopierten Funktionen gehören (Handbeispiele mit Brüchen, Randfälle, Eingabeprüfung, SplitMix64);
dazu Tests der Zufallsverteilungen und der Greenwood-Terme, die dieses Stück braucht. Die Tests der nicht kopierten Teile (Weibull, Cox, Aalen–Johansen) fehlen hier."""
import math
import os
import sys
from fractions import Fraction as F

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import lrk_core as U  # noqa: E402

SIX_T = [2, 3, 4, 5, 5, 8]
SIX_E = [1, 0, 1, 1, 0, 1]

def test_km_handbeispiel_sechs_container():
    km = U.kaplan_meier(SIX_T, SIX_E)
    assert km["t"].tolist() == [2, 4, 5, 8]
    assert km["n"].tolist() == [6, 4, 3, 1]
    for got, want in zip(km["s"], [F(5, 6), F(5, 8), F(5, 12), F(0)]):
        assert got == pytest.approx(float(want), abs=1e-15)
    assert U.quantile(km, 0.5) == 5.0
    assert U.restricted_mean(km, 8.0) == pytest.approx(133 / 24, abs=1e-12)
    # Greenwood-Varianz bei t = 5: S² Σ d/(n(n−d)) = 85/1728
    i = 2
    assert km["s"][i] ** 2 * km["gw"][i] == pytest.approx(85 / 1728, abs=1e-12)


def test_km_verzoegerter_eintritt():
    rows = [(0, 2, 1), (1, 3, 1), (3, 5, 1), (0, 6, 0), (4, 7, 1)]
    en, t, e = zip(*rows)
    km = U.kaplan_meier(t, e, en)
    assert km["n"].tolist() == [3, 2, 3, 1]
    for got, want in zip(km["s"], [F(2, 3), F(1, 3), F(2, 9), F(0)]):
        assert got == pytest.approx(float(want), abs=1e-15)
    naiv = U.kaplan_meier(t, e)
    for got, want in zip(naiv["s"], [F(4, 5), F(3, 5), F(2, 5), F(0)]):
        assert got == pytest.approx(float(want), abs=1e-15)


def test_km_ohne_zensierung_ist_eins_minus_verteilungsfunktion():
    rng = U.SplitMix64(1)
    t = np.round(rng.exponential(50) * 3 + 0.5, 1)  # mit Gleichständen
    km = U.kaplan_meier(t, np.ones(50, bool))
    for x in (0.5, 1.0, 2.0, 4.0, 8.0):
        assert U.survival_at(km, x) == pytest.approx(float(np.mean(t > x)), abs=1e-12)


def test_km_alle_zensiert():
    km = U.kaplan_meier([1, 2, 3], [0, 0, 0])
    assert km["t"].size == 0 and math.isnan(U.quantile(km, 0.5)) and U.survival_at(km, 5.0) == 1.0


def test_quantil_nicht_schaetzbar_wenn_kurve_nicht_faellt():
    km = U.kaplan_meier([1, 2, 5, 6, 7, 8], [1, 0, 0, 0, 0, 0])
    assert math.isnan(U.quantile(km, 0.5))


def test_eingabepruefung():
    with pytest.raises(U.SurvivalError):
        U.kaplan_meier([3, 3, 5], [1, 1, 1], [3, 3, 0])  # Eintritt = Zeit
    with pytest.raises(U.SurvivalError):
        U.kaplan_meier([0, 1], [1, 1])  # Zeit 0
    with pytest.raises(U.SurvivalError):
        U.kaplan_meier([1, 2], [1, 2])  # Ereignis 2
    with pytest.raises(U.SurvivalError):
        U.kaplan_meier([1, 2], [1])  # Länge
    with pytest.raises(U.SurvivalError):
        U.kaplan_meier([], [])


def test_logrank_handbeispiel_drei_gegen_drei():
    t = [1, 2, 3, 4, 5, 6]
    g = [0, 1, 0, 1, 0, 1]  # A = 1, 3, 5 ist Gruppe 0; Rechnung für Gruppe 1: beobachtet 3, erwartet 3 − 67/30... siehe unten
    r = U.logrank_test(t, [1] * 6, g)
    # Für Gruppe 0 (A) wurde von Hand gerechnet: O = 3, E = 67/30, V = 1091/900; die Statistik ist für beide Gruppen dieselbe
    assert r["chi2"] == pytest.approx(529 / 1091, abs=1e-12)
    assert r["variance"] == pytest.approx(1091 / 900, abs=1e-12)
    assert r["p"] == pytest.approx(math.erfc(math.sqrt(529 / 1091 / 2)), abs=1e-12)
    assert abs(r["observed"] - r["expected"]) == pytest.approx(23 / 30, abs=1e-12)


def test_logrank_gleiche_gruppen_und_symmetrie():
    t = [1, 2, 3, 4, 5, 6]
    r1 = U.logrank_test(t, [1] * 6, [0, 1, 0, 1, 0, 1])
    r2 = U.logrank_test(t, [1] * 6, [1, 0, 1, 0, 1, 0])
    assert r1["chi2"] == pytest.approx(r2["chi2"])
    r0 = U.logrank_test([1, 1, 2, 2], [1, 1, 1, 1], [0, 1, 0, 1])
    assert r0["chi2"] == pytest.approx(0.0, abs=1e-15)


def test_logrank_varianz_null():
    r = U.logrank_test([2, 2], [1, 1], [0, 0])
    assert r["status"] == "varianz_null" and r["chi2"] == 0.0


def test_rmst_test_status_varianz_null_ohne_schutzterm():
    r = U.rmst_difference_test([2, 5], [1, 1], [0, 1], 4.0)
    # Gruppe 0: Zeit 2 → Fläche bis 4 gleich 2; Gruppe 1: Zeit 5 → Fläche bis 4 gleich 4; Differenz +2, Standardfehler 0
    assert r["status"] == "varianz_null" and math.isnan(r["z"]) and r["diff"] == pytest.approx(2.0, abs=1e-12) and r["se"] == 0.0
    r2 = U.rmst_difference_test([1, 2, 3, 4, 5, 6, 7, 8], [1] * 8, [0, 1, 0, 1, 0, 1, 0, 1], 5.0)
    assert r2["status"] == "ok" and r2["se"] > 0 and r2["warnung"] == ""
    r3 = U.rmst_difference_test([1, 2, 3, 4, 5, 6, 7, 8], [1, 1, 1, 0, 1, 1, 1, 1], [0, 1, 0, 1, 0, 1, 0, 1], 20.0)
    assert r3["warnung"] == "tau_ueber_beobachtung"


def test_rmst_differenz_ist_flaeche_zwischen_den_kurven():
    t0, e0 = [2, 4, 6], [1, 1, 1]
    t1, e1 = [3, 5, 7], [1, 1, 1]
    r = U.rmst_difference_test(t0 + t1, e0 + e1, [0] * 3 + [1] * 3, 6.0)
    a0 = U.restricted_mean(U.kaplan_meier(t0, e0), 6.0)
    a1 = U.restricted_mean(U.kaplan_meier(t1, e1), 6.0)
    assert r["diff"] == pytest.approx(a1 - a0, abs=1e-12)


def test_splitmix_referenzwert_und_determinismus():
    # erster Ausgabewert von SplitMix64 bei Seed 0 (Referenz: Vigna, splitmix64.c)
    assert int(U.SplitMix64(0).u64(1)[0]) == 0xE220A8397B1DCDAF
    a, b = U.SplitMix64(5), U.SplitMix64(5)
    assert np.array_equal(a.uniform(10), b.uniform(10))
    u = U.SplitMix64(9).uniform(50000)
    assert 0.0 <= u.min() and u.max() < 1.0 and abs(u.mean() - 0.5) < 0.01
    x = U.SplitMix64(9).exponential(50000)
    assert abs(x.mean() - 1.0) < 0.03
    z = U.SplitMix64(9).normal(50000)
    assert abs(z.mean()) < 0.02 and abs(z.std() - 1.0) < 0.02


def test_km_zensierung_hinter_letztem_ereignis_aendert_die_kurve_nur_ueber_die_risikomenge():
    """Zensierte nach dem letzten Ereignis bleiben im Risiko: bei n = 5 fällt die Kurve beim ersten Ereignis auf 1 − 1/5, dann 4/5 · (1 − 1/4), dann 3/5 · (1 − 1/3)."""
    b = U.kaplan_meier([2, 4, 6, 9, 11], [1, 1, 1, 0, 0])
    assert np.allclose(b["s"][:3], [1 - 1 / 5, (1 - 1 / 5) * (1 - 1 / 4), (1 - 1 / 5) * (1 - 1 / 4) * (1 - 1 / 3)], atol=1e-15)


def test_greenwood_summe_handbeispiel_und_status_bei_n_gleich_d():
    km = U.kaplan_meier(SIX_T, SIX_E)
    # Terme d/(n(n−d)) bei t = 2, 4, 5: 1/(6·5), 1/(4·3), 1/(3·2); bei t = 8 ist n = d, der Term fehlt
    assert km["gw"].tolist() == pytest.approx([1 / 30, 1 / 30 + 1 / 12, 1 / 30 + 1 / 12 + 1 / 6, 1 / 30 + 1 / 12 + 1 / 6], abs=1e-15)


def test_zufallsverteilungen_erwartungswerte_und_determinismus():
    rng = U.SplitMix64(21)
    w = rng.weibull(40000, 2.0, 6.0)
    assert w.mean() == pytest.approx(6.0 * math.gamma(1.5), rel=0.02)            # Weibull: λ·Γ(1 + 1/k)
    assert float(np.median(w)) == pytest.approx(6.0 * math.log(2) ** 0.5, rel=0.02)
    ln = U.SplitMix64(22).lognormal(40000, 4.0, 0.9)
    assert float(np.median(ln)) == pytest.approx(4.0, rel=0.03)
    assert np.array_equal(U.SplitMix64(5).weibull(10, 1.5, 6.0), U.SplitMix64(5).weibull(10, 1.5, 6.0))


def test_chi2_p_wert_stimmt_mit_der_erfc_darstellung():
    assert U.chi2_sf_1df(3.841459) == pytest.approx(0.05, abs=1e-6)
    assert U.chi2_sf_1df(0.0) == 1.0 and U.chi2_sf_1df(-1.0) == 1.0
