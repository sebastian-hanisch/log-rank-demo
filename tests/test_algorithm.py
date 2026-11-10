"""Einheiten von `lrk_algorithm.py` an Handbeispielen (DEMO-PLAYBOOK §1b): Log-Rank-Tabelle in Brüchen, Permutationstest, Test der mittleren Lebenszeit über mehrere τ,
Fläche zwischen den Kurven, Eingabe von Hand, τ-Raster, „bestes τ“."""

import math
from fractions import Fraction as F

import numpy as np
import pytest

import lrk_algorithm as A
import lrk_core as K
import lrk_scenario as S
from lrk_core import SurvivalError

# ------------------------------------------------------------------------------------------------ Log-Rank-Tabelle (Handbeispiel des Plans)


def test_logrank_tabelle_handbeispiel_zeile_fuer_zeile(hand):
    t, e, g = hand
    tab = A.logrank_table(t, e, g, focus=0)
    assert [r["t"] for r in tab["rows"]] == [1, 2, 3, 4, 5, 6]
    assert [r["n"] for r in tab["rows"]] == [6, 5, 4, 3, 2, 1]
    assert [r["n1"] for r in tab["rows"]] == [3, 2, 2, 1, 1, 0]
    assert [r["d1"] for r in tab["rows"]] == [1, 0, 1, 0, 1, 0]
    assert [r["E"] for r in tab["rows"]] == [F(1, 2), F(2, 5), F(1, 2), F(1, 3), F(1, 2), F(0)]
    assert [r["V"] for r in tab["rows"]] == [F(1, 4), F(6, 25), F(1, 4), F(2, 9), F(1, 4), F(0)]
    assert tab["O"] == 3 and tab["E"] == F(67, 30) and tab["V"] == F(1091, 900)
    assert tab["chi2"] == F(529, 1091) and tab["status"] == "ok"
    assert tab["p"] == pytest.approx(math.erfc(math.sqrt(529 / 1091 / 2)), abs=1e-15)


def test_logrank_tabelle_stimmt_mit_dem_float_kern_ueberein(hand):
    t, e, g = hand
    tab = A.logrank_table(t, e, g, focus=0)
    core = K.logrank_test(t, e, g)
    assert float(tab["chi2"]) == pytest.approx(core["chi2"], abs=1e-12)
    assert float(tab["V"]) == pytest.approx(core["variance"], abs=1e-12)
    assert float(tab["O"] - tab["E"]) == pytest.approx(-(core["observed"] - core["expected"]), abs=1e-12)  # Kern: Gruppe 1 betrachtet, hier Gruppe 0


def test_logrank_tabelle_gruppe_b_hat_entgegengesetzte_beitraege(hand):
    t, e, g = hand
    a = A.logrank_table(t, e, g, focus=0)
    b = A.logrank_table(t, e, g, focus=1)
    assert [x["O_minus_E"] for x in b["rows"]] == [-x["O_minus_E"] for x in a["rows"]]
    assert b["chi2"] == a["chi2"]


def test_logrank_tabelle_einzelner_container_in_gruppe_b():
    """Von Hand: A: 1, 2, 3, 4; B: 2,5. Gruppe B: E = 1/5 + 1/4 + 1/3 = 47/60, O = 1, V = 4/25 + 3/16 + 2/9 = 2051/3600, χ² = 169/2051."""
    tab = A.logrank_table([1, 2, 3, 4, 2.5], [1] * 5, [0, 0, 0, 0, 1], focus=1)
    assert tab["O"] == 1 and tab["E"] == F(47, 60) and tab["V"] == F(2051, 3600) and tab["chi2"] == F(169, 2051)


def test_logrank_tabelle_mit_gleichstand_nutzt_die_hypergeometrische_varianz():
    """Zwei Abholungen am selben Tag: n = 4, n₁ = 2, d = 2: V = 2 · (1/2)(1/2) · (4 − 2)/(4 − 1) = 1/3."""
    tab = A.logrank_table([1, 1, 2, 3], [1, 1, 1, 1], [0, 1, 0, 1], focus=0)
    first = tab["rows"][0]
    assert first["d"] == 2 and first["V"] == F(1, 3) and first["E"] == F(1, 1)


def test_logrank_tabelle_varianz_null_alle_gleichzeitig():
    tab = A.logrank_table([2, 2, 2, 2], [1, 1, 1, 1], [0, 0, 1, 1])
    assert tab["status"] == "varianz_null" and tab["chi2"] is None and tab["p"] == 1.0


def test_logrank_tabelle_ohne_ereignis_hat_keine_zeilen():
    tab = A.logrank_table([1, 2, 3, 4], [0, 0, 0, 0], [0, 0, 1, 1])
    assert tab["rows"] == [] and tab["status"] == "varianz_null"


@pytest.mark.parametrize("group", [[0, 0, 0], [1, 1, 1]])
def test_logrank_tabelle_braucht_beide_gruppen(group):
    with pytest.raises(SurvivalError, match="Beide Gruppen"):
        A.logrank_table([1, 2, 3], [1, 1, 1], group)


def test_logrank_tabelle_prueft_die_gruppenkennung():
    with pytest.raises(SurvivalError):
        A.logrank_table([1, 2, 3], [1, 1, 1], [0, 1, 2])
    with pytest.raises(SurvivalError):
        A.logrank_table([1, 2, 3], [1, 1, 1], [0, 1])


# ------------------------------------------------------------------------------------------------ Permutationstest


def test_permutationstest_handbeispiel_gibt_drei_fuenftel(hand):
    """Alle 20 Umordnungen der Gruppen A/B an sechs Zeiten: 12 haben χ² mindestens so groß wie die beobachtete (Handzählung im Orakel-Test), p = 12/20."""
    t, e, g = hand
    p, total = A.permutation_pvalue_exact(t, e, g)
    assert total == 20 and p == pytest.approx(0.6, abs=1e-12)


def test_permutationstest_hat_eine_obergrenze():
    with pytest.raises(SurvivalError, match="Zu viele Umordnungen"):
        A.permutation_pvalue_exact(list(range(1, 21)), [1] * 20, [0] * 10 + [1] * 10)


def test_permutationstest_extreme_trennung_hat_kleinsten_moeglichen_wert():
    """Gruppe A stirbt vor jedem Container der Gruppe B: nur die Umordnung selbst und ihre Spiegelung haben so ein großes χ²: p = 2/C(8, 4) = 1/35."""
    p, total = A.permutation_pvalue_exact([1, 2, 3, 4, 5, 6, 7, 8], [1] * 8, [0, 0, 0, 0, 1, 1, 1, 1])
    assert total == 70 and p == pytest.approx(2 / 70, abs=1e-12)


# ------------------------------------------------------------------------------------------------ Mittlere Lebenszeit über mehrere τ


def test_rmst_ueber_taus_gleich_dem_einzelnen_test_des_kerns():
    t, e, g = S.simulate("kreuzung", 60, 20, 5)
    rows = A.rmst_over_taus(t, e, g, [3.0, 8.0, 20.0])
    for row in rows:
        ref = K.rmst_difference_test(t, e, g, row["tau"])
        for key in ("diff", "se", "area0", "area1", "z", "p"):
            assert row[key] == pytest.approx(ref[key], abs=1e-12), (row["tau"], key)
        assert row["status"] == ref["status"] and row["warnung"] == ref["warnung"]


def test_rmst_handbeispiel_flaechen_von_hand():
    """A: 2, 4, 6; B: 3, 5, 7 (alle Ereignisse), τ = 6. Fläche A: 1·2 + (2/3)·2 + (1/3)·2 = 4; Fläche B: 1·3 + (2/3)·2 + (1/3)·1 = 14/3 (S springt bei 3, 5, 7, τ = 6 liegt vor 7)."""
    rows = A.rmst_over_taus([2, 4, 6, 3, 5, 7], [1] * 6, [0, 0, 0, 1, 1, 1], [6.0])
    assert rows[0]["area0"] == pytest.approx(4.0, abs=1e-12)
    assert rows[0]["area1"] == pytest.approx(3 + 2 * 2 / 3 + 1 * 1 / 3, abs=1e-12)
    assert rows[0]["diff"] == pytest.approx(14 / 3 - 4.0, abs=1e-12)


def test_rmst_ohne_ereignis_vor_tau_hat_keinen_z_wert():
    rows = A.rmst_over_taus([5, 6, 7, 8], [1, 1, 1, 1], [0, 0, 1, 1], [2.0])
    assert rows[0]["status"] == "varianz_null" and math.isnan(rows[0]["z"]) and rows[0]["diff"] == 0.0


def test_rmst_ueber_taus_braucht_beide_gruppen():
    with pytest.raises(SurvivalError):
        A.rmst_over_taus([1, 2, 3], [1, 1, 1], [0, 0, 0], [2.0])


# ------------------------------------------------------------------------------------------------ Fläche zwischen den Kurven


def test_flaeche_zwischen_den_kurven_handbeispiel_mit_kreuzung():
    """A: 1, 5; B: 2, 3 (alle Ereignisse), τ = 6. S_A: 1 bis 1, 1/2 von 1 bis 5, 0 ab 5. S_B: 1 bis 2, 1/2 von 2 bis 3, 0 ab 3.
    B − A: [0,1): 0; [1,2): 1 − 1/2 = +1/2 → Fläche +1/2; [2,3): 1/2 − 1/2 = 0; [3,5): 0 − 1/2 = −1/2 über 2 Tage → −1; [5,6): 0 − 0 = 0.
    Erste Kreuzung bei t = 3 (erstes Intervall mit anderem Vorzeichen als das erste von null verschiedene), davor +1/2, danach −1."""
    km0, km1 = A.km_pair([1, 5, 2, 3], [1, 1, 1, 1], [0, 0, 1, 1])
    gap = A.curve_gap(km0, km1, 6.0)
    assert gap["t_cross"] == pytest.approx(3.0)
    assert gap["area_before"] == pytest.approx(0.5, abs=1e-12) and gap["area_after"] == pytest.approx(-1.0, abs=1e-12)
    assert gap["area_total"] == pytest.approx(-0.5, abs=1e-12)


def test_flaeche_ohne_kreuzung_liegt_ganz_vor_der_kreuzung():
    km0, km1 = A.km_pair([1, 2, 3, 4, 5, 6], [1] * 6, [0, 0, 0, 1, 1, 1])
    gap = A.curve_gap(km0, km1, 5.0)
    assert gap["t_cross"] is None and gap["area_after"] == 0.0 and gap["area_total"] == pytest.approx(gap["area_before"])
    assert gap["area_total"] > 0  # B lebt länger


def test_flaeche_zwischen_den_kurven_ist_die_differenz_der_mittleren_lebenszeit():
    for seed in range(10):
        t, e, g = S.simulate("kreuzung", 50, 20, seed)
        km0, km1 = A.km_pair(t, e, g)
        for tau in (4.0, 10.0, 20.0):
            gap = A.curve_gap(km0, km1, tau)
            assert gap["area_total"] == pytest.approx(K.restricted_mean(km1, tau) - K.restricted_mean(km0, tau), abs=1e-10)


def test_flaeche_braucht_positives_tau():
    km0, km1 = A.km_pair([1, 2, 3, 4], [1] * 4, [0, 0, 1, 1])
    with pytest.raises(SurvivalError):
        A.curve_gap(km0, km1, 0.0)


# ------------------------------------------------------------------------------------------------ Eingabe von Hand


def test_eingabe_zeiten_zensierung_und_dezimalkomma():
    time, event, group = A.parse_groups("1, 2,5 3+", "4; 5.5+")
    assert time == [1.0, 2.5, 3.0, 4.0, 5.5] and event == [1, 1, 0, 1, 0] and group == [0, 0, 0, 1, 1]


@pytest.mark.parametrize("text_a, text_b, fragment", [
    ("", "1 2", "mindestens eine Zeit"),
    ("1 2", "  ", "mindestens eine Zeit"),
    ("1 x 3", "2", "keine Zahl"),
    ("1,3,5", "2", "keine Zahl"),
    ("0 2", "3", "größer als 0"),
    ("-1 2", "3", "größer als 0"),
    ("1 inf", "3", "endlich"),
])
def test_eingabe_fehler_haben_verstaendliche_meldungen(text_a, text_b, fragment):
    with pytest.raises(SurvivalError, match=fragment):
        A.parse_groups(text_a, text_b)


# ------------------------------------------------------------------------------------------------ τ-Raster und „bestes τ“


def test_tau_raster_bei_20_tagen_ist_das_der_vormessung():
    assert A.tau_grid(20) == [3.0, 5.0, 8.0, 10.0, 15.0, 20.0]
    assert A.tau_grid(10) == [1.5, 2.5, 4.0, 5.0, 7.5, 10.0] and A.tau_grid(40) == [6.0, 10.0, 16.0, 20.0, 30.0, 40.0]


def test_standard_tau_ist_das_fensterende_und_das_letzte_des_rasters():
    for c in (10, 20, 40):
        assert A.standard_tau(c) == c == A.tau_grid(c)[-1]


def test_bestes_tau_ist_das_mit_dem_groessten_betrag_von_z():
    rows = [{"tau": 1.0, "z": 0.5, "status": "ok"}, {"tau": 2.0, "z": -3.0, "status": "ok"}, {"tau": 3.0, "z": 2.0, "status": "ok"}, {"tau": 4.0, "z": float("nan"), "status": "varianz_null"}]
    assert A.best_tau_by_data(rows)["tau"] == 2.0
    assert A.best_tau_by_data([{"tau": 1.0, "z": float("nan"), "status": "varianz_null"}]) is None


# ------------------------------------------------------------------------------------------------ Studie


def test_studie_zaehlt_und_ist_wiederholbar():
    a = A.rejection_study("kreuzung", 30, 20, 25, 500)
    b = A.rejection_study("kreuzung", 30, 20, 25, 500)
    assert a == b
    assert a["runs"] == 25 and len(a["rmst"]) == 6 and a["taus"] == [3.0, 5.0, 8.0, 10.0, 15.0, 20.0]
    assert all(0 <= x <= 25 for x in a["rmst"] + [a["logrank"], a["best_tau"]]) and a["best_tau"] >= max(a["rmst"])  # das beste τ verwirft mindestens so oft wie jedes einzelne


def test_studie_gleiche_seeds_geben_in_allen_welten_dieselbe_stichprobengroesse():
    t1, e1, g1 = S.simulate("gleich", 30, 20, 3)
    t2, e2, g2 = S.simulate("kreuzung", 30, 20, 3)
    assert t1.shape == t2.shape == (60,) and np.array_equal(g1, g2)
