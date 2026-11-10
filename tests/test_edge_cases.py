"""Randfälle (DEMO-PLAYBOOK §12): ein Container in einer Gruppe, alle Ereignisse gleichzeitig, Zensierung vor dem ersten Ereignis, n = 2, ungültige Eingaben, τ am Rand.

Die Fälle sind auf die Routinen dieser Demo zugeschnitten; jede Zeile prüft Status oder Meldung statt einer stillen Zahl."""

import math

import numpy as np
import pytest

import lrk_algorithm as A
import lrk_core as K
import lrk_evaluation as E
import lrk_scenario as S
from lrk_core import SurvivalError


def test_ein_container_in_einer_gruppe_ist_gueltig():
    """Der Log-Rank-Test braucht keine Mindestgröße der Gruppe; Von Hand: A: 1, 2, 3, 4; B: ein Container mit 2,5 Tagen gibt χ² = 169/2051 (siehe test_algorithm)."""
    r = K.logrank_test([1, 2, 3, 4, 2.5], [1] * 5, [0, 0, 0, 0, 1])
    assert r["status"] == "ok" and r["chi2"] == pytest.approx(169 / 2051, abs=1e-12)


def test_exakt_zwei_container_je_gruppe_n_gleich_vier():
    """Kleinster Fall mit mehr als einer Zeile: A: 1, 4; B: 2, 3 (alle Ereignisse). Zeilen: t = 1: n = 4, n_B = 2, E = 1/2, V = 1/4; t = 2: n = 3, n_B = 2, d_B = 1, E = 2/3, V = 2/9; t = 3: n = 2, n_B = 1, d_B = 1, E = 1/2, V = 1/4; t = 4: n = 1, V = 0."""
    tab = A.logrank_table([1, 4, 2, 3], [1] * 4, [0, 0, 1, 1], focus=1)
    assert tab["O"] == 2 and float(tab["E"]) == pytest.approx(1 / 2 + 2 / 3 + 1 / 2, abs=1e-15) and float(tab["V"]) == pytest.approx(1 / 4 + 2 / 9 + 1 / 4, abs=1e-15)


def test_alle_ereignisse_gleichzeitig_gibt_status_statt_zahl():
    r = K.logrank_test([2, 2, 2, 2], [1, 1, 1, 1], [0, 0, 1, 1])
    assert r["status"] == "varianz_null" and r["chi2"] == 0.0 and r["p"] == 1.0
    kind, text = E.verdict_hand(A.logrank_table([2, 2, 2, 2], [1, 1, 1, 1], [0, 0, 1, 1]), None, None)
    assert kind == "warning" and "Varianz ist 0" in text


def test_zensierung_vor_dem_ersten_ereignis_laesst_die_kurven_bei_eins():
    km0, km1 = A.km_pair([1, 2, 5, 6], [0, 0, 1, 1], [0, 0, 1, 1])
    assert km0["t"].size == 0 and km1["t"].tolist() == [5.0, 6.0]
    rows = A.rmst_over_taus([1, 2, 5, 6], [0, 0, 1, 1], [0, 0, 1, 1], [4.0])
    assert rows[0]["area0"] == 4.0 and rows[0]["area1"] == 4.0 and rows[0]["status"] == "varianz_null"


def test_alle_zensiert_gibt_weder_chi2_noch_z():
    t, e, g = [1, 2, 3, 4], [0, 0, 0, 0], [0, 0, 1, 1]
    assert K.logrank_test(t, e, g)["status"] == "varianz_null"
    row = A.rmst_over_taus(t, e, g, [3.0])[0]
    assert row["status"] == "varianz_null" and math.isnan(row["z"]) and row["diff"] == 0.0


def test_tau_am_rand_der_beobachtung_und_dahinter():
    """τ genau an der größten Beobachtungszeit gibt keine Warnung, knapp dahinter schon (Status „tau_ueber_beobachtung“, Fläche fortgeschrieben)."""
    t, e, g = [1, 2, 3, 4, 2.5, 3.5, 4.5, 6], [1] * 8, [0, 0, 0, 0, 1, 1, 1, 1]
    assert A.rmst_over_taus(t, e, g, [4.0])[0]["warnung"] == ""
    assert A.rmst_over_taus(t, e, g, [4.01])[0]["warnung"] == "tau_ueber_beobachtung"


def test_tau_null_und_negativ_werden_abgelehnt():
    for tau in (0.0, -1.0):
        with pytest.raises(SurvivalError):
            A.rmst_over_taus([1, 2, 3, 4], [1] * 4, [0, 0, 1, 1], [tau])


def test_ungueltige_daten_bekommen_verstaendliche_meldungen():
    for bad_time in ([0.0, 1, 2, 3], [-1.0, 1, 2, 3], [float("nan"), 1, 2, 3]):
        with pytest.raises(SurvivalError, match="größer als 0"):
            K.logrank_test(bad_time, [1] * 4, [0, 0, 1, 1])
    with pytest.raises(SurvivalError, match="0 .zensiert. oder 1"):
        K.logrank_test([1, 2, 3, 4], [1, 2, 1, 1], [0, 0, 1, 1])
    with pytest.raises(SurvivalError, match="gleich viele"):
        K.logrank_test([1, 2, 3, 4], [1, 1, 1], [0, 0, 1, 1])


def test_kleinste_und_groesste_stichprobe_der_regler_laufen_durch():
    for n in (30, 200):
        for c in (10, 40):
            for key in ("gleich", "proportional", "kreuzung"):
                a = E.analyse(E.Settings(key, n, c, 1))
                assert a.logrank["status"] == "ok"
                row = E.rmst_at(a, a.tau)
                assert row["status"] == "ok" and math.isfinite(row["diff"])


def test_sehr_kurzes_tau_ohne_ereignis_in_der_stichprobe_hat_keinen_z_wert():
    t, e, g = S.simulate("gleich", 30, 20, 4)
    tiny = float(np.min(t[e])) / 2.0
    row = A.rmst_over_taus(t, e, g, [tiny])[0]
    assert row["status"] == "varianz_null" and row["diff"] == 0.0


def test_gleichstand_zwischen_ereignis_und_zensierung_zaehlt_den_zensierten_noch_im_risiko():
    """Konvention des Kerns: bei gleicher Zeit zählt das Ereignis vor der Zensierung, der Zensierte bleibt bei dieser Zeit im Risiko (A: 2, 2+; B: 3, 4: bei t = 2 ist n = 4)."""
    tab = A.logrank_table([2, 2, 3, 4], [1, 0, 1, 1], [0, 0, 1, 1], focus=0)
    assert tab["rows"][0]["n"] == 4 and tab["rows"][0]["n1"] == 2 and tab["rows"][0]["d"] == 1
