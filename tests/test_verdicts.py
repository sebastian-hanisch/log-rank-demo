"""Verdikte an von Hand gesetzten Werten (DEMO-PLAYBOOK §12): jede Zahl im Text und jede Schwelle der Art steht hier.

Ein Verdikt ist eine reine Funktion (Art, Text) und bekommt Zahlen, nicht Seeds."""

from fractions import Fraction as F

import lrk_algorithm as A
import lrk_evaluation as E


def _table(chi2_p=None):
    return A.logrank_table([1, 3, 5, 2, 4, 6], [1] * 6, [0, 0, 0, 1, 1, 1], focus=0)


# ------------------------------------------------------------------------------------------------ Formate


def test_formate_mit_dezimalkomma_und_echtem_minuszeichen():
    assert E.fmt(3.14159, 2) == "3,14" and E.fmt(-0.68, 2) == "−0,68" and E.fmt(2.0, 0) == "2"
    assert E.fmt_p(0.0004) == "< 0,001" and E.fmt_p(0.0493) == "0,049"
    assert E.p_text(0.0004) == "p < 0,001" and E.p_text(0.0493) == "p = 0,049"
    assert E.fmt_time(20.0) == "20" and E.fmt_time(7.5) == "7,5" and E.fmt_time(2.25) == "2,25" and E.fmt_time(1.5) == "1,5"
    assert E.fmt_frac(F(67, 30)) == "67/30" and E.fmt_frac(F(3, 1)) == "3"


def test_rate_und_standardfehler():
    assert E.rate(409, 1000) == 40.9
    assert E.rate_se(500, 1000) == 100 * (0.25 / 1000) ** 0.5  # √(p(1−p)/n) in Prozentpunkten
    assert E.rate_se(0, 1000) == 0.0


# ------------------------------------------------------------------------------------------------ Experiment 1


def test_verdikt_handbeispiel_nennt_summen_chi2_und_beide_p_werte():
    kind, text = E.verdict_hand(_table(), 0.6, 20)
    assert kind == "info"
    assert "Beobachtet in Gruppe A: **3**" in text and "erwartet: **2,233**" in text and "67/30" in text and "Varianz **1,212**" in text
    assert "χ² = (O − E)²/V = **0,485**" in text and "**0,486**" in text
    assert "alle 20 Umordnungen" in text and "**0,600**" in text and "kein Befund" in text


def test_verdikt_handbeispiel_ohne_exakten_test_und_mit_befund():
    tab = A.logrank_table([1, 2, 3, 4, 5, 6, 7, 8], [1] * 8, [0, 0, 0, 0, 1, 1, 1, 1], focus=0)
    kind, text = E.verdict_hand(tab, None, None)
    assert kind == "info" and "zu viele Umordnungen" in text and "Das ist ein Befund (p < 0,05)." in text


# ------------------------------------------------------------------------------------------------ Experiment 2


def test_verdikt_niveau_in_der_gleichen_welt():
    kind, text = E.verdict_power("gleich", "Gleiche Gruppen", 100, 20, 20.0, 52, 54, 1000)
    assert kind == "info" and "**5,2 %**" in text and "**5,4 %**" in text and "Soll ist 5 %" in text and "τ = 20 Tage" in text and "±0,7" in text


def test_verdikt_trennschaerfe_schwellen_und_abstand():
    # Kreuzung, 100 je Gruppe: Log-Rank 40,9 %, RMST 84,2 % -> RMST öfter, Abstand 43,3 Punkte, beide unter 80 % ist nicht erfüllt (84,2 ≥ 80) -> info
    kind, text = E.verdict_power("kreuzung", "Kreuzung bei gleichem Median", 100, 20, 20.0, 409, 842, 1000)
    assert kind == "info" and "öfter als der Log-Rank-Test (Abstand 43,3 Prozentpunkte)" in text and "unentdeckt" not in text
    # beide unter 80 %: Warnung
    kind, text = E.verdict_power("kreuzung", "Kreuzung bei gleichem Median", 30, 20, 20.0, 165, 355, 1000)
    assert kind == "warning" and "unentdeckt" in text and "Abstand 19,0 Prozentpunkte" in text
    # Log-Rank öfter
    kind, text = E.verdict_power("proportional", "Proportional", 100, 10, 10.0, 890, 870, 1000)
    assert "etwa gleich oft" in text  # 2 Punkte Abstand liegen innerhalb von 2 Standardfehlern
    kind, text = E.verdict_power("proportional", "Proportional", 30, 20, 20.0, 480, 300, 1000)
    assert "Log-Rank-Test den Unterschied öfter als der Test der mittleren Lebenszeit (Abstand 18,0 Prozentpunkte)" in text


def test_verdikt_trennschaerfe_schwelle_80_prozent_ist_inklusive():
    assert E.verdict_power("proportional", "P", 100, 20, 20.0, 800, 800, 1000)[0] == "info"      # genau 80 %: keine Warnung
    assert E.verdict_power("proportional", "P", 100, 20, 20.0, 799, 799, 1000)[0] == "warning"   # 79,9 %


# ------------------------------------------------------------------------------------------------ Experiment 3


def _gap(t_cross, before, after):
    return {"t_cross": t_cross, "area_before": before, "area_after": after, "area_total": before + after}


def test_verdikt_kreuzung_nennt_zeit_flaechen_und_testergebnis():
    tab = _table()
    kind, text = E.verdict_crossing(_gap(4.7, -0.68, 4.28), tab, 20)
    assert kind == "warning" and "Tag 4,7" in text and "**−0,68** Tage" in text and "**4,28** Tage" in text and "zusammen 3,60 Tage bis Tag 20" in text
    assert "χ² = 0,48" in text and "p = 0,486" in text and "keinen Unterschied (p ≥ 0,05)" in text


def test_verdikt_kreuzung_sagt_aufheben_nur_wenn_die_laufsumme_faellt():
    """Prüfer-Beispiel: proportionale Welt, n = 100, Fenster 20, Zufalls-Seed 20000. Die geschätzten Kurven kreuzen sich bei Tag 0,3, die Laufsumme von O − E
    endet bei 25,47 (Spitze 26,27): Die Beiträge heben sich nicht auf, der Text darf es nicht behaupten. Auf dem alten Code stand der Satz bei jeder Kreuzung."""
    a = E.analyse(E.Settings("proportional", 100, 20, 20000))
    gap = A.curve_gap(a.km0, a.km1, a.tau)
    assert gap["t_cross"] is not None and round(gap["t_cross"], 1) == 0.3
    assert not E.contributions_cancel(a.table)
    _, text = E.verdict_crossing(gap, a.table, 20)
    assert "heben sich teilweise auf" not in text and "heben sich hier nicht auf" in text
    # Kreuzungswelt, Zufalls-Seed 15: Die Laufsumme steigt bis 15,26 und endet bei −6,40, die Beiträge heben sich auf.
    b = E.analyse(E.Settings("kreuzung", 100, 20, 15))
    assert E.contributions_cancel(b.table)
    assert "heben sich teilweise auf" in E.verdict_crossing(A.curve_gap(b.km0, b.km1, b.tau), b.table, 20)[1]


def test_verdikt_kreuzung_ohne_kreuzung_und_mit_befund():
    tab = A.logrank_table([1, 2, 3, 4, 5, 6, 7, 8], [1] * 8, [0, 0, 0, 0, 1, 1, 1, 1], focus=1)
    kind, text = E.verdict_crossing(_gap(None, 2.5, 0.0), tab, 10)
    assert kind == "info" and "nicht" in text and "Summe 2,50 Tage" in text and "gleichgerichtete Beiträge" in text
    kind, text = E.verdict_crossing(_gap(3.0, 1.0, -0.5), tab, 10)
    assert kind == "info" and "einen Unterschied (p < 0,05)" in text


def test_verdikt_kreuzung_bei_varianz_null():
    tab = A.logrank_table([2, 2, 2, 2], [1, 1, 1, 1], [0, 0, 1, 1], focus=1)
    assert E.verdict_crossing(_gap(None, 0, 0), tab, 10)[0] == "warning"


# ------------------------------------------------------------------------------------------------ Experiment 4


def _row(diff=3.6, se=0.96, z=3.75, p=0.0002, warnung="", status="ok", tau=20.0):
    return {"tau": tau, "diff": diff, "se": se, "z": z, "p": p, "warnung": warnung, "status": status, "area0": 0.0, "area1": 0.0}


def test_verdikt_rmst_nennt_differenz_band_und_warnung():
    kind, text = E.verdict_rmst(_row(), 20.0, (10.8, 19.8))
    assert kind == "info" and "**3,60** Tage länger" in text and "95-%-Band 1,72 bis 5,48" in text and "z = 3,75, p < 0,001" in text and "fortgeschrieben" not in text
    kind, text = E.verdict_rmst(_row(diff=-1.25, warnung="tau_ueber_beobachtung"), 20.0, (10.8, 19.8))
    assert "**−1,25** Tage kürzer" in text and "A: 10,8, B: 19,8 Tage" in text and "fortgeschrieben" in text


def test_verdikt_rmst_ohne_z_wert():
    kind, text = E.verdict_rmst(_row(se=0.0, z=float("nan"), p=float("nan"), status="varianz_null", diff=0.0, tau=1.5), 1.5, (3.0, 4.0))
    assert kind == "warning" and "Standardfehler der Differenz 0" in text and "τ = 1,5 Tage" in text


def test_verdikt_tau_wahl_nennt_tau_z_und_die_gemessene_inflation():
    best = _row(tau=3.0, z=-4.09, p=0.00004)
    kind, text = E.verdict_tau_choice(best, 6, 132, 1000, 100, 20)
    assert kind == "warning" and "unter 6 τ-Werten" in text and "τ = 3 Tage mit z = −4,09 (p < 0,001)" in text
    assert "**13,2 %** der 1000 Läufe (±1,1; 100 Container je Gruppe, Fenster 20 Tage) statt in 5 %" in text and "keine Messung" in text
    assert E.verdict_tau_choice(None, 6, 132, 1000, 100, 20)[0] == "warning"


# ------------------------------------------------------------------------------------------------ Kernfrage: jede Kombination der beiden Tests


def _lr(p, chi2=3.0, status="ok"):
    return {"p": p, "chi2": chi2, "status": status}


def test_verdikt_kernfrage_vier_faelle_und_fehlalarm():
    both = E.verdict_core(_lr(0.01, 6.6), _row(p=0.001), 20.0, "kreuzung")
    assert both[0] == "success" and "Beide Tests finden einen Unterschied" in both[1] and "χ² = 6,60, p = 0,010" in both[1]
    only_rm = E.verdict_core(_lr(0.23, 1.4), _row(diff=2.92, p=0.0023), 20.0, "kreuzung")
    assert only_rm[0] == "warning" and "Der Test der mittleren Lebenszeit findet einen Unterschied, der Log-Rank-Test nicht" in only_rm[1] and "Differenz B minus A = 2,92 Tage, p = 0,002" in only_rm[1]
    only_lr = E.verdict_core(_lr(0.03, 4.7), _row(p=0.4), 20.0, "proportional")
    assert only_lr[0] == "warning" and "Der Log-Rank-Test findet einen Unterschied, der Test der mittleren Lebenszeit nicht" in only_lr[1]
    none = E.verdict_core(_lr(0.5), _row(p=0.6), 20.0, "gleich")
    assert none[0] == "info" and "Keiner der beiden Tests" in none[1] and "Fehlalarm" not in none[1]


def test_verdikt_kernfrage_fehlalarm_nur_in_der_welt_ohne_unterschied():
    assert "Fehlalarm" in E.verdict_core(_lr(0.03), _row(p=0.4), 20.0, "gleich")[1]
    assert "Fehlalarm" not in E.verdict_core(_lr(0.03), _row(p=0.4), 20.0, "kreuzung")[1]


def test_verdikt_kernfrage_schwelle_p_005_ist_exklusiv():
    assert E.verdict_core(_lr(0.05), _row(p=0.05), 20.0, "kreuzung")[0] == "info"        # p = 0,05 ist kein Befund
    assert E.verdict_core(_lr(0.0499), _row(p=0.0499), 20.0, "kreuzung")[0] == "success"


def test_verdikt_kernfrage_nicht_berechenbar():
    assert E.verdict_core(_lr(1.0, 0.0, "varianz_null"), _row(), 20.0, "kreuzung")[0] == "warning"
    assert E.verdict_core(_lr(0.2), _row(status="varianz_null"), 20.0, "kreuzung")[0] == "warning"
