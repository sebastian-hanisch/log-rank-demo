"""Auswertung: die Daten einer Einstellung, Kennzahlen, die eingefrorene Messung (Verwerfensraten) und alle Verdikte als reine Funktionen.

Ein Verdikt ist `(Art, Text)`: die App ruft `getattr(st, Art)(Text)`, `tests/test_verdicts.py` prüft Schwellen und jede Zahl im Text an handgesetzten Werten.
Zahlen erscheinen im Text mit Dezimalkomma (`fmt`)."""

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

import lrk_algorithm as A
import lrk_constants as C
import lrk_core as K
import lrk_scenario as S

MEASUREMENT_PATH = Path(__file__).resolve().parent / "tools" / "messung_logrank.json"


# ------------------------------------------------------------------------------------------------ Formate


def fmt(x: float, digits: int = 2) -> str:
    """Zahl mit Dezimalkomma; nan als „–“ ist hier nicht nötig, Aufrufer prüfen vorher."""
    return f"{x:.{digits}f}".replace(".", ",").replace("-", "−")


def fmt_p(p: float) -> str:
    return "< 0,001" if p < 0.001 else fmt(p, 3)


def p_text(p: float) -> str:
    """„p < 0,001“ bzw. „p = 0,049“ (das Gleichheitszeichen entfällt bei der Schranke)."""
    return "p < 0,001" if p < 0.001 else "p = " + fmt(p, 3)


def fmt_pct(x: float, digits: int = 1) -> str:
    return fmt(x, digits) + " %"


def fmt_time(x: float) -> str:
    """Zeit ohne überflüssige Nachkommastellen (3 statt 3,00; 2,5 bleibt 2,5)."""
    return str(int(x)) if x == int(x) else fmt(x, 2).rstrip("0").rstrip(",")


def fmt_frac(x) -> str:
    """Bruch als „a/b“, ganze Zahlen ohne Nenner."""
    return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"


def rate(count: int, runs: int) -> float:
    """Anteil der Läufe in Prozent."""
    return 100.0 * count / runs


def rate_se(count: int, runs: int) -> float:
    """Standardfehler einer Rate in Prozentpunkten (Binomial)."""
    p = count / runs
    return 100.0 * math.sqrt(p * (1.0 - p) / runs)


# ------------------------------------------------------------------------------------------------ Einstellungen und Daten


@dataclass(frozen=True)
class Settings:
    scenario: str = C.DEFAULT_SCENARIO
    n: int = C.DEFAULT_N
    c: int = C.DEFAULT_C
    seed: int = C.DEFAULT_SEED


@dataclass(frozen=True)
class Analysis:
    settings: Settings
    time: np.ndarray
    event: np.ndarray
    group: np.ndarray
    km0: dict
    km1: dict
    logrank: dict          # lrk_core.logrank_test (Gleitkomma)
    table: dict            # logrank_table, Beiträge der Gruppe B (exakte Brüche)
    max_obs: tuple         # größte Beobachtungszeit je Gruppe (A, B)
    events: tuple          # beobachtete Ereignisse je Gruppe
    tau: float             # Standard-τ: Ende des Beobachtungsfensters


def analyse(settings: Settings) -> Analysis:
    t, e, g = S.simulate(settings.scenario, settings.n, settings.c, settings.seed)
    km0, km1 = A.km_pair(t, e, g)
    return Analysis(settings, t, e, g, km0, km1, K.logrank_test(t, e, g), A.logrank_table(t, e, g, focus=1),
                    (float(t[g == 0].max()), float(t[g == 1].max())), (int(e[g == 0].sum()), int(e[g == 1].sum())), A.standard_tau(settings.c))


def tau_from_fraction(percent: float, c: float) -> float:
    """τ aus dem Regler „Prozent des Fensterendes“."""
    return round(percent / 100.0 * c, 6)


def rmst_at(a: Analysis, tau: float) -> dict:
    return A.rmst_over_taus(a.time, a.event, a.group, [tau])[0]


def rmst_curve(a: Analysis, points: int = 60) -> list[dict]:
    """Differenz der mittleren Lebenszeit mit Standardfehler über ein feines τ-Raster von 0,5 Tagen bis zum Fensterende."""
    taus = [float(x) for x in np.linspace(0.5, a.settings.c, points)]
    return A.rmst_over_taus(a.time, a.event, a.group, taus)


def censored_share(a: Analysis) -> float:
    return 100.0 * (1.0 - float(a.event.mean()))


# ------------------------------------------------------------------------------------------------ eingefrorene Messung


@lru_cache(maxsize=1)
def load_measurement() -> dict:
    return json.loads(MEASUREMENT_PATH.read_text(encoding="utf-8"))


def measured_cell(scenario: str, n: int, c: int) -> dict:
    return load_measurement()["cells"][f"{scenario}|{n}|{c}"]


def standard_rmst_count(cell: dict) -> int:
    """Zahl der Läufe, in denen der Test der mittleren Lebenszeit beim Standard-τ (letztes τ des Rasters) verwirft."""
    return cell["rmst"][-1]


# ------------------------------------------------------------------------------------------------ Verdikte


def verdict_hand(table: dict, p_exact: float | None, n_perm: int | None, focus_label: str = "A") -> tuple[str, str]:
    """Experiment 1: die Handrechnung."""
    if table["status"] != "ok":
        return "warning", ("Keine Rechnung möglich: Die Varianz ist 0 (alle Ereignisse in einem Schritt, oder eine Gruppe hat kein Ereignis und es gibt keinen Vergleich). "
                           "Der Log-Rank-Test hat hier nichts zu vergleichen; die Statistik wird nicht berechnet.")
    chi2 = float(table["chi2"])
    text = (f"Beobachtet in Gruppe {focus_label}: **{table['O']}**, erwartet: **{fmt(float(table['E']), 3)}** (Summe der Brüche {fmt_frac(table['E'])}), Varianz **{fmt(float(table['V']), 3)}**. "
            f"Damit ist χ² = (O − E)²/V = **{fmt(chi2, 3)}** und der p-Wert der χ²-Näherung (1 Freiheitsgrad) **{fmt_p(table['p'])}**.")
    if p_exact is not None:
        text += f" Der exakte Permutations-p-Wert (alle {n_perm} Umordnungen der Gruppen) ist **{fmt_p(p_exact)}**; bei so wenigen Beobachtungen ist die χ²-Näherung grob."
    else:
        text += " Für den exakten Permutationstest sind es zu viele Umordnungen."
    return "info", text + (" Das ist kein Befund (p ≥ 0,05)." if table["p"] >= 0.05 else " Das ist ein Befund (p < 0,05).")


def verdict_power(scenario: str, label: str, n: int, c: int, tau: float, lr_count: int, rm_count: int, runs: int) -> tuple[str, str]:
    """Experiment 2: Verwerfensraten der beiden Tests in der gewählten Welt (aus der eingefrorenen Messung)."""
    lr, rm = rate(lr_count, runs), rate(rm_count, runs)
    lr_se, rm_se = rate_se(lr_count, runs), rate_se(rm_count, runs)
    head = (f"Welt „{label}“, {n} Container je Gruppe, Fenster {c} Tage, {runs} simulierte Studien: Der Log-Rank-Test verwirft in **{fmt_pct(lr)}** der Läufe (±{fmt(lr_se, 1)}), "
            f"der Test der mittleren Lebenszeit bis τ = {fmt_time(tau)} Tage (Ende des Beobachtungsfensters) in **{fmt_pct(rm)}** (±{fmt(rm_se, 1)}).")
    if scenario == "gleich":
        return "info", head + " Die Gruppen sind hier gleich; jedes Verwerfen ist ein Fehlalarm, das Soll ist 5 %."
    if abs(rm - lr) <= 2.0 * math.hypot(lr_se, rm_se):
        gap = " Beide Tests verwerfen etwa gleich oft."
    elif rm > lr:
        gap = f" Bei diesem τ erkennt der Test der mittleren Lebenszeit den Unterschied öfter als der Log-Rank-Test (Abstand {fmt(rm - lr, 1)} Prozentpunkte)."
    else:
        gap = f" Bei diesem τ erkennt der Log-Rank-Test den Unterschied öfter als der Test der mittleren Lebenszeit (Abstand {fmt(lr - rm, 1)} Prozentpunkte)."
    kind = "warning" if max(lr, rm) < 80.0 else "info"
    tail = " Mit dieser Datenmenge bleibt der Unterschied in vielen Läufen unentdeckt." if kind == "warning" else ""
    return kind, head + gap + tail


CANCEL_FRACTION = 0.7  # die Laufsumme von O − E muss am Ende unter diesem Anteil ihrer Spitze (größter Betrag) liegen


def contributions_cancel(table: dict) -> bool:
    """Heben sich die Beiträge „beobachtet minus erwartet“ teilweise auf? Ja, wenn die Laufsumme über die Ereigniszeiten nach ihrer Spitze
    (größter Betrag) bis zum Ende unter 70 % der Spitze fällt. Ein Vorzeichenwechsel der geschätzten Kurven allein genügt nicht."""
    run, peak = 0.0, 0.0
    for r in table["rows"]:
        run += float(r["O_minus_E"])
        peak = max(peak, abs(run))
    return peak > 0.0 and abs(run) < CANCEL_FRACTION * peak


def verdict_crossing(gap: dict, table: dict, c: int) -> tuple[str, str]:
    """Experiment 3: wo sich die Beiträge aufheben."""
    if table["status"] != "ok":
        return "warning", "Der Log-Rank-Test ist nicht berechenbar (Varianz 0); es gibt keine Beiträge zu zeigen."
    chi2, p = float(table["chi2"]), table["p"]
    if gap["t_cross"] is None:
        return "info", (f"Die geschätzten Kurven kreuzen sich bis Tag {c} nicht: Die Fläche zwischen ihnen hat überall dasselbe Vorzeichen (Summe {fmt(gap['area_total'], 2)} Tage). "
                        f"Der Log-Rank-Test (χ² = {fmt(chi2, 2)}, {p_text(p)}) addiert dann gleichgerichtete Beiträge.")
    cancel = ("Die Beiträge „beobachtet minus erwartet“ wechseln das Vorzeichen und heben sich teilweise auf: " if contributions_cancel(table)
              else "Die Beiträge „beobachtet minus erwartet“ heben sich hier nicht auf (die Laufsumme fällt nach ihrer Spitze nicht unter 70 % davon): ")
    text = (f"Die geschätzten Kurven kreuzen sich zum ersten Mal bei Tag {fmt(gap['t_cross'], 1)}. Die Fläche zwischen ihnen (B minus A) ist davor **{fmt(gap['area_before'], 2)}** Tage "
            f"und danach **{fmt(gap['area_after'], 2)}** Tage, zusammen {fmt(gap['area_total'], 2)} Tage bis Tag {c}. {cancel}"
            f"Log-Rank χ² = {fmt(chi2, 2)}, {p_text(p)}.")
    return ("warning" if p >= 0.05 else "info"), text + (" Der Log-Rank-Test findet hier keinen Unterschied (p ≥ 0,05)." if p >= 0.05 else " Der Log-Rank-Test findet hier einen Unterschied (p < 0,05).")


def verdict_rmst(row: dict, tau: float, max_obs: tuple) -> tuple[str, str]:
    """Experiment 4: Differenz der mittleren Lebenszeit bis τ mit 95-%-Band."""
    if row["status"] != "ok":
        return "warning", (f"Bis τ = {fmt_time(tau)} Tage ist der Standardfehler der Differenz 0 (in keiner Gruppe gibt es vor τ eine Abholung, oder die Kurven fallen in einem Schritt auf 0): "
                           "Es gibt keinen z-Wert und keinen p-Wert.")
    half = C.Z_CRIT * row["se"]
    text = (f"Bis τ = {fmt_time(tau)} Tage leben Container der Gruppe B im Mittel **{fmt(row['diff'], 2)}** Tage {'länger' if row['diff'] >= 0 else 'kürzer'} als die der Gruppe A "
            f"(95-%-Band {fmt(row['diff'] - half, 2)} bis {fmt(row['diff'] + half, 2)}; z = {fmt(row['z'], 2)}, {p_text(row['p'])}).")
    if row["warnung"]:
        text += (f" τ liegt hinter der größten Beobachtungszeit einer Gruppe (A: {fmt(max_obs[0], 1)}, B: {fmt(max_obs[1], 1)} Tage): Dahinter ist die Fläche mit dem letzten Kurvenwert "
                 "fortgeschrieben, nicht beobachtet.")
    return "info", text


def verdict_tau_choice(best: dict | None, k: int, best_rate_count: int, runs: int, n: int, c: int) -> tuple[str, str]:
    """Experiment 4: die Falle „τ nach den Daten wählen“."""
    if best is None:
        return "warning", "Für kein τ des Rasters gibt es einen z-Wert; die Auswahl nach den Daten ist hier nicht möglich."
    r, se = rate(best_rate_count, runs), rate_se(best_rate_count, runs)
    return "warning", (f"Wer unter {k} τ-Werten das mit dem größten |z| nimmt, landet hier bei τ = {fmt_time(best['tau'])} Tage mit z = {fmt(best['z'], 2)} ({p_text(best['p'])}). "
                       f"Dieses p gilt nicht: Sind die Gruppen gleich, verwirft diese Wahl in **{fmt_pct(r)}** der {runs} Läufe (±{fmt(se, 1)}; {n} Container je Gruppe, Fenster {c} Tage) statt in 5 %. "
                       "τ ist eine Wahl vor der Auswertung, keine Messung.")


def verdict_core(lr: dict, row: dict, tau: float, scenario: str) -> tuple[str, str]:
    """Kernfrage: was sagen beide Tests zu diesen Daten?"""
    if lr["status"] != "ok" or row["status"] != "ok":
        return "warning", "Mindestens einer der beiden Tests ist nicht berechenbar (Varianz 0); mit diesen Daten gibt es nichts zu vergleichen."
    lr_hit, rm_hit = lr["p"] < 0.05, row["p"] < 0.05
    head = (f"Log-Rank: χ² = {fmt(lr['chi2'], 2)}, {p_text(lr['p'])}. Mittlere Lebenszeit bis τ = {fmt_time(tau)} Tage (Ende des Beobachtungsfensters): "
            f"Differenz B minus A = {fmt(row['diff'], 2)} Tage, {p_text(row['p'])}.")
    if lr_hit and rm_hit:
        kind, tail = "success", " Beide Tests finden einen Unterschied."
    elif lr_hit != rm_hit:
        which = "Der Log-Rank-Test" if lr_hit else "Der Test der mittleren Lebenszeit"
        other = "der Test der mittleren Lebenszeit" if lr_hit else "der Log-Rank-Test"
        kind, tail = "warning", (f" {which} findet einen Unterschied, {other} nicht. Die Tests fragen Verschiedenes: Hazard-Unterschiede, über die ganze Zeit gewichtet, "
                                 "gegen die Differenz der Flächen bis τ.")
    else:
        kind, tail = "info", " Keiner der beiden Tests findet einen Unterschied."
    if scenario == "gleich" and (lr_hit or rm_hit):
        tail += " In dieser Welt gibt es keinen Unterschied: Jeder Befund ist ein Fehlalarm."
    return kind, head + tail
