"""PDF-Export des Ergebnisses (fpdf2, Kernschriften: Umlaute gehen, Gedankenstrich und griechische Buchstaben nicht, daher ASCII-Ersatz)."""

from fpdf import FPDF

import lrk_constants as C
import lrk_evaluation as E
import lrk_scenario as S

_SUBST = {"τ": "tau", "χ": "chi", "²": "2", "–": "-", "−": "-", "≥": ">=", "≤": "<=", "Ŝ": "S", "·": "*", "₁": "1", "„": '"', "“": '"', "±": "+/-"}


def latin(text: str) -> str:
    """Ersetzt Zeichen, die die Kernschriften nicht haben; Umlaute und ß bleiben."""
    for old, new in _SUBST.items():
        text = text.replace(old, new)
    return text.encode("latin-1", "replace").decode("latin-1")


def build_pdf(a: E.Analysis, row: dict, gap: dict, tau: float) -> bytes:
    s = a.settings
    sc = S.scenario(s.scenario)
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 15)
    pdf.multi_cell(0, 8, latin("Log-Rank und mittlere Lebenszeit: Kurven vergleichen"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.multi_cell(0, 5, latin("Simulierte Daten (Zeit bis zur Abholung zweier Containergruppen). Annahme: Zensierung unabhängig vom Ereignis."), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)

    def block(title, lines):
        pdf.set_font("Helvetica", "B", 11)
        pdf.cell(0, 7, latin(title), new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 10)
        for line in lines:
            pdf.multi_cell(0, 5, latin(line), new_x="LMARGIN", new_y="NEXT")
        pdf.ln(1)

    block("Einstellungen", [f"Welt: {sc.label} ({sc.note})", f"{s.n} Container je Gruppe, Beobachtungsfenster {s.c} Tage, Zufalls-Seed {s.seed}",
                            f"Ereignisse: Gruppe A {a.events[0]}, Gruppe B {a.events[1]}; zensiert {E.fmt(E.censored_share(a), 1)} %"])
    lr = a.logrank
    if lr["status"] == "ok":
        block("Log-Rank-Test", [f"beobachtet minus erwartet (B): {E.fmt(lr['observed'] - lr['expected'], 2)}", f"chi2 = {E.fmt(lr['chi2'], 3)}, {E.p_text(lr['p'])}"])
    else:
        block("Log-Rank-Test", ["nicht berechenbar (Varianz 0)"])
    if row["status"] == "ok":
        half = C.Z_CRIT * row["se"]
        lines = [f"tau = {E.fmt_time(tau)} Tage (Standard: Ende des Beobachtungsfensters, vorab festgelegt)",
                 f"Differenz B minus A: {E.fmt(row['diff'], 2)} Tage, 95-%-Band {E.fmt(row['diff'] - half, 2)} bis {E.fmt(row['diff'] + half, 2)}, z = {E.fmt(row['z'], 2)}, {E.p_text(row['p'])}"]
        if row["warnung"]:
            lines.append("tau liegt hinter der größten Beobachtungszeit einer Gruppe; dahinter ist die Fläche fortgeschrieben, nicht beobachtet.")
    else:
        lines = [f"tau = {E.fmt_time(tau)} Tage: Standardfehler 0, kein z-Wert"]
    block("Mittlere Lebenszeit bis tau", lines)
    if gap["t_cross"] is not None:
        block("Fläche zwischen den Kurven", [f"erste Kreuzung bei Tag {E.fmt(gap['t_cross'], 1)}; davor {E.fmt(gap['area_before'], 2)} Tage, danach {E.fmt(gap['area_after'], 2)} Tage, zusammen {E.fmt(gap['area_total'], 2)}"])
    else:
        block("Fläche zwischen den Kurven", [f"keine Kreuzung; Summe {E.fmt(gap['area_total'], 2)} Tage"])
    pdf.set_font("Helvetica", "I", 9)
    pdf.multi_cell(0, 4.5, latin("Erzeugt mit der Demo 'Log-Rank und mittlere Lebenszeit' von Sebastian Hanisch (sebastianhanisch.net). Alle Daten sind simuliert."), new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())
