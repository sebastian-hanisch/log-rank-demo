"""Log-Rank und mittlere Lebenszeit: Kurven vergleichen - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Zweite Demo der Linie „Überlebenszeit“: zwei Kaplan–Meier-Kurven vergleichen (Log-Rank-Test) und die mittlere Lebenszeit bis τ vergleichen (RMST-Test).
Aufbau und Regeln stehen im DEMO-PLAYBOOK.md (§2).

Lauffähig mit: streamlit run app.py
"""

import pandas as pd
import streamlit as st

import lrk_algorithm as A
import lrk_constants as C
import lrk_core as K
import lrk_evaluation as E
import lrk_scenario as S
from lrk_core import SurvivalError
from lrk_layout import dunkles_design, kopf_css
from lrk_pdf_export import build_pdf
from lrk_presets import (
    SETTING_SPECS,
    init_session_state_defaults,
    load_permalink_settings,
    randomize_seed,
    sidebar_presets,
    sync_query_params,
)
from lrk_visualization import build_contributions, build_km_gap, build_rejection_bars, build_rmst_curve, build_tau_rates

st.set_page_config(page_title="Log-Rank und mittlere Lebenszeit – Sebastian Hanisch", layout="wide")

REPO = "https://github.com/sebastian-hanisch"


@st.cache_data(show_spinner=False)
def _analysis(settings):
    return E.analyse(settings)


def _show(verdict):
    kind, text = verdict
    getattr(st, kind)(text)


def _reset_tau():
    st.session_state["tau_frac"] = 100


def _median_text(km) -> str:
    m = K.quantile(km, 0.5)
    return "nicht schätzbar" if m != m else E.fmt(m, 1)


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in lrk_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("📉 Log-Rank und mittlere Lebenszeit: Kurven vergleichen")
st.markdown(
    f"""
Zwei Gruppen von Containern, gemessen wird die **Zeit bis zur Abholung**; wer am Ende des Beobachtungsfensters noch nicht abgeholt ist, ist **zensiert**. Der **Log-Rank-Test** fragt, ob sich die beiden
Kaplan–Meier-Kurven vom Zufall her unterscheiden; für ein Hazard-Verhältnis, das über die ganze Zeit gilt, wird er üblicherweise gewählt. **Kreuzen sich die Kurven**, heben sich seine Beiträge teilweise auf. Der **Test der mittleren Lebenszeit
bis τ** (RMST) fragt etwas anderes, nämlich nach der Fläche zwischen den Kurven; ob er die Kreuzung erkennt, hängt am gewählten τ, und ein nach den Daten gewähltes τ verfälscht das Niveau.
Zweite Demo der Linie „Überlebenszeit“; die Kaplan–Meier-Kurve selbst steht in der ersten Demo, [kaplan-meier-demo]({REPO}/kaplan-meier-demo). Alle Daten sind simuliert.

Weiter unten: vier **🔬 Experimente**, **🚧 Wo die Annahmen enden**, **⚠️ Annahmen, Grenzen und bekannte Probleme** und der Expander **📐 Mathematische Formulierung**.
"""
)
st.info("**Annahme in dieser Demo:** Die Zensierung ist unabhängig vom Ereignis (das Beobachtungsfenster endet für alle Container gleich, die Ankunft ist zufällig). "
        "Wo sie nicht gilt, sind beide Tests verzerrt; das zeigt die Demo nicht (siehe 🚧).")

with st.expander("So funktionieren die beiden Tests", expanded=True):
    st.markdown(
        """
1. **Log-Rank:** Zu jeder Abholzeit zählt man, wie viele Container noch im Risiko sind und wie viele davon zu Gruppe A gehören. Sind die Gruppen gleich, stammen von den d Abholungen dieser Zeit im Mittel so viele aus Gruppe A,
   wie A am Risiko beteiligt ist: erwartet wird **E = d · n₁ / n**. Die Statistik ist die Summe aus „beobachtet minus erwartet“ über alle Zeiten, quadriert und durch die Summe der Varianzen geteilt (χ² mit einem Freiheitsgrad).
2. **Jede Ereigniszeit geht mit gleichem Gewicht ein.** Hat Gruppe B früh mehr Abholungen als erwartet und später weniger, sind die Beiträge erst positiv, dann negativ, und die Summe bleibt klein (Experiment 3).
3. **Mittlere Lebenszeit bis τ (RMST):** die Fläche unter der Kaplan–Meier-Kurve bis τ, in Tagen. Verglichen wird die Differenz der Flächen; der Standardfehler kommt aus der Greenwood-Varianz beider Kurven.
4. **τ ist eine Wahl vor der Auswertung.** Hier gilt als Standard das Ende des Beobachtungsfensters; jedes andere τ ist ein Experiment (Experiment 4).
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()
if "tau_frac" not in st.session_state:
    st.session_state["tau_frac"] = 100

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Einstellungen")
    st.markdown("**Welt der Daten**")
    scenario = st.selectbox("Welt", list(C.SCENARIO_ORDER), key="scenario_select", format_func=lambda k: S.SCENARIOS[k].label,
                            help="Gleiche Gruppen (Niveau), proportionale Hazards oder sich kreuzende Hazards bei gleichem Median. Die Weibull-Parameter stehen unter 📐.")
    st.markdown("**Stichprobe und Fenster**")
    n = st.select_slider("Container je Gruppe", options=list(C.N_GRID), key="n_slider", help="Die vorgerechneten Verwerfensraten (Experiment 2 und 4) gibt es für genau diese Werte.")
    c = st.select_slider("Beobachtungsfenster (Tage)", options=list(C.C_GRID), key="c_slider",
                         help="Zensierzeit gleichverteilt zwischen 0 und dieser Zahl; zugleich das vorab festgelegte Standard-τ.")
    seed = st.number_input("Zufalls-Seed der Daten", min_value=SETTING_SPECS["seed_input"].lo, max_value=SETTING_SPECS["seed_input"].hi, key="seed_input", step=1)
    st.button("🎲 Neue Daten ziehen", width="stretch", on_click=randomize_seed)

sync_query_params({"scenario_select": scenario, "n_slider": int(n), "c_slider": int(c), "seed_input": int(seed)})

settings = E.Settings(scenario, int(n), int(c), int(seed))
a = _analysis(settings)
sc = S.scenario(scenario)
tau_std = a.tau
std_row = E.rmst_at(a, tau_std)
gap_std = A.curve_gap(a.km0, a.km1, tau_std)

# --- Ergebnis ------------------------------------------------------------------------------------------------------------------------------

st.markdown("## 🎯 Ergebnis für diese Daten")
st.caption(f"Welt „{sc.label}“: {sc.note}. {settings.n} Container je Gruppe, Fenster {settings.c} Tage, Zufalls-Seed {settings.seed}.")
m1, m2, m3, m4 = st.columns(4)
if a.logrank["status"] == "ok":
    m1.metric(f"Log-Rank: χ² ({E.p_text(a.logrank['p'])})", E.fmt(a.logrank["chi2"], 2))
else:
    m1.metric("Log-Rank: χ²", "–", help="Nicht berechenbar: Die Varianz ist 0.")
tau_label = f"Mittlere Lebenszeit bis τ = {E.fmt_time(tau_std)} Tage, B − A"
if std_row["status"] == "ok":
    m2.metric(f"{tau_label} ({E.p_text(std_row['p'])})", f"{E.fmt(std_row['diff'], 2)} Tage")
else:
    m2.metric(f"{tau_label} (kein z-Wert)", f"{E.fmt(std_row['diff'], 2)} Tage")
m3.metric(f"Ereignisse A / B ({E.fmt(E.censored_share(a), 1)} % zensiert)", f"{a.events[0]} / {a.events[1]}")
m4.metric("Kaplan–Meier-Median A / B (Tage)", f"{_median_text(a.km0)} / {_median_text(a.km1)}")
st.plotly_chart(build_km_gap(a, gap_std, tau_std), width="stretch", key="main_chart")
st.caption("Treppen: Kaplan–Meier-Schätzer je Gruppe. Gefärbt: die Fläche zwischen den Kurven bis τ (Standard-τ = Fensterende), orange, wo B über A liegt, grün, wo B unter A liegt.")

if st.button("📄 PDF erstellen", key="pdf_make", help="Fasst Einstellungen und Ergebnis dieser Seite in einem PDF zusammen."):
    st.session_state["pdf"] = ((settings, tau_std), build_pdf(a, std_row, gap_std, tau_std))
stored = st.session_state.get("pdf")
if stored and stored[0] == (settings, tau_std):
    st.download_button("⬇️ PDF herunterladen", stored[1], file_name="log-rank-ergebnis.pdf", mime="application/pdf", key="pdf_download")

# --- Kernfrage -----------------------------------------------------------------------------------------------------------------------------

st.markdown("## ❓ Kernfrage: Unterscheiden sich die beiden Kurven vom Zufall her?")
_show(E.verdict_core(a.logrank, std_row, tau_std, scenario))

st.markdown("---")

# --- Experiment 1 --------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 1: Von Hand – der Log-Rank-Test an sechs Containern")
st.caption("Gruppe A: 1, 3, 5 Tage; Gruppe B: 2, 4, 6 Tage, alle Abholungen beobachtet. Die Eingabe ist frei: Zeiten durch Leerzeichen oder Semikolon trennen, Dezimalkomma oder -punkt, "
           "ein + hinter der Zeit (3+) markiert einen zensierten Container. Erwartet und Varianz stehen als Brüche, die Summen sind exakt.")
h1, h2 = st.columns(2)
text_a = h1.text_input("Gruppe A", value=C.HAND_A, key="hand_a")
text_b = h2.text_input("Gruppe B", value=C.HAND_B, key="hand_b")
try:
    t_h, e_h, g_h = A.parse_groups(text_a, text_b)
    table = A.logrank_table(t_h, e_h, g_h, focus=0)
    df = pd.DataFrame(
        [
            {"Zeit t": E.fmt_time(r["t"]), "im Risiko n": str(r["n"]), "davon in A: n₁": str(r["n1"]), "Ereignisse d": str(r["d"]), "davon in A: d₁": str(r["d1"]),
             "erwartet E = d·n₁/n": f"{E.fmt_frac(r['E'])}  ({E.fmt(float(r['E']), 3)})", "Varianz V": f"{E.fmt_frac(r['V'])}  ({E.fmt(float(r['V']), 3)})"}
            for r in table["rows"]
        ]
        + [{"Zeit t": "Summe", "im Risiko n": "–", "davon in A: n₁": "–", "Ereignisse d": "–", "davon in A: d₁": str(table["O"]), "erwartet E = d·n₁/n": f"{E.fmt_frac(table['E'])}  ({E.fmt(float(table['E']), 3)})",
             "Varianz V": f"{E.fmt_frac(table['V'])}  ({E.fmt(float(table['V']), 3)})"}]
    )
    st.dataframe(df, hide_index=True, width="stretch")
    try:
        p_exact, n_perm = A.permutation_pvalue_exact(t_h, e_h, g_h)
    except SurvivalError:
        p_exact, n_perm = None, None
    _show(E.verdict_hand(table, p_exact, n_perm))
except SurvivalError as err:
    st.error(f"Mit diesen Eingaben ist keine Rechnung möglich: {err}")

st.markdown("---")

# --- Experiment 2 --------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 2: Niveau und Trennschärfe – wie oft verwirft welcher Test?")
cell = E.measured_cell(scenario, settings.n, settings.c)
runs = cell["runs"]
st.caption(f"Vorgerechnet (`tools/measure_logrank.py`, `tools/messung_logrank.json`): je Welt {runs} simulierte Studien mit festen Zufalls-Seeds {C.SEED_BASE} bis {C.SEED_BASE + runs - 1}; "
           f"Container je Gruppe und Fenster wie in der Seitenleiste. „Verwirft“ heißt Log-Rank χ² > 3,841 bzw. |z| > 1,96 (5-%-Niveau). Der Test der mittleren Lebenszeit rechnet bis τ = {E.fmt_time(tau_std)} Tage, "
           "dem vorab festgelegten Ende des Beobachtungsfensters. Fehlerbalken: ±1 Standardfehler der Rate.")
rate_rows = []
for key in C.SCENARIO_ORDER:
    cl = E.measured_cell(key, settings.n, settings.c)
    lr_c, rm_c = cl["logrank"], E.standard_rmst_count(cl)
    rate_rows.append({"scenario": key, "label": S.SCENARIOS[key].label, "lr": E.rate(lr_c, cl["runs"]), "lr_se": E.rate_se(lr_c, cl["runs"]), "rm": E.rate(rm_c, cl["runs"]),
                      "rm_se": E.rate_se(rm_c, cl["runs"]), "tau": cl["taus"][-1]})
st.plotly_chart(build_rejection_bars(rate_rows, scenario), width="stretch", key="rejection_chart")
st.dataframe(
    pd.DataFrame([{"Welt": r["label"], "Log-Rank verwirft (%)": E.fmt(r["lr"], 1), f"mittlere Lebenszeit bis τ = {E.fmt_time(r['tau'])} verwirft (%)": E.fmt(r["rm"], 1)} for r in rate_rows]),
    hide_index=True, width="stretch")
_show(E.verdict_power(scenario, sc.label, settings.n, settings.c, tau_std, cell["logrank"], E.standard_rmst_count(cell), runs))

st.markdown("---")

# --- Experiment 3 --------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 3: Kreuzung sehen – wo sich die Beiträge aufheben")
st.caption("Oben im Ergebnis: die Fläche zwischen den Kurven. Hier die Beiträge der Gruppe B zum Log-Rank-Test, Ereigniszeit für Ereigniszeit: oben „beobachtet minus erwartet“, unten ihre laufende Summe. "
           "Hat B zuerst mehr Abholungen als erwartet und später weniger, steigt die Summe zuerst und fällt später wieder.")
c1, c2, c3 = st.columns(3)
c1.metric("Fläche vor der ersten Kreuzung (B − A)", f"{E.fmt(gap_std['area_before'], 2)} Tage")
c2.metric("Fläche danach", f"{E.fmt(gap_std['area_after'], 2)} Tage")
c3.metric("Summe = Differenz der mittleren Lebenszeit bis τ", f"{E.fmt(gap_std['area_total'], 2)} Tage")
st.plotly_chart(build_contributions(a.table, settings.c), width="stretch", key="contrib_chart")
_show(E.verdict_crossing(gap_std, a.table, settings.c))

st.markdown("---")

# --- Experiment 4 --------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 4: Mittlere Lebenszeit statt Hazard – und die Falle bei τ")
st.caption("Die Differenz der mittleren Lebenszeit (B minus A) hängt vom gewählten τ ab. Regler: τ als Anteil des Beobachtungsfensters; **100 % ist das vorab festgelegte Standard-τ.**")
tau_pct = st.slider("τ in % des Fensterendes", 5, 100, step=5, key="tau_frac", format="%d %%")
tau = E.tau_from_fraction(tau_pct, settings.c)
st.caption(f"τ = {E.fmt_time(tau)} Tage (Standard: {E.fmt_time(tau_std)} Tage).")
st.button("Auf Standard-τ zurücksetzen", key="tau_reset", on_click=_reset_tau)
row = E.rmst_at(a, tau)
st.plotly_chart(build_rmst_curve(E.rmst_curve(a), tau, tau_std, settings.c), width="stretch", key="rmst_chart")
_show(E.verdict_rmst(row, tau, a.max_obs))

st.markdown("**Verwerfensrate je τ** (vorgerechnet, wie Experiment 2): Der Test der mittleren Lebenszeit bei gleichen, proportionalen und sich kreuzenden Hazards.")
grid = A.tau_grid(settings.c)
by_scenario = []
for key in C.SCENARIO_ORDER:
    cl = E.measured_cell(key, settings.n, settings.c)
    by_scenario.append({"scenario": key, "label": S.SCENARIOS[key].label, "rates": [E.rate(x, cl["runs"]) for x in cl["rmst"]], "lr": E.rate(cl["logrank"], cl["runs"]),
                        "best": E.rate(cl["best_tau"], cl["runs"])})
st.plotly_chart(build_tau_rates(by_scenario, grid, scenario), width="stretch", key="tau_chart")
rate_table = {"τ (Tage)": [E.fmt_time(x) for x in grid]}
for r in by_scenario:
    rate_table[r["label"]] = [E.fmt(x, 1) + " %" for x in r["rates"]]
rate_table = pd.DataFrame(rate_table)
extra = pd.DataFrame(
    [{"τ (Tage)": "Log-Rank (zum Vergleich)", **{r["label"]: E.fmt(r["lr"], 1) + " %" for r in by_scenario}},
     {"τ (Tage)": "bestes τ nach den Daten", **{r["label"]: E.fmt(r["best"], 1) + " %" for r in by_scenario}}]
)
st.dataframe(pd.concat([rate_table, extra], ignore_index=True), hide_index=True, width="stretch")
st.caption(f"{runs} Läufe je Zelle, {settings.n} Container je Gruppe, Fenster {settings.c} Tage. Das Standard-τ ist die letzte Zeile des τ-Rasters ({E.fmt_time(grid[-1])} Tage).")

st.markdown("**⚠️ Falle: τ nach den Daten wählen.** Für die Daten dieser Seite, die sechs τ des Rasters:")
grid_rows = A.rmst_over_taus(a.time, a.event, a.group, grid)
st.dataframe(
    pd.DataFrame([{"τ (Tage)": E.fmt_time(r["tau"]), "Differenz B − A (Tage)": E.fmt(r["diff"], 2), "z": E.fmt(r["z"], 2) if r["status"] == "ok" else "–",
                   "p": E.fmt_p(r["p"]) if r["status"] == "ok" else "–", "hinter größter Beobachtung": "ja" if r["warnung"] else "nein"} for r in grid_rows]),
    hide_index=True, width="stretch")
gl = E.measured_cell("gleich", settings.n, settings.c)
_show(E.verdict_tau_choice(A.best_tau_by_data(grid_rows), len(grid), gl["best_tau"], gl["runs"], settings.n, settings.c))

st.markdown("---")

# --- Grenzen -------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
truth_a, truth_b = S.true_rmst_pair("kreuzung", C.DEFAULT_C)
truth_diff = truth_b - truth_a
kc = E.measured_cell("kreuzung", C.DEFAULT_N, C.DEFAULT_C)
gc = E.measured_cell("gleich", C.DEFAULT_N, C.DEFAULT_C)
kc_rates = [E.rate(x, kc["runs"]) for x in kc["rmst"]]
st.markdown(
    f"""
| Annahme | Was passiert, wenn sie verletzt ist | Wer setzt an |
|---|---|---|
| **Zensierung unabhängig vom Ereignis** (in dieser Demo nie verletzt) | Wer zensiert wird, wäre eher früher oder später abgeholt worden als die im Risiko Verbleibenden: Die Kaplan–Meier-Kurven und damit beide Tests sind verzerrt. Das messen wir hier nicht. | [informatives-zensieren-demo]({REPO}/informatives-zensieren-demo) |
| **Ein Hazard-Verhältnis über die ganze Zeit** (dafür wird der Log-Rank-Test üblicherweise gewählt) | Bei Kreuzung heben sich die Beiträge teilweise auf. In der Kreuzungswelt (100 Container je Gruppe, Fenster 20 Tage, {kc['runs']} Läufe) verwirft der Log-Rank-Test in {E.fmt(E.rate(kc['logrank'], kc['runs']), 1)} % der Läufe; der Test der mittleren Lebenszeit je nach τ in {E.fmt(min(kc_rates), 1)} bis {E.fmt(max(kc_rates), 1)} %. | [proportionalitaet-demo]({REPO}/proportionalitaet-demo), [hazard-verhaeltnis-demo]({REPO}/hazard-verhaeltnis-demo) |
| **τ vor der Auswertung festgelegt** | Wer τ nach den Daten aus sechs Werten wählt, verwirft bei gleichen Gruppen in {E.fmt(E.rate(gc['best_tau'], gc['runs']), 1)} % der Läufe statt in 5 % (100 Container je Gruppe, Fenster 20 Tage). | – (Regel dieser Demo: τ = Fensterende) |
| **τ liegt innerhalb der Beobachtung** | Dahinter wird die Fläche mit dem letzten Kurvenwert fortgeschrieben, nicht beobachtet. Das Standard-τ (Fensterende) liegt per Konstruktion hinter der größten Beobachtungszeit beider Gruppen (die Zensierzeit ist auf (0, Fensterende) gleichverteilt). | – |
| **Zwei Gruppen, kein verzögerter Eintritt, keine Merkmale** | Mehr als zwei Gruppen, Eintrittszeiten oder Merkmale verlangen andere Verfahren. | [cox-regression-demo]({REPO}/cox-regression-demo) |
"""
)

with st.expander("⚠️ Annahmen, Grenzen und bekannte Probleme"):
    st.markdown(
        f"""
**Annahmen**
- Die Daten sind simuliert: Zeit bis zur Abholung als Weibull-Verteilung, Zensierung gleichverteilt zwischen 0 und dem Fensterende, unabhängig vom Ereignis (SplitMix64, feste Zufalls-Seeds).
- Die beiden Tests rechnen mit der Normalnäherung (χ² mit einem Freiheitsgrad, z-Test); bei sehr kleinen Gruppen ist sie grob (Experiment 1: exakter p-Wert 0,6 gegen 0,486 der Näherung).

**Grenzen**
- Die Kreuzungszahlen gelten nur für die Welt „Weibull-Formen 2 und 0,6, gleiche Mediane“ (Kreuzung bei Tag 5), nicht als allgemeine Trennschärfe. Der Ort der Kreuzung ist nicht variiert.
- Die drei Welten sind nicht auf gleiche Effektgröße abgestimmt: Der Vergleich der Raten zwischen den Welten sagt nichts darüber, welcher Test pro Effekt stärker ist; verglichen werden die Tests innerhalb einer Welt.
- Der Test der mittleren Lebenszeit ist hier mit der Greenwood-Varianz selbst geschrieben und nicht gegen ein Fremdpaket geprüft, sondern gegen eine eigene Bruchrechnung und eine Simulation (`tests/test_oracle_log_rank.py`).
- MaxCombo und andere gewichtete Log-Rank-Tests (Fleming–Harrington) sind nicht gemessen.

**Bekannte Probleme und Unsicherheiten**
- Das Standard-τ (Fensterende) liegt per Konstruktion hinter der größten Beobachtungszeit beider Gruppen; die Fläche dahinter ist fortgeschrieben. In der Kreuzungswelt (100 Container je Gruppe, Fenster 20 Tage) ist die mittlere geschätzte Differenz bis τ = 20 Tage {E.fmt(kc['diff_standard_mean'], 2)} Tage gegen wahre {E.fmt(truth_diff, 2)}; für andere Welten ist der Fehler nicht gemessen.
- Die Verwerfensraten sind Zählungen über {runs} Läufe mit Fehlern von rund 0,7 Prozentpunkten (bei 5 %) bis 1,6 (bei 50 %); sie sind für diese Raster vorgerechnet, andere Werte der Regler gibt es nicht.
- Die App ist im Browser angesehen (Seitenaufbau, Diagramme im hellen Design); Klicks auf Diagramme, Zoom, Hover und das dunkle Design sind nicht einzeln getestet. Jeder Regler, jedes Preset und jeder Button laufen im AppTest ohne Fehler.
        """
    )

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind für jeden Container die beobachtete Zeit $t_i$ (Abholung oder Zensierung), die Kennung $\delta_i \in \{0, 1\}$ (1: Abholung beobachtet, 0: zensiert) und die Gruppe A oder B.
Gesucht ist ein p-Wert für „kein Unterschied“ (Log-Rank) und die Differenz der mittleren Lebenszeit bis $\tau$ mit Standardfehler.

| Symbol | Bedeutung |
|---|---|
| $t_j$ | die $j$-te verschiedene Zeit, zu der eine Abholung beobachtet wird |
| $n_j$, $n_{1j}$ | Zahl der Container im Risiko (Zeit $\ge t_j$), davon in der betrachteten Gruppe |
| $d_j$, $d_{1j}$ | Zahl der Abholungen zur Zeit $t_j$, davon in der betrachteten Gruppe |
| $O$, $E$, $V$ | beobachtet, erwartet, Varianz (Summen über alle $t_j$) |
| $\hat S(t)$ | Kaplan–Meier-Schätzer |
| $\hat\mu(\tau)$ | mittlere Lebenszeit bis $\tau$, Fläche unter $\hat S$ |
| $\tau$ | Obergrenze der Fläche, vor der Auswertung festgelegt |

**Log-Rank-Test** (Gruppe 1 betrachtet; die Statistik ist für beide Gruppen dieselbe):

$$E_j = d_j \, \frac{n_{1j}}{n_j}$$

$$V_j = d_j \, \frac{n_{1j}}{n_j} \left(1 - \frac{n_{1j}}{n_j}\right) \frac{n_j - d_j}{n_j - 1}$$

$$\chi^2 = \frac{\left(\sum_j (d_{1j} - E_j)\right)^2}{\sum_j V_j}, \qquad p = \operatorname{erfc}\!\left(\sqrt{\chi^2 / 2}\right)$$

$\chi^2$ hat unter „kein Unterschied“ näherungsweise einen Freiheitsgrad. Bei $\sum_j V_j = 0$ gibt es keine Statistik (die App meldet es).

**Kaplan–Meier und mittlere Lebenszeit:**

$$\hat S(t) = \prod_{t_j \le t} \left(1 - \frac{d_j}{n_j}\right)$$

$$\hat\mu(\tau) = \int_0^{\tau} \hat S(t)\, dt$$

$$\widehat{\operatorname{Var}}\,\hat\mu(\tau) = \sum_{t_j < \tau} \left(\int_{t_j}^{\tau} \hat S(t)\, dt\right)^2 \frac{d_j}{n_j (n_j - d_j)}$$

$$z = \frac{\hat\mu_B(\tau) - \hat\mu_A(\tau)}{\sqrt{\widehat{\operatorname{Var}}\,\hat\mu_A(\tau) + \widehat{\operatorname{Var}}\,\hat\mu_B(\tau)}}, \qquad |z| > 1{,}96 \text{ heißt Befund (5 \%)}$$

Terme mit $n_j = d_j$ fehlen in der Summe ($\hat S = 0$ danach). Nach der letzten Beobachtung wird $\hat S$ konstant fortgeschrieben.

**Die drei Welten** (Weibull, $S(t) = \exp\!\big(-(t/\lambda)^k\big)$, Form $k$, Skala $\lambda$, Tage):

| Welt | Gruppe A | Gruppe B |
|---|---|---|
| gleich | $k = 1{,}5$, $\lambda = 6$ | $k = 1{,}5$, $\lambda = 6$ |
| proportional | $k = 1{,}5$, $\lambda = 6$ | $k = 1{,}5$, $\lambda = 6 / 1{,}8^{1/1{,}5}$ (Hazard-Verhältnis 1,8) |
| Kreuzung | $k = 2$, $\lambda = 6$ | $k = 0{,}6$, $\lambda = 9{,}2$ (Mediane beide $\lambda (\ln 2)^{1/k}$, rund 5 Tage) |

Die Kurven der Kreuzungswelt schneiden sich dort, wo $(t/6)^2 = (t/9{,}2)^{0{,}6}$ gilt, bei etwa Tag 5.

**Literatur.** Royston, P., Parmar, M. K. B.: *Restricted mean survival time: an alternative to the hazard ratio for the design and analysis of randomized trials with a time-to-event outcome*, BMC Medical Research Methodology 13:152 (2013).
Gelesen über eine Abruf-Zusammenfassung des Volltextes (nicht im PDF gegengelesen, Stand 2026-11-10): Die Hauptanalyse soll mit einem vorab festgelegten τ laufen; die Versuchung, τ nach dem „signifikantesten“ Ergebnis zu wählen, nennen die Autoren selbst, ohne die Niveauinflation zu beziffern.
In ihrer Simulation hat der RMST-Test bei nicht proportionalen Hazards 89,4 bis 91,6 % Trennschärfe gegen 81,2 bis 84,4 % des Log-Rank-Tests (Niveau beider 4,3 bis 5,5 %); ob ihr Szenario sich kreuzende Hazards enthält, ist im gelesenen Text nicht belegt.
Die Zahlen dieser Demo zur Abhängigkeit von τ und zur freien τ-Wahl sind Eigenmessungen ohne Entsprechung in der Quelle.
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zur Reihe: [Überlebenszeit: zensierte Zeiten lesen](https://sebastianhanisch.net/konzepte-ueberlebenszeit.html)."
)
