"""Konstanten: Regler-Grenzen, feste Annahmen, Farben und Presets."""

# --- Welten (siehe lrk_scenario.py) -------------------------------------------------------------------------------------------------------
HR_PROP = 1.8                                   # Hazard-Verhältnis der proportionalen Welt (Gruppe B gegen A)
SHAPE_A_PROP, SCALE_A_PROP = 1.5, 6.0           # gleiche und proportionale Welt: Weibull-Form und -Skala der Gruppe A
SHAPE_CROSS_A, SCALE_CROSS_A = 2.0, 6.0         # Kreuzung: Gruppe A (wachsendes Hazard) ...
SHAPE_CROSS_B, SCALE_CROSS_B = 0.6, 9.2         # ... Gruppe B (fallendes Hazard), beide Mediane rund 5 Tage

# --- Regler ---------------------------------------------------------------------------------------------------------------------------
# Die Raster stehen fest, weil die Verwerfensraten (Experiment 2 und 4) zu genau diesen Zellen vorab gerechnet sind (tools/measure_logrank.py).
N_GRID = (30, 50, 100, 200)                     # Container je Gruppe
C_GRID = (10, 20, 40)                           # Obergrenze der Zensierzeit = Ende des Beobachtungsfensters (Tage)
DEFAULT_N, DEFAULT_C = 100, 20
SEED_MAX, DEFAULT_SEED = 999999, 15
DEFAULT_SCENARIO = "kreuzung"
TAU_FRACS = (0.15, 0.25, 0.4, 0.5, 0.75, 1.0)   # τ-Raster als Anteil des Fensterendes; bei 20 Tagen: 3, 5, 8, 10, 15, 20 Tage
TAU_STANDARD_FRAC = 1.0                         # Standard-τ, VOR der Auswertung festgelegt: das Ende des Beobachtungsfensters
TAU_MIN = 1.0

# --- Messung (tools/measure_logrank.py -> tools/messung_logrank.json) --------------------------------------------------------------------
RUNS = 1000                                     # Läufe je Zelle; Fehler einer Rate bei 5 %: rund 0,7 Prozentpunkte, bei 50 %: rund 1,6
RUNS_CHECK = 2000                               # Gegenprobe der Standardzelle mit anderen Zufalls-Seeds
SEED_BASE = 20000                               # Lauf r der Zelle benutzt den Zufalls-Seed SEED_BASE + r
SEED_BASE_CHECK = 90000
Z_CRIT, CHI2_CRIT = 1.959964, 3.841459          # 5-%-Niveau (zweiseitig)

# --- Handbeispiel ---------------------------------------------------------------------------------------------------------------------
HAND_A, HAND_B = "1 3 5", "2 4 6"
HAND_EXACT_LIMIT = 2000                         # so viele Umordnungen zählt der exakte Permutationstest höchstens auf

COLOR_A = "#2F6B65"
COLOR_B = "#C0642B"
COLOR_GAP_POS = "rgba(192,100,43,0.28)"
COLOR_GAP_NEG = "rgba(47,107,101,0.28)"
COLOR_LINE = "#4c78a8"

SCENARIO_ORDER = ("gleich", "proportional", "kreuzung")

PRESETS = {
    "Kreuzung (Standard)": {"scenario": "kreuzung", "n": DEFAULT_N, "c": DEFAULT_C, "seed": DEFAULT_SEED},
    "Proportional": {"scenario": "proportional", "n": DEFAULT_N, "c": DEFAULT_C, "seed": DEFAULT_SEED},
    "Gleiche Gruppen": {"scenario": "gleich", "n": DEFAULT_N, "c": DEFAULT_C, "seed": DEFAULT_SEED},
    "Kleine Stichprobe": {"scenario": "kreuzung", "n": 30, "c": DEFAULT_C, "seed": DEFAULT_SEED},
    "Kurzes Fenster": {"scenario": "kreuzung", "n": DEFAULT_N, "c": 10, "seed": DEFAULT_SEED},
}
PRESET_HELP = {
    "Kreuzung (Standard)": "Gruppe A mit wachsendem, Gruppe B mit fallendem Hazard, beide Mediane rund 5 Tage: die Kurven kreuzen sich. 100 Container je Gruppe, Fenster 20 Tage.",
    "Proportional": "Gruppe B hat zu jeder Zeit das 1,8-fache Hazard von A: die wahren Kurven kreuzen sich nie (die geschätzten können es durch den Zufall). 100 Container je Gruppe, Fenster 20 Tage.",
    "Gleiche Gruppen": "Beide Gruppen aus derselben Verteilung: hier gibt es nichts zu finden, jedes Ergebnis ist Zufall.",
    "Kleine Stichprobe": "Kreuzung mit nur 30 Containern je Gruppe, Fenster 20 Tage.",
    "Kurzes Fenster": "Kreuzung mit einem Beobachtungsfenster von nur 10 Tagen; das Standard-τ liegt dann bei 10 Tagen statt 20.",
}
