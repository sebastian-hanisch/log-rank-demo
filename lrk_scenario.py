"""Die Welten der Demo: zwei Gruppen von Containern, Zeit bis zur Abholung (Weibull), Zensierung durch das Beobachtungsfenster.

Alle Zufallszahlen kommen aus `SplitMix64` (lrk_core): derselbe Zufalls-Seed gibt auf jeder Plattform dieselben Daten.
Die Weibull-Wahl hat einen Grund: Mit ihr lassen sich die Hazards der Gruppen in geschlossener Form festlegen (gleich, proportional, sich kreuzend).
Das ist eine andere Welt als die lognormale Verweilzeit der übrigen Linie (Median 4 Tage, σ = 0,9)."""

from dataclasses import dataclass

import numpy as np

import lrk_constants as C
from lrk_core import SplitMix64


@dataclass(frozen=True)
class Scenario:
    key: str
    label: str
    shape_a: float
    scale_a: float
    shape_b: float
    scale_b: float
    note: str


SCENARIOS = {
    "gleich": Scenario("gleich", "Gleiche Gruppen", C.SHAPE_A_PROP, C.SCALE_A_PROP, C.SHAPE_A_PROP, C.SCALE_A_PROP,
                       "beide Gruppen aus derselben Weibull-Verteilung (Form 1,5, Skala 6): es gibt keinen Unterschied zu finden"),
    "proportional": Scenario("proportional", "Proportional, Hazard-Verhältnis 1,8", C.SHAPE_A_PROP, C.SCALE_A_PROP, C.SHAPE_A_PROP, C.SCALE_A_PROP / C.HR_PROP ** (1.0 / C.SHAPE_A_PROP),
                             "gleiche Form 1,5, Gruppe B hat zu jeder Zeit das 1,8-fache Hazard von Gruppe A"),
    "kreuzung": Scenario("kreuzung", "Kreuzung bei gleichem Median", C.SHAPE_CROSS_A, C.SCALE_CROSS_A, C.SHAPE_CROSS_B, C.SCALE_CROSS_B,
                         "Weibull-Formen 2 (Gruppe A) und 0,6 (Gruppe B), Skalen 6 und 9,2: beide Mediane rund 5 Tage, die Kurven kreuzen sich bei etwa Tag 5"),
}


def scenario(key: str) -> Scenario:
    if key not in SCENARIOS:
        raise KeyError(f"unbekanntes Szenario {key!r}; erlaubt: {', '.join(SCENARIOS)}")
    return SCENARIOS[key]


def simulate(key: str, n: int, cmax: float, seed: int):
    """n Container je Gruppe. Zensierung gleichverteilt auf (0, cmax) und unabhängig vom Ereignis.
    Gibt (Zeit, Ereignis, Gruppe) zurück; Gruppe 0 = A, 1 = B; Ereignis True = Abholung beobachtet, False = bis zum Zensierzeitpunkt noch nicht abgeholt."""
    if n < 1 or cmax <= 0:
        raise ValueError("n muss mindestens 1 sein und das Beobachtungsfenster größer als 0.")
    s = scenario(key)
    rng = SplitMix64(seed)
    ta = np.maximum(rng.weibull(n, s.shape_a, s.scale_a), 1e-9)
    tb = np.maximum(rng.weibull(n, s.shape_b, s.scale_b), 1e-9)
    cens = np.maximum(rng.uniform(2 * n) * cmax, 1e-9)
    t = np.concatenate([ta, tb])
    return np.minimum(t, cens), t <= cens, np.concatenate([np.zeros(n, dtype=int), np.ones(n, dtype=int)])


def weibull_survival(t, shape: float, scale: float):
    return np.exp(-((np.asarray(t, dtype=float) / scale) ** shape))


def true_rmst(shape: float, scale: float, tau: float, points: int = 40001) -> float:
    """Wahre mittlere Lebenszeit bis τ: Fläche unter S(t) = exp(−(t/λ)^k), numerisch (Trapezregel auf 40 001 Punkten)."""
    t = np.linspace(0.0, tau, points)
    s = weibull_survival(t, shape, scale)
    return float(np.sum((s[1:] + s[:-1]) * np.diff(t)) / 2.0)


def true_rmst_pair(key: str, tau: float) -> tuple[float, float]:
    s = scenario(key)
    return true_rmst(s.shape_a, s.scale_a, tau), true_rmst(s.shape_b, s.scale_b, tau)


def true_median(shape: float, scale: float) -> float:
    return scale * np.log(2.0) ** (1.0 / shape)
