"""Kernrechnung von log-rank-demo: Kopie des gemeinsamen Kerns uz_core.py der Überlebenszeit-Linie, Stand 2026-11-10.

Kopiert sind nur die Teile, die dieses Stück braucht (SplitMix64, Eingabeprüfung, Kaplan–Meier, mittlere Lebenszeit mit Greenwood-Varianz,
Log-Rank-Test, Test der Differenz der mittleren Lebenszeit); der Rest der Vorlage (Weibull, Cox, Aalen–Johansen, Schoenfeld) und ihre Tests fehlen hier.
Gegen unabhängige Bruch-Implementierungen geprüft (Orakel A1 der Planung); die dort gefundenen Randfälle sind behoben:
  * Eingabeprüfung (Zeiten > 0, Eintritt < Zeit, Ereignis 0/1), verständliche Fehlermeldung statt stiller Zahlen;
  * kein Schutzterm unter Wurzeln; Varianz 0 meldet sich als Status.

Konventionen: Risikomenge bei t = {i : Eintritt_i < t <= Zeit_i}; bei gleicher Zeit zählt das Ereignis vor der Zensierung (Zensierte bleiben im
Risiko). Zensierung gilt als unabhängig vom Ereignis (siehe die Stücke der Linie, die diese Annahme aufheben).
"""
from __future__ import annotations

import math

import numpy as np

# ------------------------------------------------------------------------------------------------ Zufall

_MASK = (1 << 64) - 1
_GAMMA = 0x9E3779B97F4A7C15
_M1 = 0xBF58476D1CE4E5B9
_M2 = 0x94D049BB133111EB


class SplitMix64:
    """SplitMix64-Strom (Steele, Lea, Flood 2014). Ausgabe k hängt nur von (Seed, k) ab: plattform- und versionsunabhängig.
    Alle Verteilungen sind hier selbst aus Gleichverteilten gebaut (nie numpy-Verteilungen, deren Algorithmen sich zwischen Versionen ändern)."""

    def __init__(self, seed: int):
        self.state = int(seed) & _MASK

    def u64(self, size: int) -> np.ndarray:
        idx = np.arange(1, size + 1, dtype=np.uint64)
        with np.errstate(over="ignore"):
            z = np.uint64(self.state) + idx * np.uint64(_GAMMA)
            z = (z ^ (z >> np.uint64(30))) * np.uint64(_M1)
            z = (z ^ (z >> np.uint64(27))) * np.uint64(_M2)
            z = z ^ (z >> np.uint64(31))
        self.state = (self.state + size * _GAMMA) & _MASK
        return z

    def uniform(self, size: int) -> np.ndarray:
        """Gleichverteilt in [0, 1) mit 53 Bit."""
        return (self.u64(size) >> np.uint64(11)).astype(np.float64) * (1.0 / (1 << 53))

    def normal(self, size: int) -> np.ndarray:
        """Standardnormal (Box-Muller, nur der Kosinus-Zweig); verbraucht 2·size Gleichverteilte."""
        u1 = self.uniform(size)
        u2 = self.uniform(size)
        return np.sqrt(-2.0 * np.log1p(-u1)) * np.cos(2.0 * np.pi * u2)

    def exponential(self, size: int) -> np.ndarray:
        """Exponentialverteilt mit Mittel 1 (Inversion)."""
        return -np.log1p(-self.uniform(size))

    def lognormal(self, size: int, median: float, sigma: float) -> np.ndarray:
        """Lognormal mit gegebenem Median und σ der Log-Skala."""
        return median * np.exp(sigma * self.normal(size))

    def weibull(self, size: int, shape: float, scale: float) -> np.ndarray:
        """Weibull mit Form k und Skala λ, S(t) = exp(−(t/λ)^k) (Inversion)."""
        return scale * self.exponential(size) ** (1.0 / shape)


def chi2_sf_1df(x: float) -> float:
    """Überlebensfunktion der χ²-Verteilung mit einem Freiheitsgrad (p-Wert)."""
    return math.erfc(math.sqrt(max(x, 0.0) / 2.0))


# ------------------------------------------------------------------------------------------------ Eingabeprüfung


class SurvivalError(ValueError):
    """Ungültige Eingabe (verständliche Meldung für die App)."""


def check_data(time, event, entry=None):
    """Prüft und wandelt in float-/bool-Arrays. Zeiten > 0 und endlich, Ereignis 0/1, Eintritt >= 0 und < Zeit (für jede Zeile)."""
    t = np.asarray(time, dtype=float)
    if t.ndim != 1 or t.size == 0:
        raise SurvivalError("Es braucht mindestens eine Beobachtung (eindimensionale Liste der Zeiten).")
    e_raw = np.asarray(event)
    if e_raw.shape != t.shape:
        raise SurvivalError("Zeiten und Ereignisse müssen gleich viele Einträge haben.")
    if not np.all(np.isfinite(t)) or np.any(t <= 0):
        raise SurvivalError("Alle Zeiten müssen endlich und größer als 0 sein.")
    if not np.all(np.isin(e_raw, (0, 1, False, True))):
        raise SurvivalError("Das Ereignis muss 0 (zensiert) oder 1 (Ereignis) sein.")
    e = e_raw.astype(bool)
    if entry is None:
        en = np.zeros_like(t)
    else:
        en = np.asarray(entry, dtype=float)
        if en.shape != t.shape or not np.all(np.isfinite(en)) or np.any(en < 0):
            raise SurvivalError("Der Eintritt muss zu jeder Beobachtung angegeben werden, endlich und nicht negativ sein.")
        bad = np.where(en >= t)[0]
        if bad.size:
            raise SurvivalError(f"Der Eintritt muss vor der Zeit liegen (Beobachtung {int(bad[0]) + 1}: Eintritt {en[bad[0]]:g} ≥ Zeit {t[bad[0]]:g}).")
    return t, e, en


# ------------------------------------------------------------------------------------------------ Kaplan–Meier


def kaplan_meier(time, event, entry=None) -> dict:
    """Kaplan–Meier-Schätzer mit verzögertem Eintritt. Gibt Arrays je Ereigniszeit zurück:
    t, n (im Risiko), d (Ereignisse), s (Überleben nach t), gw (Greenwood-Summe Σ d/(n(n−d)), Terme mit n = d fehlen: dort ist s = 0).
    """
    t, e, en = check_data(time, event, entry)
    ts = np.unique(t[e])
    ts_sorted = np.sort(t)
    en_sorted = np.sort(en)
    n = np.searchsorted(en_sorted, ts, side="left") - np.searchsorted(ts_sorted, ts, side="left")  # #(Eintritt < t) − #(Zeit < t)
    d = np.array([np.sum((t == x) & e) for x in ts], dtype=float) if ts.size else np.zeros(0)
    n = n.astype(float)
    if np.any(n < d):
        raise SurvivalError("Interner Fehler: mehr Ereignisse als Beobachtungen im Risiko.")
    s = np.cumprod(1.0 - d / n) if ts.size else np.zeros(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(n > d, d / (n * (n - d)), 0.0)
    return {"t": ts, "n": n, "d": d, "s": s, "gw": np.cumsum(terms), "n_obs": int(t.size)}


def _index_at(km: dict, x: float) -> int:
    return int(np.searchsorted(km["t"], x, side="right")) - 1


def survival_at(km: dict, x: float) -> float:
    """Ŝ(x); vor der ersten Ereigniszeit 1."""
    i = _index_at(km, x)
    return 1.0 if i < 0 else float(km["s"][i])


def quantile(km: dict, q: float) -> float:
    """Kleinste Ereigniszeit mit Ŝ ≤ 1 − q; nan, wenn die Kurve das Niveau nicht erreicht („nicht schätzbar“)."""
    hit = np.where(km["s"] <= 1.0 - q + 1e-12)[0]
    return float(km["t"][hit[0]]) if hit.size else float("nan")


def restricted_mean(km: dict, tau: float) -> float:
    """Mittlere Lebenszeit bis tau: Fläche unter der KM-Treppe (S = 1 bis zur ersten Ereigniszeit; nach der letzten Beobachtung konstant fortgesetzt)."""
    if tau <= 0:
        raise SurvivalError("τ muss größer als 0 sein.")
    t, s = km["t"], km["s"]
    sel = t < tau
    edges = np.concatenate([[0.0], t[sel], [tau]])
    levels = np.concatenate([[1.0], s[sel]])
    return float(np.sum(levels * np.diff(edges)))


def restricted_mean_variance(km: dict, tau: float) -> float:
    """Greenwood-Varianz der Fläche: Σ_i (∫_{t_i}^{τ} Ŝ)² d_i/(n_i(n_i − d_i)) über Ereigniszeiten t_i < τ (Terme mit n = d fehlen)."""
    t, s, n, d = km["t"], km["s"], km["n"], km["d"]
    sel = t < tau
    edges = np.concatenate([[0.0], t[sel], [tau]])
    levels = np.concatenate([[1.0], s[sel]])
    seg = levels * np.diff(edges)
    rest = np.cumsum(seg[::-1])[::-1]  # Fläche ab Segmentbeginn
    a = rest[1:] if rest.size > 1 else np.zeros(0)
    ns, ds = n[sel], d[sel]
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(ns > ds, a**2 * ds / (ns * (ns - ds)), 0.0)
    return float(np.sum(terms))


# ------------------------------------------------------------------------------------------------ Vergleich zweier Gruppen


def logrank_test(time, event, group, entry=None) -> dict:
    """Log-Rank-Test für zwei Gruppen (group 0/1), hypergeometrische Varianz, χ² mit 1 Freiheitsgrad.
    Gibt observed, expected (Gruppe 1), variance, chi2, p. Bei Varianz 0 (alle gleichzeitig, eine Gruppe leer) ist chi2 = 0 und `status` = „varianz_null“."""
    t, e, en = check_data(time, event, entry)
    g = np.asarray(group)
    if g.shape != t.shape or not np.all(np.isin(g, (0, 1))):
        raise SurvivalError("Die Gruppe muss zu jeder Beobachtung 0 oder 1 sein.")
    ts = np.unique(t[e])
    obs = exp = var = 0.0
    for x in ts:
        at_risk = (en < x) & (t >= x)
        n = float(at_risk.sum())
        n1 = float((at_risk & (g == 1)).sum())
        ev = (t == x) & e
        d = float(ev.sum())
        d1 = float((ev & (g == 1)).sum())
        obs += d1
        exp += d * n1 / n
        if n > 1:
            var += d * (n1 / n) * (1 - n1 / n) * (n - d) / (n - 1)
    if var <= 0.0:
        return {"observed": obs, "expected": exp, "variance": 0.0, "chi2": 0.0, "p": 1.0, "status": "varianz_null"}
    chi2 = (obs - exp) ** 2 / var
    return {"observed": obs, "expected": exp, "variance": var, "chi2": chi2, "p": chi2_sf_1df(chi2), "status": "ok"}


def rmst_difference_test(time, event, group, tau: float) -> dict:
    """Differenz der mittleren Lebenszeit bis τ (Gruppe 1 minus Gruppe 0) mit Greenwood-Standardfehler und z-Test.
    `warnung` = „tau_ueber_beobachtung“, wenn τ hinter der größten Beobachtungszeit einer Gruppe liegt (dann ist die Fläche dort fortgeschrieben, nicht beobachtet).
    Ist der Standardfehler 0, bleiben z und p nan und `status` = „varianz_null“ (kein Schutzterm)."""
    t, e, _ = check_data(time, event)
    g = np.asarray(group)
    if g.shape != t.shape or not np.all(np.isin(g, (0, 1))) or len(set(g.tolist())) < 2:
        raise SurvivalError("Beide Gruppen (0 und 1) müssen vorkommen.")
    areas, vars_, maxima = [], [], []
    for k in (0, 1):
        m = g == k
        km = kaplan_meier(t[m], e[m])
        areas.append(restricted_mean(km, tau))
        vars_.append(restricted_mean_variance(km, tau))
        maxima.append(float(t[m].max()))
    diff = areas[1] - areas[0]
    se = math.sqrt(vars_[0] + vars_[1])
    out = {"diff": diff, "se": se, "area0": areas[0], "area1": areas[1], "warnung": "tau_ueber_beobachtung" if tau > min(maxima) else ""}
    if se <= 0.0:
        out.update({"z": float("nan"), "p": float("nan"), "status": "varianz_null"})
    else:
        z = diff / se
        out.update({"z": z, "p": math.erfc(abs(z) / math.sqrt(2.0)), "status": "ok"})
    return out
