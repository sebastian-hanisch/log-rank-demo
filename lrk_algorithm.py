"""Verfahren der Demo (numpy und Standardbibliothek): Log-Rank-Tabelle in exakten Brüchen, Permutationstest, Test der mittleren Lebenszeit über
mehrere τ, Fläche zwischen zwei Kaplan–Meier-Kurven und die Studie „wie oft verwirft der Test?“.

Der Kern der Rechnung (Kaplan–Meier, Log-Rank-Statistik, Greenwood-Varianz der Fläche) steht in `lrk_core.py` (Kopie aus der Vorlage der Linie). Hier liegt,
was dieses Stück darüber hinaus zeigt. Jede Regel ist eine eigene Funktion mit expliziten Ein- und Ausgaben (DEMO-PLAYBOOK §1b)."""

import itertools
import math
import re
from fractions import Fraction

import numpy as np

import lrk_constants as C
import lrk_core as K
import lrk_scenario as S
from lrk_core import SurvivalError

# ------------------------------------------------------------------------------------------------ Eingabe von Hand


def parse_group(text: str, name: str) -> tuple[list[float], list[int]]:
    """Liest eine Gruppe aus Text: Zeiten durch Leerzeichen oder Semikolon getrennt, Dezimalkomma oder -punkt, ein „+“ hinter der Zeit (3+) heißt zensiert."""
    tokens = [tok.strip().rstrip(",") for tok in re.split(r"[;\s]+", text.strip()) if tok.strip().rstrip(",")]
    if not tokens:
        raise SurvivalError(f"Gruppe {name}: Es braucht mindestens eine Zeit.")
    times, events = [], []
    for tok in tokens:
        censored = tok.endswith("+")
        body = tok[:-1] if censored else tok
        try:
            value = float(body.replace(",", "."))
        except ValueError:
            raise SurvivalError(f"Gruppe {name}: „{tok}“ ist keine Zahl. Zeiten durch Leerzeichen oder Semikolon trennen, zensierte Zeiten mit + markieren (z. B. 3+).") from None
        times.append(value)
        events.append(0 if censored else 1)
    return times, events


def parse_groups(text_a: str, text_b: str):
    """Beide Gruppen aus Text; gibt (Zeit, Ereignis, Gruppe) zurück und prüft die Daten wie der Kern (Zeiten > 0 und endlich)."""
    ta, ea = parse_group(text_a, "A")
    tb, eb = parse_group(text_b, "B")
    time = ta + tb
    event = ea + eb
    group = [0] * len(ta) + [1] * len(tb)
    K.check_data(time, event)
    return time, event, group


# ------------------------------------------------------------------------------------------------ Log-Rank in Brüchen


def _check_groups(g, shape) -> np.ndarray:
    g = np.asarray(g)
    if g.shape != shape or not np.all(np.isin(g, (0, 1))):
        raise SurvivalError("Die Gruppe muss zu jeder Beobachtung 0 oder 1 sein.")
    if len(set(g.tolist())) < 2:
        raise SurvivalError("Beide Gruppen (A und B) müssen mindestens eine Beobachtung haben.")
    return g


def logrank_table(time, event, group, focus: int = 0) -> dict:
    """Die Log-Rank-Rechnung Zeile für Zeile, in exakten Brüchen (Fraction): zu jeder Ereigniszeit die Zahl im Risiko n, davon in der
    Gruppe `focus` n₁, die Ereignisse d und d₁, erwartet E = d·n₁/n und Varianz V = d·(n₁/n)(1 − n₁/n)(n − d)/(n − 1) (hypergeometrisch, 0 bei n = 1).
    Summen O, E, V und χ² = (O − E)²/V; bei V = 0 ist `chi2` None und `status` „varianz_null“."""
    t, e, _ = K.check_data(time, event)
    g = _check_groups(group, t.shape)
    rows = []
    for x in np.unique(t[e]):
        at_risk = t >= x
        n = int(at_risk.sum())
        n1 = int((at_risk & (g == focus)).sum())
        hit = (t == x) & e
        d = int(hit.sum())
        d1 = int((hit & (g == focus)).sum())
        exp = Fraction(d * n1, n)
        var = Fraction(d * n1 * (n - n1) * (n - d), n * n * (n - 1)) if n > 1 else Fraction(0)
        rows.append({"t": float(x), "n": n, "n1": n1, "d": d, "d1": d1, "E": exp, "V": var, "O_minus_E": d1 - exp})
    obs = sum(r["d1"] for r in rows)
    exp_sum = sum((r["E"] for r in rows), Fraction(0))
    var_sum = sum((r["V"] for r in rows), Fraction(0))
    if var_sum == 0:
        return {"rows": rows, "O": obs, "E": exp_sum, "V": var_sum, "chi2": None, "p": 1.0, "status": "varianz_null", "focus": focus}
    chi2 = (obs - exp_sum) ** 2 / var_sum
    return {"rows": rows, "O": obs, "E": exp_sum, "V": var_sum, "chi2": chi2, "p": K.chi2_sf_1df(float(chi2)), "status": "ok", "focus": focus}


def permutation_pvalue_exact(time, event, group, limit: int = C.HAND_EXACT_LIMIT) -> tuple[float, int]:
    """Exakter Permutations-p-Wert: alle Umordnungen der Gruppenzugehörigkeit (gleiche Gruppengrößen), Anteil mit χ² mindestens so groß wie beobachtet.
    Gibt (p, Zahl der Umordnungen). Mehr als `limit` Umordnungen sind zu viele zum Aufzählen (SurvivalError)."""
    t, e, _ = K.check_data(time, event)
    g = _check_groups(group, t.shape)
    n1 = int((g == 1).sum())
    total = math.comb(t.size, n1)
    if total > limit:
        raise SurvivalError(f"Zu viele Umordnungen zum Aufzählen ({total}, erlaubt {limit}); der exakte Test gilt nur für kleine Beispiele.")
    observed = K.logrank_test(t, e, g)["chi2"]
    count = 0
    for idx in itertools.combinations(range(t.size), n1):
        perm = np.zeros(t.size, dtype=int)
        perm[list(idx)] = 1
        if K.logrank_test(t, e, perm)["chi2"] >= observed * (1.0 - 1e-9) - 1e-12:
            count += 1
    return count / total, total


# ------------------------------------------------------------------------------------------------ Mittlere Lebenszeit über mehrere τ


def km_pair(time, event, group) -> tuple[dict, dict]:
    """Kaplan–Meier-Schätzer beider Gruppen."""
    t, e, _ = K.check_data(time, event)
    g = _check_groups(group, t.shape)
    return K.kaplan_meier(t[g == 0], e[g == 0]), K.kaplan_meier(t[g == 1], e[g == 1])


def rmst_over_taus(time, event, group, taus) -> list[dict]:
    """Differenz der mittleren Lebenszeit (B minus A) mit Greenwood-Standardfehler und z-Test für mehrere τ; die Kaplan–Meier-Kurven werden einmal gebaut.
    Je τ dieselben Felder wie `lrk_core.rmst_difference_test` (diff, se, area0, area1, warnung, z, p, status) plus `tau`."""
    t, e, _ = K.check_data(time, event)
    g = _check_groups(group, t.shape)
    kms = [K.kaplan_meier(t[g == k], e[g == k]) for k in (0, 1)]
    smallest_max = min(float(t[g == 0].max()), float(t[g == 1].max()))
    out = []
    for tau in taus:
        a0, a1 = K.restricted_mean(kms[0], tau), K.restricted_mean(kms[1], tau)
        se = math.sqrt(K.restricted_mean_variance(kms[0], tau) + K.restricted_mean_variance(kms[1], tau))
        row = {"tau": float(tau), "diff": a1 - a0, "se": se, "area0": a0, "area1": a1, "warnung": "tau_ueber_beobachtung" if tau > smallest_max else ""}
        if se <= 0.0:
            row.update({"z": float("nan"), "p": float("nan"), "status": "varianz_null"})
        else:
            z = row["diff"] / se
            row.update({"z": z, "p": math.erfc(abs(z) / math.sqrt(2.0)), "status": "ok"})
        out.append(row)
    return out


def curve_gap(km0: dict, km1: dict, tau: float) -> dict:
    """Die Fläche zwischen den beiden Kaplan–Meier-Treppen bis τ (B minus A), in Stücken zwischen den Ereigniszeiten, mit der ersten Kreuzung der Schätzkurven.
    `t_cross` ist die erste Zeit, ab der die Differenz das umgekehrte Vorzeichen hat wie zu Beginn (None: keine Kreuzung); `area_before` und `area_after` sind die
    Flächen davor und danach, ihre Summe `area_total` ist die Differenz der mittleren Lebenszeit bis τ."""
    if tau <= 0:
        raise SurvivalError("τ muss größer als 0 sein.")
    grid = np.unique(np.concatenate([km0["t"], km1["t"]]))
    grid = grid[grid < tau]
    edges = np.concatenate([[0.0], grid, [tau]])
    left = edges[:-1]
    s0 = np.array([K.survival_at(km0, x) for x in left])
    s1 = np.array([K.survival_at(km1, x) for x in left])
    gap = s1 - s0
    parts = gap * np.diff(edges)
    nonzero = np.where(np.abs(gap) > 1e-12)[0]
    j = None
    if nonzero.size:
        first = np.sign(gap[nonzero[0]])
        opposite = np.where((np.sign(gap) * first < 0) & (np.abs(gap) > 1e-12))[0]
        if opposite.size:
            j = int(opposite[0])
    if j is None:
        before, after, t_cross = float(parts.sum()), 0.0, None
    else:
        before, after, t_cross = float(parts[:j].sum()), float(parts[j:].sum()), float(left[j])
    return {"edges": edges, "s0": s0, "s1": s1, "gap": gap, "t_cross": t_cross, "area_before": before, "area_after": after, "area_total": before + after}


def tau_grid(cmax: float, fracs=C.TAU_FRACS) -> list[float]:
    """Das τ-Raster der Zelle: Anteile des Fensterendes (bei 20 Tagen 3, 5, 8, 10, 15, 20)."""
    return [round(f * cmax, 6) for f in fracs]


def standard_tau(cmax: float) -> float:
    """Das Standard-τ, vor der Auswertung festgelegt: das Ende des Beobachtungsfensters."""
    return round(C.TAU_STANDARD_FRAC * cmax, 6)


def best_tau_by_data(rows: list[dict]) -> dict | None:
    """Die Falle: das τ mit dem größten |z| unter den gerechneten, also nach den Daten gewählt. None, wenn kein τ einen z-Wert hat."""
    ok = [r for r in rows if r["status"] == "ok"]
    return max(ok, key=lambda r: abs(r["z"])) if ok else None


# ------------------------------------------------------------------------------------------------ Studie: wie oft verwirft der Test?


def rejection_study(key: str, n: int, cmax: float, runs: int, seed_base: int, fracs=C.TAU_FRACS) -> dict:
    """`runs` simulierte Studien der Welt `key` (n je Gruppe, Fenster `cmax`); Lauf r benutzt den Zufalls-Seed seed_base + r.
    Gibt Zählungen (keine Raten) zurück: Verwerfen des Log-Rank-Tests (χ² über dem 5-%-Wert), des Tests der mittleren Lebenszeit je τ (|z| über 1,96), des „besten τ nach den Daten“
    (größtes |z| über dem Raster), je τ die Läufe, in denen τ hinter der größten Beobachtungszeit einer Gruppe liegt (`warn`), und Läufe ohne berechenbaren z-Wert."""
    taus = tau_grid(cmax, fracs)
    std = len(taus) - 1
    lr = best = lr_null = diff_n = 0
    diff_sum = 0.0
    rm = [0] * len(taus)
    rm_na = [0] * len(taus)
    warn = [0] * len(taus)
    for r in range(runs):
        t, e, g = S.simulate(key, n, cmax, seed_base + r)
        res = K.logrank_test(t, e, g)
        lr += res["chi2"] > C.CHI2_CRIT
        lr_null += res["status"] != "ok"
        rows = rmst_over_taus(t, e, g, taus)
        zs = []
        for i, row in enumerate(rows):
            if row["status"] == "ok":
                zs.append(abs(row["z"]))
                rm[i] += abs(row["z"]) > C.Z_CRIT
            else:
                zs.append(0.0)
                rm_na[i] += 1
        best += max(zs) > C.Z_CRIT
        for i, row in enumerate(rows):
            warn[i] += row["warnung"] != ""
        diff_sum += rows[std]["diff"]
        diff_n += 1
    return {"scenario": key, "n": n, "c": cmax, "runs": runs, "seed_base": seed_base, "taus": taus, "logrank": int(lr), "logrank_na": int(lr_null),
            "rmst": [int(x) for x in rm], "rmst_na": rm_na, "best_tau": int(best), "warn": warn, "diff_standard_mean": diff_sum / diff_n}
