"""Orakel-Tests (DEMO-PLAYBOOK §12, ORACLE-PLAYBOOK §2): Log-Rank-Test und Test der mittleren Lebenszeit gegen UNABHÄNGIGE Rechenwege.

Kein Orakel benutzt `lrk_core.py` oder `lrk_algorithm.py` zum Rechnen; gerechnet wird mit reinen Python-Schleifen und exakten Brüchen (`fractions`), mit der
Cox-Score-Darstellung des Log-Rank-Tests (ohne Gleichstände), mit allen Umordnungen der Gruppenzugehörigkeit (exakt und als Zufallsstichprobe), mit der unvollständigen
Gammafunktion (wahre Flächen), mit scipy (p-Werte, `scipy.stats.logrank`) und mit einer Simulation (Standardfehler der Fläche gegen die Streuung über Stichproben).

Bruch-Orakel: Zeiten als ganze Zahlen (Gleichstände gewollt), damit die Brüche exakt sind."""

import itertools
import math
from fractions import Fraction as F

import numpy as np
import pytest

import lrk_algorithm as A
import lrk_core as K
import lrk_scenario as S

# ------------------------------------------------------------------------------------------------ die Orakel (reines Python, Brüche)


def oracle_logrank(time, event, group, focus=1):
    """Beobachtet, erwartet, Varianz der Gruppe `focus` als Brüche: zu jeder Ereigniszeit die Risikomenge einzeln aus der Liste gebildet."""
    obs = exp = var = F(0)
    for x in sorted({t for t, e in zip(time, event) if e}):
        risk = [i for i in range(len(time)) if time[i] >= x]
        n = len(risk)
        n1 = sum(1 for i in risk if group[i] == focus)
        hit = [i for i in range(len(time)) if time[i] == x and event[i]]
        d = len(hit)
        d1 = sum(1 for i in hit if group[i] == focus)
        obs += d1
        exp += F(d * n1, n)
        if n > 1:
            var += F(d * n1 * (n - n1) * (n - d), n * n * (n - 1))
    return obs, exp, var


def oracle_chi2(time, event, group):
    o, e, v = oracle_logrank(time, event, group)
    return None if v == 0 else (o - e) ** 2 / v


def oracle_cox_score_chi2(time, event, group):
    """Log-Rank als Score-Test der Cox-Likelihood bei β = 0 (nur ohne Gleichstände): U = Σ (x_k − p_k), I = Σ p_k (1 − p_k), p_k Anteil der Gruppe 1 im Risiko."""
    order = sorted(range(len(time)), key=lambda i: time[i])
    u = info = 0.0
    for pos, i in enumerate(order):
        if not event[i]:
            continue
        risk = order[pos:]
        p = sum(group[j] for j in risk) / len(risk)
        u += group[i] - p
        info += p * (1 - p)
    return None if info == 0 else u * u / info


def oracle_km(time, event):
    """(t, n, d, S) je Ereigniszeit als Brüche."""
    out, s = [], F(1)
    for x in sorted({t for t, e in zip(time, event) if e}):
        n = sum(1 for t in time if t >= x)
        d = sum(1 for t, e in zip(time, event) if t == x and e)
        s *= F(n - d, n)
        out.append((x, n, d, s))
    return out


def _pieces(km, tau):
    pts = [(F(0), F(1))] + [(F(x), s) for x, _, _, s in km if x < tau]
    ends = [p[0] for p in pts[1:]] + [F(tau)]
    return [(x, s, end - x) for (x, s), end in zip(pts, ends)]


def oracle_area(km, tau):
    return sum((s * w for _, s, w in _pieces(km, tau)), F(0))


def oracle_area_variance(km, tau):
    """Greenwood-Varianz der Fläche als Doppelsumme: Σ_j (Σ_{i>j} S_i · Breite_i)² · d_j / (n_j (n_j − d_j))."""
    pieces = _pieces(km, tau)
    var = F(0)
    j = 0
    for x, n, d, _ in km:
        if x >= tau:
            break
        j += 1
        tail = sum((s * w for _, s, w in pieces[j:]), F(0))
        if n > d:
            var += tail * tail * F(d, n * (n - d))
    return var


def _random_data(rng, n, ties=True, censor=0.3, groups=True):
    t = [int(x) for x in rng.integers(1, 40, n)] if ties else [float(x) for x in rng.random(n) * 40 + 0.001]
    e = [int(x) for x in (rng.random(n) > censor)]
    g = [int(x) for x in (rng.random(n) < 0.5)] if groups else [0] * n
    return t, e, g


# ------------------------------------------------------------------------------------------------ Log-Rank


def test_logrank_gegen_bruch_orakel_mit_gleichstaenden_und_zensierung():
    rng = np.random.default_rng(1)
    checked = 0
    for _ in range(120):
        n = int(rng.integers(4, 30))
        t, e, g = _random_data(rng, n)
        if len(set(g)) < 2:
            continue
        o, ex, v = oracle_logrank(t, e, g)
        tab = A.logrank_table(t, e, g, focus=1)
        assert (tab["O"], tab["E"], tab["V"]) == (o, ex, v)  # exakt (Brüche gegen Brüche)
        core = K.logrank_test(t, e, g)
        if v == 0:
            assert core["status"] == "varianz_null"
        else:
            assert core["chi2"] == pytest.approx(float((o - ex) ** 2 / v), rel=1e-12, abs=1e-12)
        checked += 1
    assert checked >= 100


def test_logrank_gegen_cox_score_darstellung_ohne_gleichstaende():
    rng = np.random.default_rng(2)
    for _ in range(80):
        n = int(rng.integers(6, 40))
        t, e, g = _random_data(rng, n, ties=False)
        if len(set(g)) < 2 or not any(e):
            continue
        want = oracle_cox_score_chi2(t, e, g)
        got = K.logrank_test(t, e, g)
        if want is None:
            assert got["status"] == "varianz_null"
        else:
            assert got["chi2"] == pytest.approx(want, rel=1e-9, abs=1e-12)


def test_logrank_handbeispiel_gegen_orakel_und_handwerte(hand):
    t, e, g = hand
    o, ex, v = oracle_logrank(t, e, g, focus=0)
    assert (o, ex, v) == (3, F(67, 30), F(1091, 900)) and (o - ex) ** 2 / v == F(529, 1091)


def test_logrank_gegen_scipy_logrank():
    stats = pytest.importorskip("scipy.stats")
    if not hasattr(stats, "logrank") or not hasattr(stats, "CensoredData"):
        pytest.skip("scipy ohne stats.logrank")
    rng = np.random.default_rng(3)
    done = 0
    for _ in range(25):
        n = int(rng.integers(10, 40))
        t, e, g = _random_data(rng, n, ties=False)
        if min(sum(1 for x in g if x == 0), sum(1 for x in g if x == 1)) < 3 or sum(e) < 3:
            continue
        x = stats.CensoredData(uncensored=[ti for ti, ei, gi in zip(t, e, g) if gi == 0 and ei], right=[ti for ti, ei, gi in zip(t, e, g) if gi == 0 and not ei])
        y = stats.CensoredData(uncensored=[ti for ti, ei, gi in zip(t, e, g) if gi == 1 and ei], right=[ti for ti, ei, gi in zip(t, e, g) if gi == 1 and not ei])
        ref = stats.logrank(x, y)
        mine = K.logrank_test(t, e, g)
        assert mine["p"] == pytest.approx(ref.pvalue, rel=1e-6, abs=1e-9)
        done += 1
    assert done >= 10


def test_p_wert_gegen_scipy_chi2():
    stats = pytest.importorskip("scipy.stats")
    for x in (0.0, 0.1, 0.485, 1.0, 3.841459, 7.5, 20.0):
        assert K.chi2_sf_1df(x) == pytest.approx(stats.chi2.sf(x, 1), rel=1e-9, abs=1e-14)


# ------------------------------------------------------------------------------------------------ Permutationsverteilung


def _exact_permutation_p(t, e, g):
    observed = oracle_chi2(t, e, g)
    n1 = sum(g)
    count = total = 0
    for idx in itertools.combinations(range(len(t)), n1):
        perm = [1 if i in idx else 0 for i in range(len(t))]
        chi = oracle_chi2(t, e, perm)
        total += 1
        count += 1 if (chi is not None and chi >= observed) else 0
    return F(count, total), count, total


def test_exakter_permutationstest_handbeispiel_zwoelf_von_zwanzig(hand):
    t, e, g = hand
    p, count, total = _exact_permutation_p(t, e, g)
    assert (count, total) == (12, 20) and p == F(3, 5)
    assert A.permutation_pvalue_exact(t, e, g) == (pytest.approx(0.6, abs=1e-12), 20)


def test_exakter_permutationstest_gegen_bruch_aufzaehlung_mit_zensierung():
    rng = np.random.default_rng(4)
    done = 0
    for _ in range(40):
        n = int(rng.integers(5, 10))
        t, e, g = _random_data(rng, n, ties=True, censor=0.35)
        if min(sum(g), n - sum(g)) < 1 or not any(e) or oracle_chi2(t, e, g) is None:
            continue
        want, _, total = _exact_permutation_p(t, e, g)
        p, n_perm = A.permutation_pvalue_exact(t, e, g)
        assert n_perm == total and p == pytest.approx(float(want), abs=1e-12)
        done += 1
    assert done >= 20


def test_extreme_trennung_hat_zwei_von_siebzig_umordnungen(hand):
    p, count, total = _exact_permutation_p([1, 2, 3, 4, 5, 6, 7, 8], [1] * 8, [0, 0, 0, 0, 1, 1, 1, 1])
    assert (count, total) == (2, 70) and p == F(1, 35)


def test_chi2_naeherung_liegt_bei_20_je_gruppe_nahe_an_der_permutationsverteilung():
    """Zufällige Umordnungen (2000 je Datensatz, Float-Orakel) gegen den p-Wert der χ²-Näherung: Abstand höchstens 0,05 (Monte-Carlo-Fehler rund 0,011)."""
    rng = np.random.default_rng(5)
    for _ in range(8):
        t, e, g = _random_data(rng, 40, ties=False, censor=0.3)
        observed = oracle_cox_score_chi2(t, e, g)
        order = np.argsort(t)
        t_s, e_s = np.array(t)[order], np.array(e)[order]
        g_s = np.array(g)[order]
        count = 0
        draws = 2000
        for _ in range(draws):
            perm = rng.permutation(g_s)
            u = info = 0.0
            tail = float(perm.sum())
            m = len(perm)
            for k in range(m):
                if e_s[k]:
                    p = tail / (m - k)
                    u += perm[k] - p
                    info += p * (1 - p)
                tail -= perm[k]
            count += (u * u / info) >= observed
        assert abs(count / draws - K.chi2_sf_1df(observed)) < 0.05


# ------------------------------------------------------------------------------------------------ Kaplan–Meier, mittlere Lebenszeit, Varianz


def test_kaplan_meier_und_flaeche_gegen_bruch_orakel():
    rng = np.random.default_rng(6)
    for _ in range(80):
        n = int(rng.integers(3, 40))
        t, e, _ = _random_data(rng, n, groups=False)
        km = K.kaplan_meier(t, e)
        want = oracle_km(t, e)
        assert km["t"].tolist() == [float(x[0]) for x in want]
        assert km["s"].tolist() == pytest.approx([float(x[3]) for x in want], abs=1e-14)
        for tau in (3.0, 10.5, 25.0, 60.0):
            assert K.restricted_mean(km, tau) == pytest.approx(float(oracle_area(want, F(tau))), rel=1e-12, abs=1e-12)


def test_flaeche_gegen_numerische_integration_der_treppe():
    """Die Fläche bis τ als Mittelpunktsregel auf 4000 Punkten über die Orakel-Treppe (Produkt über alle Ereigniszeiten bis x)."""
    rng = np.random.default_rng(7)
    for _ in range(6):
        t, e, _ = _random_data(rng, 25)
        want = oracle_km(t, e)
        tau, m = 30.0, 4000
        xs = (np.arange(m) + 0.5) / m * tau
        s = np.array([float(next((st for x, _, _, st in reversed(want) if x <= xv), F(1))) for xv in xs])
        assert K.restricted_mean(K.kaplan_meier(t, e), tau) == pytest.approx(float(np.sum(s) * tau / m), abs=0.05)


def test_greenwood_varianz_der_flaeche_gegen_bruch_orakel():
    rng = np.random.default_rng(8)
    for _ in range(80):
        n = int(rng.integers(3, 40))
        t, e, _ = _random_data(rng, n, groups=False)
        km = K.kaplan_meier(t, e)
        want = oracle_km(t, e)
        for tau in (2.0, 12.5, 25.0, 60.0):
            assert K.restricted_mean_variance(km, tau) == pytest.approx(float(oracle_area_variance(want, F(tau))), rel=1e-10, abs=1e-14)


def test_standardfehler_der_flaeche_gegen_die_streuung_ueber_simulierte_stichproben():
    """300 simulierte Stichproben einer Gruppe (Weibull 1,5/6, Fenster 20, n = 100, τ = 10): Standardabweichung der Flächen gegen die Wurzel des Mittels der Greenwood-Varianzen (Abstand höchstens 15 %)."""
    areas, variances = [], []
    for seed in range(300):
        t, e, g = S.simulate("gleich", 100, 20, 1000 + seed)
        km = K.kaplan_meier(t[g == 0], e[g == 0])
        areas.append(K.restricted_mean(km, 10.0))
        variances.append(K.restricted_mean_variance(km, 10.0))
    sd, mean_se = float(np.std(areas, ddof=1)), math.sqrt(float(np.mean(variances)))
    assert mean_se == pytest.approx(sd, rel=0.15)


def test_rmst_p_wert_gegen_scipy_normalverteilung():
    stats = pytest.importorskip("scipy.stats")
    t, e, g = S.simulate("kreuzung", 80, 20, 11)
    row = A.rmst_over_taus(t, e, g, [8.0])[0]
    assert row["p"] == pytest.approx(2 * stats.norm.sf(abs(row["z"])), rel=1e-9)


def test_rmst_differenz_und_z_wert_gegen_bruch_orakel():
    rng = np.random.default_rng(9)
    for _ in range(40):
        n = int(rng.integers(6, 30))
        t, e, g = _random_data(rng, n)
        if len(set(g)) < 2:
            continue
        km0 = oracle_km([x for x, gi in zip(t, g) if gi == 0], [ei for ei, gi in zip(e, g) if gi == 0])
        km1 = oracle_km([x for x, gi in zip(t, g) if gi == 1], [ei for ei, gi in zip(e, g) if gi == 1])
        tau = F(15)
        diff = oracle_area(km1, tau) - oracle_area(km0, tau)
        var = oracle_area_variance(km0, tau) + oracle_area_variance(km1, tau)
        row = A.rmst_over_taus(t, e, g, [15.0])[0]
        assert row["diff"] == pytest.approx(float(diff), abs=1e-12)
        if var == 0:
            assert row["status"] == "varianz_null"
        else:
            assert row["z"] == pytest.approx(float(diff) / math.sqrt(float(var)), rel=1e-10, abs=1e-12)


# ------------------------------------------------------------------------------------------------ Niveau über feste Zufalls-Seeds


def test_niveau_des_log_rank_und_des_rmst_tests_bei_gleichen_gruppen_liegt_im_band():
    """200 Studien (feste Seeds 5000 bis 5199) mit gleichen Gruppen, n = 100 je Gruppe, Fenster 20 Tage: Anteil der Befunde je Test im Band 1,5 bis 10 % (Soll 5 %, Fehler rund 1,5 Prozentpunkte)."""
    res = A.rejection_study("gleich", 100, 20, 200, 5000)
    assert 0.015 <= res["logrank"] / 200 <= 0.10
    assert all(0.015 <= x / 200 <= 0.11 for x in res["rmst"])
