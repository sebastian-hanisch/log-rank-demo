"""Die Welten: Parameter, wahre Größen (gegen geschlossene Formel), Zensierung, Wiederholbarkeit."""

import math

import numpy as np
import pytest

import lrk_constants as C
import lrk_scenario as S


def test_alle_drei_welten_sind_definiert():
    assert set(S.SCENARIOS) == set(C.SCENARIO_ORDER) == {"gleich", "proportional", "kreuzung"}
    with pytest.raises(KeyError):
        S.scenario("unbekannt")


def test_gleiche_welt_hat_gleiche_parameter():
    s = S.scenario("gleich")
    assert (s.shape_a, s.scale_a) == (s.shape_b, s.scale_b) == (1.5, 6.0)


def test_proportionale_welt_hat_hazard_verhaeltnis_1_8_zu_jeder_zeit():
    s = S.scenario("proportional")
    assert s.shape_a == s.shape_b
    for t in (0.5, 2.0, 5.0, 11.0):
        haz = lambda shape, scale: (shape / scale) * (t / scale) ** (shape - 1)  # noqa: E731  Weibull-Hazard h(t) = k/λ · (t/λ)^(k−1)
        assert haz(s.shape_b, s.scale_b) / haz(s.shape_a, s.scale_a) == pytest.approx(1.8, rel=1e-12)


def test_kreuzungswelt_hat_gleiche_mediane_und_eine_kreuzung_bei_tag_5():
    s = S.scenario("kreuzung")
    med_a, med_b = S.true_median(s.shape_a, s.scale_a), S.true_median(s.shape_b, s.scale_b)
    assert med_a == pytest.approx(5.0, abs=0.01) and med_b == pytest.approx(5.0, abs=0.01)
    f = lambda t: S.weibull_survival(t, s.shape_a, s.scale_a) - S.weibull_survival(t, s.shape_b, s.scale_b)  # noqa: E731
    lo, hi = 1.0, 10.0  # Bisektion: A liegt vor der Kreuzung über B, danach darunter
    assert f(lo) > 0 > f(hi)
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
    assert lo == pytest.approx(4.99, abs=0.02)
    assert all(f(t) > 0 for t in np.linspace(0.1, 4.9, 30)) and all(f(t) < 0 for t in np.linspace(5.1, 30, 30))  # nur diese eine Kreuzung


def test_wahre_mittlere_lebenszeit_stimmt_mit_der_unvollstaendigen_gammafunktion():
    gammainc = pytest.importorskip("scipy.special").gammainc
    for shape, scale, tau in ((1.5, 6.0, 20.0), (2.0, 6.0, 20.0), (0.6, 9.2, 20.0), (0.6, 9.2, 5.0)):
        exact = scale / shape * math.gamma(1.0 / shape) * gammainc(1.0 / shape, (tau / scale) ** shape)
        assert S.true_rmst(shape, scale, tau) == pytest.approx(exact, abs=1e-6)


def test_wahre_flaechen_bis_tag_20_der_kreuzungs_und_proportionalen_welt():
    a, b = S.true_rmst_pair("kreuzung", 20.0)
    assert (round(a, 2), round(b, 2)) == (5.32, 8.04)
    a, b = S.true_rmst_pair("proportional", 20.0)
    assert (round(a, 2), round(b, 2)) == (5.41, 3.66)
    a, b = S.true_rmst_pair("gleich", 20.0)
    assert a == b and round(a, 2) == 5.41


def test_simulation_ist_wiederholbar_und_liefert_gueltige_daten():
    t1, e1, g1 = S.simulate("kreuzung", 40, 20, 123)
    t2, e2, g2 = S.simulate("kreuzung", 40, 20, 123)
    assert np.array_equal(t1, t2) and np.array_equal(e1, e2) and np.array_equal(g1, g2)
    assert t1.shape == (80,) and g1.tolist() == [0] * 40 + [1] * 40
    assert np.all(t1 > 0) and np.all(t1 <= 20.0 + 1e-9)
    t3, _, _ = S.simulate("kreuzung", 40, 20, 124)
    assert not np.array_equal(t1, t3)


def test_anteil_beobachteter_ereignisse_stimmt_mit_der_geschlossenen_formel():
    """Zensierung gleichverteilt im Fenster und unabhängig von der Zeit: P(Ereignis) = E[1 − S(C)] mit C ~ U(0, c) und S der Weibull-Verteilung, hier gleiche Welt, Mittel beider Gruppen."""
    n, c = 4000, 20.0
    _, e, _ = S.simulate("gleich", n, c, 5)
    grid = (np.arange(20000) + 0.5) / 20000 * c
    expected = float(np.mean(1.0 - S.weibull_survival(grid, 1.5, 6.0)))
    assert e.mean() == pytest.approx(expected, abs=0.02)


def test_ungueltige_stichprobe_wird_abgelehnt():
    with pytest.raises(ValueError):
        S.simulate("gleich", 0, 20, 1)
    with pytest.raises(ValueError):
        S.simulate("gleich", 10, 0, 1)
