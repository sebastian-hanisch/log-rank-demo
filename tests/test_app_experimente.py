"""Zusätzliche AppTest-Prüfungen dieser Demo (die Vorlage `test_app.py` bleibt unverändert): jede Auswahl der Seitenleiste, Eckfälle, Verdikt je Preset
(DEMO-PLAYBOOK §11a Punkt 7), die Eingabe von Hand (gültig und ungültig), τ-Regler, PDF, sichtbare Annahme, feste Achsen. Kein Python-Fehler und kein stiller Unsinn."""

import json
import os

import pytest
from streamlit.testing.v1 import AppTest

import lrk_constants as C
import lrk_presets as P

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))


def _fresh_app() -> AppTest:
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _texts(at) -> str:
    return " ".join([e.value for kind in ("success", "info", "warning", "error") for e in getattr(at, kind)])


@pytest.mark.parametrize("key", ["scenario_select", "n_slider", "c_slider"])
def test_every_choice_of_the_sidebar_does_not_raise(key):
    spec = P.SETTING_SPECS[key]
    for option in spec.options:
        at = _fresh_app()
        for kind in ("selectbox", "select_slider"):
            try:
                getattr(at.sidebar, kind)(key=key).set_value(option)
                break
            except KeyError:
                continue
        at.run(timeout=TIMEOUT)
        assert not at.exception, (key, option, [str(e) for e in at.exception])


def test_corner_cases_all_minima_and_all_maxima():
    for pick in (min, max):
        at = _fresh_app()
        at.sidebar.select_slider(key="n_slider").set_value(pick(C.N_GRID))
        at.sidebar.select_slider(key="c_slider").set_value(pick(C.C_GRID))
        at.sidebar.number_input(key="seed_input").set_value(0 if pick is min else C.SEED_MAX)
        at.slider(key="tau_frac").set_value(5 if pick is min else 100)
        at.run(timeout=TIMEOUT)
        assert not at.exception, [str(e) for e in at.exception]


def test_every_preset_shows_a_core_verdict_and_no_exception():
    for name in C.PRESETS:
        at = _fresh_app()
        at.sidebar.button(key=f"preset_{name}").click().run(timeout=TIMEOUT)
        assert not at.exception, (name, [str(e) for e in at.exception])
        assert "Log-Rank: χ² = " in _texts(at), name


def test_gleiche_gruppen_melden_hoechstens_einen_fehlalarm_und_nie_einen_echten_befund():
    at = _fresh_app()
    at.sidebar.button(key="preset_Gleiche Gruppen").click().run(timeout=TIMEOUT)
    text = _texts(at)
    assert "In dieser Welt gibt es keinen Unterschied" in text or "Keiner der beiden Tests" in text


def test_hand_input_valid_and_invalid():
    at = _fresh_app()
    assert "Permutations-p-Wert" in _texts(at) and "alle 20 Umordnungen" in _texts(at)
    at.text_input(key="hand_a").set_value("1 x 3").run(timeout=TIMEOUT)
    assert not at.exception and any("keine Zahl" in e.value for e in at.error)
    at.text_input(key="hand_a").set_value("2 2").run(timeout=TIMEOUT)
    at.text_input(key="hand_b").set_value("2 2").run(timeout=TIMEOUT)
    assert not at.exception and "Varianz ist 0" in _texts(at)
    at.text_input(key="hand_a").set_value("1 2 3 4 5 6 7 8 9 10 11 12").run(timeout=TIMEOUT)
    at.text_input(key="hand_b").set_value("13 14 15 16 17 18 19 20").run(timeout=TIMEOUT)
    assert not at.exception and "zu viele Umordnungen" in _texts(at)


def test_tau_slider_and_reset():
    at = _fresh_app()
    assert at.slider(key="tau_frac").value == 100
    at.slider(key="tau_frac").set_value(40).run(timeout=TIMEOUT)
    assert not at.exception and "τ = 8 Tage" in " ".join(c.value for c in at.caption)
    at.button(key="tau_reset").click().run(timeout=TIMEOUT)
    assert at.slider(key="tau_frac").value == 100


def test_pdf_is_created_on_click_only_and_is_a_pdf():
    at = _fresh_app()
    assert "pdf" not in at.session_state
    at.button(key="pdf_make").click().run(timeout=TIMEOUT)
    assert not at.exception
    _, data = at.session_state["pdf"]
    assert data[:5] == b"%PDF-" and len(data) > 1000


def test_annahme_der_unabhaengigen_zensierung_steht_sichtbar_in_der_app():
    at = _fresh_app()
    assert any("Zensierung ist unabhängig vom Ereignis" in e.value for e in at.info)


def test_fuenf_diagramme_mit_festen_achsen():
    at = _fresh_app()
    charts = at.get("plotly_chart")
    assert len(charts) == 5
    for chart in charts:
        layout = json.loads(chart.proto.spec)["layout"]
        axes = [v for k, v in layout.items() if k.startswith(("xaxis", "yaxis"))]
        assert axes and all(ax.get("fixedrange") is True for ax in axes)
