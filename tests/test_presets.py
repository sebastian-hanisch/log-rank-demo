"""Presets: Vollständigkeit, gültige Werte, Standard-Preset = Standardeinstellungen; Permalink (Begrenzen, Einrasten); jede Einstellung hat eine vorgerechnete Zelle."""

import itertools

import pytest

import lrk_constants as C
import lrk_evaluation as ev
import lrk_presets as P


def test_every_preset_has_help_and_all_keys():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_preset_values_are_allowed_values_of_the_controls():
    for preset in C.PRESETS.values():
        assert preset["scenario"] in C.SCENARIO_ORDER and preset["n"] in C.N_GRID and preset["c"] in C.C_GRID and 0 <= preset["seed"] <= C.SEED_MAX


def test_default_preset_equals_the_default_settings():
    assert ev.Settings(**C.PRESETS["Kreuzung (Standard)"]) == ev.Settings()


def test_setting_specs_cover_every_preset_key():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)


def test_preset_names_say_what_they_set():
    """Namen gegen die tatsächlichen Werte (DEMO-PLAYBOOK §11 Punkt 5)."""
    assert C.PRESETS["Proportional"]["scenario"] == "proportional" and C.PRESETS["Gleiche Gruppen"]["scenario"] == "gleich"
    assert C.PRESETS["Kleine Stichprobe"]["n"] == min(C.N_GRID) and C.PRESETS["Kurzes Fenster"]["c"] == min(C.C_GRID)


def test_every_setting_has_a_precomputed_cell():
    for key, n, c in itertools.product(C.SCENARIO_ORDER, C.N_GRID, C.C_GRID):
        cell = ev.measured_cell(key, n, c)
        assert cell["runs"] == C.RUNS and cell["taus"] == [round(f * c, 6) for f in C.TAU_FRACS] and len(cell["rmst"]) == len(C.TAU_FRACS)


def test_permalink_values_are_limited_or_snapped():
    spec_n, spec_c, spec_s, spec_seed = (P.SETTING_SPECS[k] for k in ("n_slider", "c_slider", "scenario_select", "seed_input"))
    assert P.limit(spec_n, 100) == 100 and P.limit(spec_n, 80) == 100 and P.limit(spec_n, 1) == 30 and P.limit(spec_n, 5000) == 200
    assert P.limit(spec_c, 15) == 10 and P.limit(spec_c, 25) == 20 and P.limit(spec_c, 33) == 40   # nächster erlaubter Wert, bei Gleichabstand der kleinere
    assert P.limit(spec_s, "kreuzung") == "kreuzung" and P.limit(spec_s, "unsinn") == C.DEFAULT_SCENARIO
    assert P.limit(spec_seed, -5) == 0 and P.limit(spec_seed, 10**9) == C.SEED_MAX and P.limit(spec_seed, 42) == 42


@pytest.mark.parametrize("state_key", list(P.SETTING_SPECS))
def test_other_value_differs_and_is_allowed(state_key):
    spec = P.SETTING_SPECS[state_key]
    other = P.other_value(spec, spec.default)
    assert other != spec.default and P.limit(spec, other) == other
