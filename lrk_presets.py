"""Permalink (Begrenzen und Einrasten), Presets und Zufalls-Seed-Button (Standardmuster aus dem Demo-Portfolio)."""

import random
from dataclasses import dataclass

import streamlit as st

import lrk_constants as C


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: type
    default: object
    options: tuple | None = None   # erlaubte Werte (Auswahlregler); sonst gilt lo bis hi
    lo: float | None = None
    hi: float | None = None


SETTING_SPECS = {
    "scenario_select": SettingSpec("s", str, C.DEFAULT_SCENARIO, options=C.SCENARIO_ORDER),
    "n_slider": SettingSpec("n", int, C.DEFAULT_N, options=C.N_GRID),
    "c_slider": SettingSpec("c", int, C.DEFAULT_C, options=C.C_GRID),
    "seed_input": SettingSpec("seed", int, C.DEFAULT_SEED, lo=0, hi=C.SEED_MAX),
}
PRESET_KEYS = {"scenario": "scenario_select", "n": "n_slider", "c": "c_slider", "seed": "seed_input"}


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def limit(spec: SettingSpec, value):
    """Begrenzt auf die Reglergrenzen bzw. rastet auf den nächsten erlaubten Wert ein (nicht numerisch: Standard, wenn der Wert nicht erlaubt ist)."""
    if spec.options is not None:
        if value in spec.options:
            return value
        if all(isinstance(o, (int, float)) for o in spec.options):
            return min(spec.options, key=lambda o: abs(o - value))
        return spec.default
    return min(spec.hi, max(spec.lo, value))


def other_value(spec: SettingSpec, current):
    """Ein erlaubter Wert, der vom aktuellen abweicht (für Tests: jede Änderung hebt die Hervorhebung auf)."""
    if spec.options is not None:
        return next(o for o in spec.options if o != current)
    return spec.hi if current != spec.hi else spec.lo


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen, begrenzt bzw. eingerastet."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            try:
                value = spec.caster(qp[spec.url_param])
            except (ValueError, TypeError):
                continue
            st.session_state[state_key] = limit(spec, value)
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            st.query_params[SETTING_SPECS[state_key].url_param] = str(value)
    except Exception:
        pass


def apply_preset(name):
    for key, state_key in PRESET_KEYS.items():
        if key in C.PRESETS[name]:
            st.session_state[state_key] = C.PRESETS[name][key]


def aktives_preset():
    """Name des Presets, dessen Werte GENAU den aktuellen Einstellungen entsprechen, sonst None.

    Zustandslos: verglichen wird jeder Regler aus SETTING_SPECS (ein Preset ohne Eintrag für einen Regler meint dessen
    Standardwert) mit dem Session State. Ein später ergänzter Regler braucht nur seinen Eintrag in SETTING_SPECS,
    dann hebt auch seine Änderung die Markierung auf (tests/test_layout.py prüft das für jeden Regler)."""
    preset_key_of = {state_key: key for key, state_key in PRESET_KEYS.items()}
    for name, preset in C.PRESETS.items():
        if all(
            st.session_state.get(state_key, spec.default) == preset.get(preset_key_of.get(state_key), spec.default)
            for state_key, spec in SETTING_SPECS.items()
        ):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    if not C.PRESETS:
        return
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(
            name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
            type="primary" if aktiv == name else "secondary",
        )


def randomize_seed():
    st.session_state["seed_input"] = random.randint(0, C.SEED_MAX)
