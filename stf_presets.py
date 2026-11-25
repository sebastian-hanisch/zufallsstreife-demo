"""Permalink (Begrenzen, Einrasten), Presets, Netzwechsel und Zufalls-Seed-Button (Standardmuster aus dem Demo-Portfolio).

Jeder Regler der Seitenleiste hat einen Eintrag in SETTING_SPECS. Werte aus der Adresszeile werden begrenzt (Zahlen) oder verworfen (unbekannte Auswahl).
Angriffsdauer, Strategie und die Angriffsdauer der vorgerechneten Ketten hängen am Netz: `passe_netzregler_an` hält sie vor dem Zeichnen im gültigen Bereich,
bei einem Netzwechsel setzt ein Callback die Angriffsdauern auf den Standard des Netzes."""

import random
from dataclasses import dataclass

import streamlit as st

import stf_constants as C
import stf_daten as D
import stf_evaluation as E


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: type
    default: object
    lo: float | None = None
    hi: float | None = None
    options: tuple | None = None      # erlaubte Werte (Auswahllisten)


_STANDARD = C.PRESETS[next(iter(C.PRESETS))]
_TAU_MAX = max(C.UMLAUF_LAENGE.values())
_ALLE_TAU_OPT = tuple(sorted({t for taus in C.TAU_VORGERECHNET.values() for t in taus}))

SETTING_SPECS = {
    "netz": SettingSpec("netz", str, _STANDARD["netz"], options=C.NETZE),
    "a": SettingSpec("a", int, _STANDARD["a"], C.A_MIN, C.A_MAX),
    "tau": SettingSpec("tau", int, _STANDARD["tau"], 1, _TAU_MAX),
    "strategie": SettingSpec("strategie", str, _STANDARD["strategie"], options=C.STRATEGIEN + (C.STRATEGIE_RUNDENWEG,)),
    "q": SettingSpec("q", float, _STANDARD["q"], C.Q_MIN, C.Q_MAX),
    "tau_opt": SettingSpec("topt", int, _STANDARD["tau_opt"], _ALLE_TAU_OPT[0], _ALLE_TAU_OPT[-1]),
    "kandidat": SettingSpec("kandidat", str, _STANDARD["kandidat"], options=C.KANDIDATEN),
    "seed": SettingSpec("seed", int, _STANDARD["seed"], 0, C.SEED_MAX),
}
PRESET_KEYS = {key: key for key in SETTING_SPECS}


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def eingelesen(spec: SettingSpec, wert):
    """Wert auf Grenzen begrenzt (Zahlen, q auf zwei Stellen); unbekannte Auswahl oder keine Zahl gibt None."""
    if spec.options is not None:
        return wert if wert in spec.options else None
    if spec.caster is float:
        if wert != wert:                       # NaN
            return None
        wert = round(wert, 2)
    if spec.lo is not None:
        wert = max(spec.lo, wert)
    if spec.hi is not None:
        wert = min(spec.hi, wert)
    return wert


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen. Nennt die Adresszeile das Netz ohne Angriffsdauer, gilt dessen Standard."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    gelesen = {}
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            try:
                wert = eingelesen(spec, spec.caster(qp[spec.url_param]))
            except (ValueError, TypeError, OverflowError):
                continue
            if wert is not None:
                gelesen[state_key] = wert
    st.session_state.update(gelesen)
    if "netz" in gelesen or "a" in gelesen:
        key = C.netz_schluessel(gelesen.get("netz", SETTING_SPECS["netz"].default), gelesen.get("a", C.DEFAULT_A))
        if "tau" not in gelesen:
            st.session_state["tau"] = C.tau_standard(key)
        if "tau_opt" not in gelesen:
            st.session_state["tau_opt"] = D.naechstes_tau(key, gelesen.get("tau", C.tau_standard(key)))
    st.session_state["permalink_loaded"] = True


def passe_netzregler_an():
    """Vor dem Zeichnen: Werte, die im aktuellen Netz nicht existieren, in dessen Bereich holen. Die Zuweisung geschieht immer, damit die Auswahl auch dann
    erhalten bleibt, wenn sich die Grenzen oder Optionen eines Reglers ändern."""
    key = C.netz_schluessel(st.session_state["netz"], st.session_state["a"])
    st.session_state["tau"] = min(max(1, int(st.session_state["tau"])), C.UMLAUF_LAENGE[key])
    strategie = st.session_state["strategie"]
    st.session_state["strategie"] = strategie if strategie in E.strategien_fuer(key) else C.STRATEGIE_TOUR
    st.session_state["tau_opt"] = D.naechstes_tau(key, int(st.session_state["tau_opt"]))


def netz_gewechselt():
    """Callback von Netz und Hallengröße: beide Angriffsdauern auf den Standard des neuen Netzes (Mitte des Fensters)."""
    key = C.netz_schluessel(st.session_state["netz"], st.session_state["a"])
    st.session_state["tau"] = C.tau_standard(key)
    st.session_state["tau_opt"] = C.tau_standard(key)


def groesse_gewechselt():
    """Callback der Hallengröße: nur bei der Halle ändert sich das Netz."""
    if st.session_state["netz"] == C.NETZ_HALLE:
        netz_gewechselt()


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
    st.session_state["seed"] = random.randint(0, C.SEED_MAX)
