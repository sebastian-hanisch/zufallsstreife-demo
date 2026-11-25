"""Presets: Vollständigkeit, gültige Werte je Netz, Standard-Preset gleich Standardeinstellungen, Einlesen aus der Adresszeile."""

import pytest

import stf_constants as C
import stf_evaluation as E
import stf_presets as P


def test_every_preset_has_help_and_all_keys():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]
    assert len(C.PRESETS) == 5


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_preset_values_fit_their_net(name):
    p = C.PRESETS[name]
    key = C.netz_schluessel(p["netz"], p["a"])
    assert p["netz"] in C.NETZE and C.A_MIN <= p["a"] <= C.A_MAX
    assert 1 <= p["tau"] <= C.UMLAUF_LAENGE[key]
    assert p["tau_opt"] in C.TAU_VORGERECHNET[key]
    assert p["strategie"] in E.strategien_fuer(key) and p["kandidat"] in C.KANDIDATEN
    assert C.Q_MIN <= p["q"] <= C.Q_MAX and 0 <= p["seed"] <= C.SEED_MAX


def test_default_preset_equals_the_default_settings():
    assert E.Settings(**C.PRESETS[next(iter(C.PRESETS))]) == E.Settings()


def test_setting_specs_cover_every_preset_key():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)


def test_vorgerechnete_angriffsdauern_und_standard():
    for key in C.SCHLUESSEL:
        taus = C.TAU_VORGERECHNET[key]
        L, durchm = C.UMLAUF_LAENGE[key], C.DURCHMESSER[key]
        assert list(taus) == sorted(set(taus)) and taus[0] == durchm and taus[-1] == L - 1 and L - 2 in taus
        assert C.tau_standard(key) in taus and durchm <= C.tau_standard(key) <= L - 2


def test_eingelesene_werte_werden_begrenzt_oder_verworfen():
    spec = P.SETTING_SPECS
    assert P.eingelesen(spec["tau"], 500) == 36 and P.eingelesen(spec["tau"], -3) == 1
    assert P.eingelesen(spec["q"], 5.0) == 0.99 and P.eingelesen(spec["q"], 0.0) == 0.01 and P.eingelesen(spec["q"], 0.333) == 0.33
    assert P.eingelesen(spec["q"], float("nan")) is None
    assert P.eingelesen(spec["netz"], "mars") is None and P.eingelesen(spec["netz"], "baum") == "baum"
    assert P.eingelesen(spec["a"], 99) == 6
