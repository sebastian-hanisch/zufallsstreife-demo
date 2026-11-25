"""End-to-end mit AppTest: Standard, jeder Button, jeder wirksame Regler an den Grenzen, jedes Preset mit seinen Verdikten, Permalink, Netzwechsel,
alle Netze und alle Strategien."""

import os

import pytest
from streamlit.testing.v1 import AppTest

import stf_constants as C
import stf_evaluation as E

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "180"))


def _fresh(**query) -> AppTest:
    at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT)
    for k, v in query.items():
        at.query_params[k] = str(v)
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _texte(at, *arten) -> str:
    arten = arten or ("success", "info", "warning", "error", "markdown", "caption")
    return " ".join(str(e.value) for kind in arten for e in getattr(at, kind))


def _ok(at):
    assert not at.exception, [str(e) for e in at.exception]
    assert not at.error, [e.value for e in at.error]


def _experimente(at):
    return [s.value for s in at.subheader if s.value.startswith("🔬")]


def _preset(name) -> AppTest:
    at = _fresh()
    at.sidebar.button(key=f"preset_{name}").click().run(timeout=TIMEOUT)
    return at


def test_standard_zeigt_alle_vier_experimente_und_das_angreifermodell():
    at = _fresh()
    _ok(at)
    assert len(_experimente(at)) == 4
    assert "Forschungsmodell, kein belegter Feldeinsatz" in _texte(at, "markdown")
    assert "(n − 1)/2 = 2,50" in _texte(at, "success")


def test_jeder_button_ohne_fehler():
    labels = [b.label for b in _fresh().button]
    assert labels
    for index in range(len(labels)):
        at = _fresh()
        at.button[index].click().run(timeout=TIMEOUT)
        _ok(at)


ERWARTET = {
    "Von Hand: zwei Türen, τ = 3": ["0,250", "(n − 1)/2 = 2,50", "Fenster 3 bis 4"],
    "Eine Tür: Umlauf mit Wiederholung": ["2,88", "entscheidet die Demo nicht", "nie entdeckt", "Fenster 3 bis 6"],
    "Halle 4×4, τ = 12": ["(n − 1)/2 = 7,50", "Fenster 6 bis 14", "liegt sie um"],
    "Halle 5×5: ein Platz doppelt": ["0,5196 gegen 0,5185", "gegenüber jedem kürzesten Umlauf", "Fenster 8 bis 24", "nie entdeckt"],
    "Verzweigte Gänge (Baum, 15 Plätze)": ["entscheidet die Demo nicht", "Fenster 6 bis 26"],
}


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_jedes_preset_mit_seinen_verdikten(name):
    at = _preset(name)
    _ok(at)
    assert len(_experimente(at)) == 4
    verdikte = _texte(at, "success", "info", "warning")
    for teil in ERWARTET[name]:
        assert teil in verdikte, (name, teil, verdikte)


@pytest.mark.parametrize("tau,art,teil", [(2, "warning", "liegt unter dem Durchmesser 3"), (4, "info", "im Fenster 3 bis 4"), (5, "success", "L − 1 = 5"),
                                          (6, "success", "mehr kann Zufall nicht erreichen")])
def test_fenster_verdikt_an_den_grenzen(tau, art, teil):
    at = _fresh()
    at.sidebar.slider(key="tau").set_value(tau).run(timeout=TIMEOUT)
    _ok(at)
    assert teil in _texte(at, art)


@pytest.mark.parametrize("preset", ["Halle 4×4, τ = 12", "Halle 5×5: ein Platz doppelt"])
def test_schieberegler_an_den_grenzen(preset):
    keys = [s.key for s in _preset(preset).slider if not s.disabled]
    assert set(keys) == {"a", "tau", "q"}
    for key in keys:
        for rand in ("min", "max"):
            at = _preset(preset)
            schieber = at.slider(key=key)
            wert = getattr(schieber, rand)
            schieber.set_value(int(wert) if key in ("a", "tau") else float(wert)).run(timeout=TIMEOUT)
            _ok(at)


@pytest.mark.parametrize("a", [C.A_MIN, C.A_MAX])
def test_alle_minima_und_alle_maxima_zusammen(a):
    key = f"halle{a}"
    tau = 1 if a == C.A_MIN else C.UMLAUF_LAENGE[key]
    q = C.Q_MIN if a == C.A_MIN else C.Q_MAX
    topt = C.TAU_VORGERECHNET[key][0 if a == C.A_MIN else -1]
    at = _fresh(netz="halle", a=a, tau=tau, q=q, topt=topt, seed=0 if a == C.A_MIN else C.SEED_MAX, strategie="eins")
    _ok(at)
    assert at.session_state["tau"] == tau and at.session_state["tau_opt"] == topt


@pytest.mark.parametrize("netz", C.NETZE)
def test_jedes_netz_mit_jeder_strategie(netz):
    key = C.netz_schluessel(netz, C.DEFAULT_A)
    for strategie in E.strategien_fuer(key):
        at = _fresh(netz=netz, strategie=strategie)
        _ok(at)
        assert at.session_state["strategie"] == strategie


@pytest.mark.parametrize("kandidat", C.KANDIDATEN)
def test_jeder_kandidat_und_ein_anderer_zustand(kandidat):
    at = _preset("Halle 4×4, τ = 12")
    at.sidebar.selectbox(key="kandidat").set_value(kandidat).run(timeout=TIMEOUT)
    _ok(at)
    wahl = next(s for s in at.main.selectbox if s.key.startswith("zustand_"))
    wahl.set_value(len(wahl.options) - 1).run(timeout=TIMEOUT)
    _ok(at)


def test_kartenwahl_informiert():
    at = _fresh()
    at.radio(key="karte_art").set_value("informiert: ungünstigster Zustand").run(timeout=TIMEOUT)
    _ok(at)
    assert "W: Wächter" in _texte(at, "caption")


def test_netzwechsel_setzt_angriffsdauern_und_strategie():
    at = _fresh(netz="halle", a=5, strategie="rundenweg", tau=20, topt=20)
    _ok(at)
    at.sidebar.selectbox(key="netz").set_value("baum").run(timeout=TIMEOUT)
    _ok(at)
    assert (at.session_state["tau"], at.session_state["tau_opt"], at.session_state["strategie"]) == (C.tau_standard("baum"),) * 2 + ("tour",)
    at.sidebar.selectbox(key="netz").set_value("halle").run(timeout=TIMEOUT)
    at.sidebar.slider(key="a").set_value(6).run(timeout=TIMEOUT)
    _ok(at)
    assert at.session_state["tau"] == C.tau_standard("halle6")


def test_permalink_begrenzt_und_ergaenzt():
    at = _fresh(netz="baum")
    assert at.session_state["tau"] == C.tau_standard("baum") and at.session_state["tau_opt"] == C.tau_standard("baum")
    at = _fresh(netz="hand2", tau=99, topt=22, strategie="rundenweg", q=7, a=99, kandidat="nichts")
    _ok(at)
    assert at.session_state["tau"] == 6 and at.session_state["tau_opt"] == 5 and at.session_state["strategie"] == "tour"
    standard = C.PRESETS[next(iter(C.PRESETS))]["kandidat"]                      # unbekannte Auswahl wird verworfen, es gilt das Standard-Preset
    assert at.session_state["q"] == 0.99 and at.session_state["a"] == 6 and at.session_state["kandidat"] == standard
    at = _fresh(tau="abc", q="nan")
    _ok(at)
    assert at.session_state["tau"] == 3 and at.session_state["q"] == 0.5


def test_adresszeile_spiegelt_die_regler():
    at = _fresh()
    at.sidebar.number_input(key="seed").set_value(42).run(timeout=TIMEOUT)
    assert str(at.query_params["seed"]).strip("[]'") == "42"


def test_nicht_vorgerechnetes_tau_karte_und_experiment_2():
    """Halle 4×4, τ = 13 (nicht vorgerechnet): In Experiment 2 liegt keine Klasse hinter einer enthaltenen, und die Karte zeigt den Tabellenwert."""
    at = _fresh(netz="halle", a=4, tau=13, strategie="eins")
    _ok(at)
    tabelle = next(d.value for d in at.dataframe if "Wert bei τ = 13" in d.value.columns)
    wert = dict(zip(tabelle["Strategie"], tabelle["Wert bei τ = 13"]))
    assert wert["ein Schritt"] == wert["gedächtnislos"] == "0,620" and wert["platzabh. Umkehr"] == "0,437"
    assert next(v for k, v in wert.items() if k.startswith("Umkehr-Tour")) == "0,437"
    assert next(m.value for m in at.metric if m.label == "Wert (informiert)") == "0,620"
    captions = _texte(at, "caption")
    assert "Für τ = 13 ist nicht eigens optimiert. Gezeigt ist die hier beste vorliegende Strategie der Klasse" in captions
    assert "Es ist eine gespeicherte Kette der enthaltenen Klasse „gedächtnislos“, optimiert für τ = 14." in captions
    assert "und aus allem, was die Klasse enthält" in captions and "hier auch beide Umkehr-Touren" in captions
    assert "gegen eine enthaltene Klasse nicht liegen" in captions and "hier nicht durch die Bauweise ausgeschlossen" not in captions
    assert "0,620 (gedächtnislos)" in _texte(at, "info")


def test_texte_auf_einem_netz_mit_doppelt_besuchtem_platz():
    at = _fresh(netz="halle", a=5)
    _ok(at)
    captions, markdown = _texte(at, "caption"), _texte(at, "markdown")
    assert "gegen sie ist „dahinter“ hier nicht durch die Bauweise ausgeschlossen" in captions
    assert "hier auch beide Umkehr-Touren" not in captions and "den Umlauf; ein Schritt" not in captions
    assert "Der Umlauf ist hier nicht optimal" in markdown and "9,125 statt 9,500 Schritte" in markdown and "ist offen" not in markdown
    assert "bei der blinden mittleren Zeit nicht immer das Beste" in markdown and "weder bewiesen noch widerlegt" not in markdown
    assert "führen die Pfeile zu den Plätzen davor und danach im Umlauf" in captions and "die zwei Pfeile" not in captions
