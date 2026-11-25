"""Gespeicherte Daten: Jede Kette und jeder Weg wird geprüft und neu bewertet (nie neu optimiert).

Geprüft: Zeilensummen, nur Kanten oder Stehen, abgeschlossene Klasse, Wert neu gerechnet (zusätzlich auf dem zweiten Rechenweg über Matrixpotenzen) höchstens
1e-9 vom gespeicherten Wert, und an den vorgerechneten Angriffsdauern hat jede Klasse mindestens den Wert der hier geprüften Kandidaten, die sie darstellen
kann (alle anderen Angriffsdauern: `test_huellen.py`)."""

import numpy as np
import pytest

import optimierer
import orakel as O
import stf_constants as C
import stf_daten as D
import stf_kette as K
import stf_strategien as S
import stf_szenario as Z
import stf_wege as W

KLASSEN = ("phase", "platz", "eins", "eins_ohne")
TOL = 1e-9


def alle_zellen():
    return [(key, tau) for key in C.SCHLUESSEL for tau in C.TAU_VORGERECHNET[key]]


def test_es_gibt_genau_die_zellen_des_rasters():
    assert set(D.ketten_daten()["zellen"]) == {f"{k}:{t}" for k, t in alle_zellen()}
    assert D.ketten_daten()["starts"] == {"phase": 12, "platz": 200, "eins": 24, "eins_ohne": 12}
    for key, tau in alle_zellen():
        for klasse in KLASSEN:
            pk = D.zelle(key, tau)["klassen"][klasse]
            assert len(pk["zufallswerte"]) == D.ketten_daten()["starts"][klasse], (key, tau, klasse)


@pytest.mark.parametrize("key", C.SCHLUESSEL)
def test_gespeicherte_umlaeufe(key):
    g = Z.netz_zum_schluessel(key)
    eintrag = D.netze_daten()[key]
    weg = eintrag["weg"]
    assert W.ist_geschlossener_weg(g, weg) and len(weg) == eintrag["L"] == C.UMLAUF_LAENGE[key]
    assert W.doppelte_gerichtete_kanten(weg) == 0
    assert W.blind_zeit_weg(weg, g.n) == pytest.approx(eintrag["blind_min"])
    if key in C.RUNDENWEG_NETZE:
        kreis = eintrag["rundenweg"]["kreis"]
        assert sorted(kreis) == list(range(1, g.n))
        import stf_evaluation as E
        assert W.ist_geschlossener_weg(g, E.rundenweg_von(key))


@pytest.mark.parametrize("key", C.SCHLUESSEL)
def test_jede_kette_ist_zulaessig_und_hat_den_gespeicherten_wert(key):
    g = Z.netz_zum_schluessel(key)
    for tau in C.TAU_VORGERECHNET[key]:
        for klasse in KLASSEN:
            pk = D.zelle(key, tau)["klassen"][klasse]
            s = D.kette(key, tau, klasse)
            assert K.pruefe_strategie(s, g) == [], (tau, klasse)
            assert len(K.klassen(s.P)) == 1 and len(K.klassen(s.P)[0]) == s.zustaende, (tau, klasse)      # die gespeicherte Klasse ist abgeschlossen
            assert K.wert(s, tau) == pytest.approx(pk["wert"], abs=TOL), (tau, klasse)
            summen = {}
            for i, _, p in pk["eintraege"]:
                summen[i] = summen.get(i, 0.0) + p
            assert set(summen) == set(pk["klasse"]) and all(abs(x - 1) < 1e-8 for x in summen.values())
            if klasse == "phase":
                weg = D.umlauf(key)
                L = len(weg)
                for i, j, _ in pk["eintraege"]:
                    ki, kj, rj = i % L, j % L, j // L                    # Nachfolger liegt in seiner Richtung eine Stelle weiter
                    assert kj == (ki + (1 if rj == 0 else -1)) % L, (tau, i, j)
            if klasse in ("eins", "eins_ohne"):
                zust = S.kanten_zustaende(g, klasse == "eins")
                assert all(zust[j][0] == zust[i][1] for i, j, _ in pk["eintraege"])


@pytest.mark.parametrize("key", C.SCHLUESSEL)
def test_werte_auf_dem_zweiten_rechenweg(key):
    g = Z.netz_zum_schluessel(key)
    for tau in C.TAU_VORGERECHNET[key]:
        for klasse in ("phase", "platz", "eins"):
            s = D.kette(key, tau, klasse)
            F = O.erstbesuche_potenz(s.P, s.ort, g.n, tau)
            F[np.arange(s.zustaende), s.ort] = np.inf
            assert F.min() == pytest.approx(D.zelle(key, tau)["klassen"][klasse]["wert"], abs=1e-8), (tau, klasse)


@pytest.mark.parametrize("key", C.SCHLUESSEL)
def test_jede_klasse_hat_mindestens_den_wert_jedes_darstellbaren_kandidaten(key):
    g = Z.netz_zum_schluessel(key)
    weg = D.umlauf(key)
    hamilton = optimierer.phase_ist_darstellbar(weg)
    for tau in C.TAU_VORGERECHNET[key]:
        z = D.zelle(key, tau)
        w = {c: z["klassen"][c]["wert"] for c in KLASSEN}
        umkehr, q = S.beste_umkehr(weg, g.n, tau)
        assert z["umkehr_wert"] == pytest.approx(umkehr, abs=TOL) and z["umkehr_q"] == q
        tour = W.wert_ohne_zufall(weg, g.n, tau)
        einfach = max(K.wert(S.irrfahrt(g), tau), K.wert(S.metropolis_hastings(g), tau))
        assert w["phase"] >= max(umkehr, tour) - TOL
        assert w["platz"] >= einfach - TOL
        assert w["eins"] >= max(w["platz"], w["eins_ohne"], tour) - TOL and w["eins_ohne"] >= tour - TOL
        if hamilton:
            assert w["platz"] >= tour - TOL
            assert w["eins"] >= max(w["phase"], umkehr) - TOL


@pytest.mark.parametrize("key", C.SCHLUESSEL)
def test_kreuzpruefung_ueber_die_angriffsdauern(key):
    """Keine gespeicherte Kette eines anderen τ ist an τ besser als die für τ gespeicherte derselben Klasse; die Werte wachsen mit τ."""
    taus = C.TAU_VORGERECHNET[key]
    for klasse in KLASSEN:
        kurven = {t: K.wertkurve(D.kette(key, t, klasse), taus[-1]) for t in taus}
        beste = [D.zelle(key, t)["klassen"][klasse]["wert"] for t in taus]
        for t, b in zip(taus, beste):
            assert max(k[t] for k in kurven.values()) <= b + 1e-8, (klasse, t)
        assert all(x <= y + 1e-8 for x, y in zip(beste, beste[1:])), klasse


def test_werte_unter_der_schranke_und_umlauf_bei_l_minus_1():
    for key, tau in alle_zellen():
        g = Z.netz_zum_schluessel(key)
        for klasse in KLASSEN:
            assert D.zelle(key, tau)["klassen"][klasse]["wert"] <= min(1.0, tau / (g.n - 1)) + 1e-9, (key, tau, klasse)
        if tau == C.UMLAUF_LAENGE[key] - 1:
            assert D.zelle(key, tau)["klassen"]["eins"]["wert"] == pytest.approx(1.0, abs=TOL)
            assert D.zelle(key, tau)["klassen"]["phase"]["wert"] == pytest.approx(1.0, abs=TOL)


def test_naechstes_tau():
    assert D.naechstes_tau("halle4", 1) == 6 and D.naechstes_tau("halle4", 7) == 6 and D.naechstes_tau("halle4", 9) == 8
    assert D.naechstes_tau("halle4", 16) == 15
