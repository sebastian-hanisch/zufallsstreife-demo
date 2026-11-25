"""Enthaltene Klassen an jeder Angriffsdauer: Eine Klasse liegt bei keinem τ = 0 … L hinter etwas, das sie darstellen kann, weder in den Kurven von
Experiment 2 noch in der Kette, die die Karte zeigt.

Welche Klasse was enthält, steht hier ausgeschrieben (unabhängig vom Code der App). Der zweite Rechenweg setzt jeden enthaltenen Kandidaten wirklich als
Matrix in den Zustandsraum der größeren Klasse ein, prüft ihn auf Zulässigkeit und rechnet dort seinen Wert."""

import numpy as np
import pytest

import optimierer
import orakel as O
import stf_constants as C
import stf_daten as D
import stf_evaluation as E
import stf_kette as K
import stf_strategien as S

TOL = 1e-9


def voll(pk, basis: np.ndarray) -> np.ndarray:
    """Gespeicherte Kette in voller Größe. Zustände außerhalb der gespeicherten Klasse bekommen die zulässige Zeile aus `basis` (sie führt in die Klasse
    hinein, diese Zustände sind also transient und ändern den Wert nicht)."""
    P = np.array(basis, dtype=float)
    P[pk["klasse"]] = 0.0
    for i, j, p in pk["eintraege"]:
        P[i, j] = p
    return P / P.sum(axis=1)[:, None]


def mit_rundtour_ohne_wiederholung(key) -> bool:
    return C.UMLAUF_LAENGE[key] == len(set(D.umlauf(key)))


def enthalten(key, klasse) -> list:
    """Linien der Kurvenabbildung, die die Klasse auf diesem Netz darstellen kann."""
    ham = mit_rundtour_ohne_wiederholung(key)
    if klasse == "phase":                                              # eigenes q je Stelle: q = 0 ist der Umlauf, gleiches q überall die Umkehr-Tour
        return ["tour", "umkehr"]
    if klasse == "platz":                                              # Kette auf den Plätzen; der Umlauf nur, wenn er keinen Platz doppelt besucht
        return ["irrfahrt", "mh"] + (["tour"] if ham else [])
    return ["tour", "irrfahrt", "mh", "platz"] + (["umkehr", "phase"] if ham else [])


@pytest.mark.parametrize("key", C.SCHLUESSEL)
def test_keine_klasse_liegt_in_den_kurven_hinter_einer_enthaltenen(key):
    h = E.huellen(E.netzinfo(key))
    assert h["tau"] == list(range(C.UMLAUF_LAENGE[key] + 1))
    for klasse in C.OPTIMIERTE:
        for unter in enthalten(key, klasse):
            hinten = [(t, float(h[klasse][t]), float(h[unter][t])) for t in h["tau"] if h[klasse][t] < h[unter][t] - TOL]
            assert not hinten, (klasse, unter, hinten)
        assert (np.diff(h[klasse]) >= -TOL).all(), klasse
        assert (np.asarray(h[klasse]) <= np.asarray(h["schranke"]) + TOL).all(), klasse
    # die getrennt gesuchte Teilklasse ohne Stehen gehört zu „ein Schritt“
    for quelle in C.TAU_VORGERECHNET[key]:
        kurve = K.wertkurve(D.kette(key, quelle, "eins_ohne"), C.UMLAUF_LAENGE[key])
        assert (h["eins"] >= kurve - TOL).all(), quelle


def eingesetzt(key) -> dict:
    """Je Klasse alle Kandidaten als Matrizen im Zustandsraum dieser Klasse: [(Strategie, τ_max)]."""
    info = E.netzinfo(key)
    g, weg, L = info.g, list(info.weg), info.L
    ham = mit_rundtour_ohne_wiederholung(key)
    taus = C.TAU_VORGERECHNET[key]
    ort_eins = D.zustandsraum(key, "eins", g)[0]
    ohne = optimierer.suche_kanten(g, False)
    basis_ohne = ohne.matrix(np.zeros(len(ohne.zi)))                  # jeder erlaubte Nachfolger gleich wahrscheinlich
    umkehr = S.umkehr_werte(info.weg, g.n, L)
    beste_q = sorted({S.Q_RASTER[int(np.argmax(umkehr[:, t]))] for t in range(1, L + 1)})

    phase = [K.strategie(S.umkehr_matrix(L, q), weg * 2, g.n) for q in [0.0] + beste_q]
    phase += [D.kette(key, t, "phase") for t in taus]

    platz_matrizen = [S.irrfahrt(g).P, S.metropolis_hastings(g).P] + [voll(D.zelle(key, t)["klassen"]["platz"], S.irrfahrt(g).P) for t in taus]
    if ham:
        M = np.zeros((g.n, g.n))
        M[weg, weg[1:] + weg[:1]] = 1.0
        platz_matrizen.append(M)
    platz = [K.strategie(P, range(g.n), g.n) for P in platz_matrizen]
    platz += [D.kette(key, t, "platz") for t in taus]

    eins_matrizen = [optimierer.warm_vorwaerts(g, weg, 0.0, True)]                                      # der Umlauf (Hilfssatz)
    eins_matrizen += [optimierer.einbetten_platz(g, P) for P in platz_matrizen]
    eins_matrizen += [optimierer.einbetten_ohne_stehen(g, voll(D.zelle(key, t)["klassen"]["eins_ohne"], basis_ohne)) for t in taus]
    if ham:
        eins_matrizen += [optimierer.einbetten_phase(g, weg, S.umkehr_matrix(L, q)) for q in beste_q]
        eins_matrizen += [optimierer.einbetten_phase(g, weg, voll(D.zelle(key, t)["klassen"]["phase"], S.umkehr_matrix(L, 0.5))) for t in taus]
    eins = [K.strategie(P, ort_eins, g.n) for P in eins_matrizen]
    eins += [D.kette(key, t, "eins") for t in taus]
    return {"phase": phase, "platz": platz, "eins": eins}


@pytest.mark.parametrize("key", C.SCHLUESSEL)
def test_kurven_gleich_den_wirklich_eingesetzten_matrizen(key):
    """Zweiter Rechenweg: Die Kurve jeder Klasse ist an jedem τ das Maximum über die in ihren Zustandsraum eingesetzten Matrizen. So ist die Linie nie
    größer als das, was die Klasse darstellt, und nie kleiner."""
    info = E.netzinfo(key)
    h = E.huellen(info)
    for klasse, ketten in eingesetzt(key).items():
        kurven = []
        for s in ketten:
            assert K.pruefe_strategie(s, info.g) == [], klasse
            kurven.append(K.wertkurve(s, info.L))
        assert np.max(kurven, axis=0) == pytest.approx(h[klasse], abs=1e-9), klasse


@pytest.mark.parametrize("key", C.SCHLUESSEL)
def test_karte_zeigt_an_jedem_tau_den_wert_der_kurve(key):
    info = E.netzinfo(key)
    h = E.huellen(info)
    for klasse in C.OPTIMIERTE:
        for t in range(1, info.L + 1):
            s, _ = E.strategie(info, klasse, t, 0.5)
            assert K.pruefe_strategie(s, info.g) == [], (klasse, t)
            assert K.wert(s, t) == pytest.approx(float(h[klasse][t]), abs=TOL), (klasse, t)
            if t in C.TAU_VORGERECHNET[key]:                           # an den vorgerechneten τ bleibt es die gespeicherte Kette
                assert s is D.kette(key, t, klasse), (klasse, t)


@pytest.mark.parametrize("key", ("hand1", "halle4", "baum"))
def test_karte_auf_dem_zweiten_rechenweg_ueber_matrixpotenzen(key):
    info = E.netzinfo(key)
    h = E.huellen(info)
    for klasse in C.OPTIMIERTE:
        for t in range(1, info.L + 1):
            s = K.beste_klasse(E.strategie(info, klasse, t, 0.5)[0], t)
            F = O.erstbesuche_potenz(s.P, s.ort, info.g.n, t)
            F[np.arange(s.zustaende), s.ort] = np.inf
            assert F.min() == pytest.approx(float(h[klasse][t]), abs=1e-8), (klasse, t)


def test_halle_4x4_bei_tau_13():
    """Der gemeldete Fall: ein Schritt lag unter gedächtnislos, platzabhängig unter der Umkehr-Tour."""
    h = E.huellen(E.netzinfo("halle4"))
    assert h["eins"][13] >= h["platz"][13] - TOL and h["phase"][13] >= h["umkehr"][13] - TOL
    assert h["eins"][13] == pytest.approx(0.620, abs=5e-4) and h["phase"][13] == pytest.approx(0.437, abs=5e-4)


def test_herkunft_der_gezeigten_kette():
    info = E.netzinfo("halle4")
    assert E.ansicht(info, "eins", 12, 0.5).herkunft is None                      # vorgerechnet
    an = E.ansicht(info, "eins", 13, 0.5)
    assert "τ = 13" in an.herkunft and "gedächtnislos" in an.herkunft and "τ = 14" in an.herkunft and an.optimiert_fuer == 14
    assert E.ansicht(info, "tour", 13, 0.5).herkunft is None                      # keine optimierte Klasse
    for key in C.SCHLUESSEL:
        info = E.netzinfo(key)
        for klasse in C.OPTIMIERTE:
            for t in range(1, info.L + 1):
                herkunft = E.ansicht(info, klasse, t, 0.5).herkunft
                assert (herkunft is None) == (t in C.TAU_VORGERECHNET[key]), (key, klasse, t)
