"""Orakel-Tests: Kernrechnungen gegen unabhängige Rechenwege (tests/orakel.py) auf kleinen Zufallsnetzen mit festen Zufalls-Seeds."""

import numpy as np
import pytest

import orakel as O
import stf_constants as C
import stf_daten as D
import stf_kette as K
import stf_netze as N
import stf_strategien as S
import stf_szenario as Z
import stf_wege as W


def zufallsnetz(rng, n: int) -> N.Netz:
    """Zusammenhängendes Netz: ein zufälliger Spannbaum plus zufällige weitere Kanten (kein Neuziehen bis zum Zusammenhang)."""
    kanten = {(int(rng.integers(0, i)), i) for i in range(1, n)}
    for u in range(n):
        for v in range(u + 1, n):
            if rng.random() < 0.3:
                kanten.add((u, v))
    return N.netz("zufall", n, sorted(kanten))


def instanz(seed: int, n_max: int = 5, gedaechtnis_max: int = 2):
    rng = np.random.default_rng(770000 + seed)
    n = int(rng.integers(2, n_max + 1))
    g = zufallsnetz(rng, n)
    m = int(rng.integers(1, gedaechtnis_max + 1))
    P, ort = O.zufallskette(rng, n, N.nachbarn(g), m)
    return g, P, ort


def test_wert_gegen_pfadaufzaehlung_in_bruechen():
    for seed in range(60):
        g, P, ort = instanz(seed, n_max=4)
        s = K.strategie(O.als_float(P), ort, g.n)
        klassen = O.abgeschlossene_klassen(P)
        assert sorted(sorted(int(i) for i in r) for r in K.klassen(s.P)) == sorted(klassen), seed
        for tau in (1, 2, 3):
            erwartet = max(O.wert_aus_pfaden(P, ort, g.n, r, tau) for r in klassen)
            assert K.wert(s, tau) == pytest.approx(float(erwartet), abs=1e-12), (seed, tau)


def test_erstbesuche_und_wertkurve_gegen_matrixpotenzen():
    for seed in range(60):
        g, P, ort = instanz(1000 + seed, n_max=6, gedaechtnis_max=3)
        s = K.strategie(O.als_float(P), ort, g.n)
        kurve = K.wertkurve(s, 9)
        for tau in (1, 4, 9):
            F = O.erstbesuche_potenz(s.P, ort, g.n, tau)
            assert K.erstbesuche(s, tau) == pytest.approx(F, abs=1e-10), (seed, tau)
            erwartet = max(min([F[i, v] for i in r for v in range(g.n) if v != ort[i]] or [1.0]) for r in O.abgeschlossene_klassen(P))
            assert kurve[tau] == pytest.approx(erwartet, abs=1e-10), (seed, tau)


def test_blind_gegen_potenziteration():
    geprueft = 0
    for seed in range(200):
        g, P, ort = instanz(2000 + seed, n_max=5)
        s = K.strategie(O.als_float(P), ort, g.n)
        if len(K.klassen(s.P)) != 1:
            continue
        k = K.beste_klasse(s, 1)
        if len(set(k.ort)) < g.n:
            continue
        pi = O.stationaer_potenz(k.P)
        assert K.stationaer(k.P) == pytest.approx(pi, abs=1e-9), seed
        b = K.blind(s, 3)
        assert b.zeit == pytest.approx(O.blind_zeit_grundmatrix(k.P, k.ort, g.n), rel=1e-7), seed
        F = O.erstbesuche_potenz(k.P, k.ort, g.n, 3)
        F[np.arange(len(k.ort)), k.ort] = 1.0
        assert b.p == pytest.approx(float((pi @ F).mean()), abs=1e-9), seed
        geprueft += 1
        if geprueft == 40:
            break
    assert geprueft == 40


def test_periodische_wege_gegen_abzaehlen():
    rng = np.random.default_rng(31)
    for fall in range(80):
        g = zufallsnetz(rng, int(rng.integers(2, 7)))
        nb = N.nachbarn(g)
        weg = [0]
        while set(weg) != set(range(g.n)) or not N.hat_kante(g, weg[-1], 0):
            weg.append(int(rng.choice(nb[weg[-1]])))
        s = S.weg_strategie(g, weg)
        for tau in (1, 3, 7):
            zeit, p, wert = O.abzaehlen_periodisch(weg, g.n, tau)
            assert W.blind_zeit_weg(weg, g.n) == pytest.approx(zeit), fall
            assert W.p_fenster(weg, g.n, tau) == pytest.approx(p), fall
            assert W.wert_ohne_zufall(weg, g.n, tau) == wert, fall
            assert K.wert(s, tau) == pytest.approx(wert, abs=1e-12), fall
            assert K.blind(s, tau).zeit == pytest.approx(zeit), fall
            assert K.blind(s, tau).p == pytest.approx(p), fall


@pytest.mark.parametrize("key", ["hand2", "hand1", "halle3"])
def test_kuerzester_umlauf_gegen_alle_reihenfolgen(key):
    g = Z.netz_zum_schluessel(key)
    abstand = N.abstaende(g)
    assert O.umlauf_alle_reihenfolgen(abstand) == C.UMLAUF_LAENGE[key] == len(D.umlauf(key))


@pytest.mark.parametrize("key", ["hand2", "hand1", "halle3", "halle4", "baum"])
def test_kuerzester_umlauf_gegen_held_karp(key):
    g = Z.netz_zum_schluessel(key)
    assert O.held_karp(N.abstaende(g)) == C.UMLAUF_LAENGE[key]


@pytest.mark.parametrize("key", ["halle3", "halle4", "halle5", "halle6", "hallen33"])
def test_umlauf_laenge_auf_gittern_durch_untere_schranke(key):
    """Untere Schranke: ein geschlossener Weg durch n Plätze hat mindestens n Schritte, auf einem bipartiten Netz eine gerade Zahl; der gespeicherte Weg
    erreicht sie."""
    g = Z.netz_zum_schluessel(key)
    abstand = N.abstaende(g)
    assert all((abstand[0, u] + abstand[0, v]) % 2 == 1 for u, v in g.kanten)          # bipartit
    schranke = g.n + g.n % 2
    weg = D.umlauf(key)
    assert W.ist_geschlossener_weg(g, weg) and len(weg) == schranke == C.UMLAUF_LAENGE[key]


def test_umlauf_laenge_auf_dem_baum():
    """Auf einem Baum benutzt jeder geschlossene Weg durch alle Plätze jede Kante mindestens zweimal."""
    g = Z.netz_zum_schluessel("baum")
    assert C.UMLAUF_LAENGE["baum"] == 2 * len(g.kanten) == len(D.umlauf("baum"))
    assert W.ist_geschlossener_weg(g, D.umlauf("baum"))


def test_satz_4_vollstaendig_auf_kleinen_netzen():
    """Auf allen zusammenhängenden Netzen mit 2 bis 5 Plätzen (Graphen-Atlas, bis auf Isomorphie): Bei beliebiger Periode und mit Stehen gibt es keinen
    Weg ohne Zufall mit allen Lücken ≤ L − 1; mit L gibt es einen."""
    nx = pytest.importorskip("networkx")
    netze = [h for h in nx.graph_atlas_g() if 2 <= h.number_of_nodes() <= 5 and nx.is_connected(h)]
    assert len(netze) == 1 + 2 + 6 + 21
    for h in netze:
        n = h.number_of_nodes()
        nb = [sorted(h.neighbors(u)) for u in range(n)]
        g = N.netz("a", n, list(h.edges()))
        L = O.umlauf_alle_reihenfolgen(N.abstaende(g))
        assert not O.periodischer_weg_mit_luecken_bis(nb, L - 1), h.edges()
        assert O.periodischer_weg_mit_luecken_bis(nb, L), h.edges()


def test_umkehr_alle_q_auf_einmal_gegen_einzeln():
    for key in ("hand1", "halle3", "baum"):
        g = Z.netz_zum_schluessel(key)
        weg = D.umlauf(key)
        raster = (0.01, 0.17, 0.5, 0.99)
        alle = S.umkehr_werte(weg, g.n, 8, raster)
        for i, q in enumerate(raster):
            s = S.umkehr(g, weg, q)
            for tau in (3, 8):
                F = O.erstbesuche_potenz(s.P, s.ort, g.n, tau)
                erwartet = min(F[z, v] for z in range(len(s.ort)) for v in range(g.n) if v != s.ort[z])
                assert alle[i, tau] == pytest.approx(erwartet, abs=1e-10), (key, q, tau)


def test_gradient_des_optimierers_gegen_finite_differenzen():
    """Nur Bauwerkzeug: Der Gradient der glatten Untergrenze (dicht und dünn besetzt) stimmt mit zentralen Differenzen überein."""
    optimierer = pytest.importorskip("optimierer")
    g = N.handnetz(1)
    suche = optimierer.suche_kanten(g, True)
    theta = np.random.default_rng(4).normal(size=len(suche.zi))
    alt = optimierer.DICHT_BIS
    try:
        for grenze in (1000, 0):
            optimierer.DICHT_BIS = grenze
            wert, grad = suche.ziel(theta, 5, 40.0)
            for i in range(0, len(theta), 5):
                h = np.zeros_like(theta)
                h[i] = 1e-6
                fd = (suche.ziel(theta + h, 5, 40.0)[0] - suche.ziel(theta - h, 5, 40.0)[0]) / 2e-6
                assert grad[i] == pytest.approx(fd, abs=1e-6), (grenze, i)
    finally:
        optimierer.DICHT_BIS = alt
