"""Eigenschaften auf je 50 Zufallsketten (fester Zufalls-Seed): die Sätze als Ungleichungen, Monotonie, Umnummerieren, Spiegeln."""

import numpy as np
import pytest

import optimierer
import orakel as O
import stf_kette as K
import stf_netze as N
import stf_strategien as S
import stf_szenario as Z
import stf_wege as W
from test_oracle_zufallsstreife import zufallsnetz


def faelle(anzahl: int = 50, seed: int = 88):
    rng = np.random.default_rng(seed)
    for fall in range(anzahl):
        n = int(rng.integers(2, 7))
        g = zufallsnetz(rng, n)
        P, ort = O.zufallskette(rng, n, N.nachbarn(g), int(rng.integers(1, 4)))
        yield fall, rng, g, K.strategie(O.als_float(P), ort, n)


def test_satz_1_blinde_zeit_und_wahrscheinlichkeit():
    for fall, _, g, s in faelle():
        for tau in (0, 1, 2, 4):
            b = K.blind(s, tau)
            assert b.zeit >= (g.n - 1) / 2 - 1e-9, fall
            assert b.p <= min(1.0, (tau + 1) / g.n) + 1e-9, (fall, tau)


def test_satz_1_auf_jedem_einzelnen_weg_auch_ohne_eingeschwungenen_betrieb():
    """Der Beweis gilt für jeden einzelnen Weg: Erstbesuchszeiten sind verschieden. Zufällige Wege (auch nicht periodisch, mit Stehen)."""
    rng = np.random.default_rng(5)
    for fall in range(300):
        n = int(rng.integers(2, 8))
        weg = rng.integers(0, n, size=int(rng.integers(1, 40)))
        sigma = np.array([next((t for t, x in enumerate(weg) if x == v), np.inf) for v in range(n)])
        assert sigma.mean() >= (n - 1) / 2, fall
        for tau in range(len(weg)):
            assert (sigma <= tau).sum() <= tau + 1, (fall, tau)


def test_satz_2_obere_schranke():
    for fall, _, g, s in faelle():
        kurve = K.wertkurve(s, g.n - 1)
        for tau in range(g.n):
            assert kurve[tau] <= tau / (g.n - 1) + 1e-9, (fall, tau)


def test_satz_2_ist_auf_dem_vollstaendigen_netz_bei_tau_1_scharf():
    for n in (2, 3, 5, 8):
        g = N.netz("K", n, [(i, j) for i in range(n) for j in range(i + 1, n)])
        assert K.wert(S.irrfahrt(g), 1) == pytest.approx(1 / (n - 1))


def test_satz_3_unter_dem_durchmesser_null():
    for fall, _, g, s in faelle():
        for tau in range(N.durchmesser(g)):
            assert K.wert(s, tau) == pytest.approx(0, abs=1e-12), (fall, tau)


def test_wert_waechst_mit_tau_und_bleibt_zwischen_0_und_1():
    for fall, _, _, s in faelle():
        kurve = K.wertkurve(s, 12)
        assert (np.diff(kurve) >= -1e-12).all() and kurve.min() >= 0 and kurve.max() <= 1, fall
        assert kurve[7] == pytest.approx(K.wert(s, 7), abs=1e-12)


def test_umnummerieren_aendert_nichts():
    eine_klasse = sum(len(K.klassen(s.P)) == 1 for _, _, _, s in faelle())
    assert eine_klasse >= 30                        # Wächter: der zweite Teil des Tests läuft in den meisten Fällen
    for fall, rng, g, s in faelle():
        p = rng.permutation(s.zustaende)
        v = rng.permutation(g.n)
        t = K.strategie(s.P[np.ix_(p, p)], v[s.ort[p]], g.n)
        assert K.wert(t, 4) == pytest.approx(K.wert(s, 4), abs=1e-12), fall
        if len(K.klassen(s.P)) == 1:       # bei gleich guten Klassen entscheidet die kleinste Zustandsnummer, das hängt an der Nummerierung
            assert sorted(K.informiert(t, 4).je_platz) == pytest.approx(sorted(K.informiert(s, 4).je_platz), abs=1e-12), fall
            assert K.blind(t, 4).zeit == pytest.approx(K.blind(s, 4).zeit), fall


def test_spiegeln_der_tourrichtung_aendert_nichts():
    for key in ("hand2", "hand1", "halle3", "baum"):
        g = Z.netz_zum_schluessel(key)
        import stf_daten as D
        weg = list(D.umlauf(key))
        rueck = weg[::-1]
        for tau in (3, g.n - 1, len(weg) - 1):
            assert K.wert(S.weg_strategie(g, rueck), tau) == K.wert(S.weg_strategie(g, weg), tau)
            assert K.wert(S.umkehr(g, rueck, 0.2), tau) == pytest.approx(K.wert(S.umkehr(g, weg, 0.2), tau), abs=1e-12)


def test_hilfssatz_und_kuerzester_umlauf_als_kette_mit_einem_schritt():
    """Ein kürzester Umlauf benutzt keine gerichtete Kante zweimal und ist deshalb eine Kette auf (Herkunft, Platz) ohne Zufall."""
    import stf_constants as C
    import stf_daten as D
    for key in C.SCHLUESSEL:
        g = Z.netz_zum_schluessel(key)
        weg, L = D.umlauf(key), C.UMLAUF_LAENGE[key]
        assert W.doppelte_gerichtete_kanten(weg) == 0, key
        M = optimierer.warm_vorwaerts(g, weg, 0.0, True)
        zust = S.kanten_zustaende(g, True)
        kette = K.strategie(M, [v for _, v in zust], g.n)
        assert [K.wert(kette, L - 2), K.wert(kette, L - 1)] == [0, 1], key


def test_hilfssatz_der_beweisschritt_an_einem_laengeren_weg():
    """Läuft ein Weg eine gerichtete Kante zweimal, gibt der Beweis einen um 2 kürzeren Weg: hier an zufälligen geschlossenen Wegen geprüft."""
    rng = np.random.default_rng(17)
    geprueft = 0
    for _ in range(3000):
        g = zufallsnetz(rng, int(rng.integers(3, 6)))
        nb = N.nachbarn(g)
        weg = [0]
        for _ in range(60):
            weg.append(int(rng.choice(nb[weg[-1]])))
            if set(weg) == set(range(g.n)) and N.hat_kante(g, weg[-1], 0):
                break
        if not W.ist_geschlossener_weg(g, weg) or W.doppelte_gerichtete_kanten(weg) == 0:
            continue
        L = len(weg)
        kanten = [(weg[i], weg[(i + 1) % L]) for i in range(L)]
        i, j = next((i, j) for i in range(L) for j in range(i + 1, L) if kanten[i] == kanten[j])
        doppelt = weg + weg
        w1 = doppelt[i + 1: j + 1]            # von b nach a
        w2 = doppelt[j + 1: i + L + 1]        # von b nach a
        neu = w1[:-1] + w2[::-1][:-1]
        assert len(neu) == L - 2 and W.ist_geschlossener_weg(g, neu)
        geprueft += 1
    assert geprueft > 200


def test_satz_4_teil_2_an_zufaelligen_wegen():
    rng = np.random.default_rng(23)
    for fall in range(200):
        g = zufallsnetz(rng, int(rng.integers(2, 7)))
        nb = N.nachbarn(g)
        L = O.umlauf_alle_reihenfolgen(N.abstaende(g))
        weg = [0]
        while set(weg) != set(range(g.n)) or not (N.hat_kante(g, weg[-1], 0) or weg[-1] == 0):
            weg.append(int(rng.choice(nb[weg[-1]] + [weg[-1]])))
        assert W.groesste_luecke(weg, g.n) >= L, fall


def test_einbettungen_stellen_dieselbe_strategie_dar():
    g = N.gitter(4)
    import stf_daten as D
    weg = D.umlauf("halle4")
    irr = S.irrfahrt(g)
    zust = S.kanten_zustaende(g, True)
    eingebettet = K.strategie(optimierer.einbetten_platz(g, irr.P), [v for _, v in zust], g.n)
    phase = S.umkehr(g, weg, 0.2)
    als_kante = K.strategie(optimierer.einbetten_phase(g, weg, phase.P), [v for _, v in zust], g.n)
    ohne = S.kanten_zustaende(g, False)
    P0 = optimierer.warm_vorwaerts(g, weg, 0.2, False)
    mit = K.strategie(optimierer.einbetten_ohne_stehen(g, P0), [v for _, v in zust], g.n)
    k0 = K.strategie(P0, [v for _, v in ohne], g.n)
    for tau in (6, 10, 15):
        assert K.wert(eingebettet, tau) == pytest.approx(K.wert(irr, tau), abs=1e-12)
        assert K.wert(als_kante, tau) == pytest.approx(K.wert(phase, tau), abs=1e-12)
        assert K.wert(mit, tau) >= K.wert(k0, tau) - 1e-12
    assert K.blind(als_kante, 6).zeit == pytest.approx(K.blind(phase, 6).zeit)


def test_umlauf_mit_wiederholung_laesst_die_umkehr_nicht_einbetten():
    import stf_daten as D
    assert not optimierer.phase_ist_darstellbar(D.umlauf("halle5"))
    with pytest.raises(ValueError):
        optimierer.einbetten_phase(N.gitter(5), D.umlauf("halle5"), S.umkehr_matrix(26, 0.1))
