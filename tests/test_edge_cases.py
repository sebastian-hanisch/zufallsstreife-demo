"""Randfälle: zwei Plätze, τ = 0, mehrere abgeschlossene Klassen, transiente Zustände, Stehenbleiben, nie besuchte Plätze, Abschneiden, Prüfer."""

import numpy as np
import pytest

import stf_constants as C
import stf_daten as D
import stf_kette as K
import stf_netze as N
import stf_strategien as S
import stf_szenario as Z
import stf_wege as W


def test_zwei_plaetze():
    g = N.netz("n2", 2, [(0, 1)])
    tour = S.weg_strategie(g, [0, 1])
    assert [K.wert(tour, t) for t in (0, 1, 2)] == [0, 1, 1]
    b = K.blind(tour, 0)
    assert b.zeit == pytest.approx(0.5) and b.p == pytest.approx(0.5)
    assert K.wert(S.irrfahrt(g), 1) == pytest.approx(1)                      # nur ein Nachbar: die Irrfahrt muss gehen
    assert K.wert(S.metropolis_hastings(g), 3) == pytest.approx(1)


def test_tau_null_nur_der_eigene_platz():
    g = N.handnetz(2)
    s = S.irrfahrt(g)
    assert K.wert(s, 0) == 0
    assert K.blind(s, 0).p == pytest.approx(1 / 6)
    with pytest.raises(ValueError):
        K.erstbesuche(s, -1)


def test_q_null_hat_zwei_klassen_und_zaehlt_eine_richtung():
    g = N.handnetz(2)
    s = S.umkehr(g, (0, 1, 2, 3, 4, 5), 0.0)
    assert [len(r) for r in K.klassen(s.P)] == [6, 6]
    assert [K.wert(s, 4), K.wert(s, 5)] == [0, 1]
    assert len(K.beste_klasse(s, 5).ort) == 6
    assert K.blind(s, 1).zeit == pytest.approx(2.5)


def test_q_eins_pendelt_auf_einer_kante():
    g = N.handnetz(2)
    s = S.umkehr(g, (0, 1, 2, 3, 4, 5), 1.0)
    assert K.wert(s, 50) == 0
    assert K.blind(s, 1).zeit == np.inf


def test_die_streife_waehlt_die_beste_klasse():
    P = np.zeros((4, 4))
    P[0, 0] = 1.0                       # Klasse A: bleibt an Platz 0
    P[1, 2] = P[2, 1] = 1.0             # Klasse B: pendelt zwischen den Plätzen 0 und 1
    P[3, 0] = P[3, 1] = 0.5             # transient
    s = K.strategie(P, [0, 0, 1, 1], 2)
    info = K.informiert(s, 1)
    assert info.klasse == (1, 2) and info.wert == 1
    assert K.informiert(s, 0).wert == 0
    assert K.blind(s, 1).zeit == pytest.approx(0.5)


def test_nie_besuchter_platz_gibt_unendlich():
    s = K.strategie(np.array([[1.0]]), [0], 3)
    b = K.blind(s, 5)
    assert b.zeit == np.inf and b.p == pytest.approx(1 / 3)
    assert K.wert(s, 5) == 0


def test_abschneiden_gehoert_zur_strategie():
    P = np.array([[1 - 1e-10, 1e-10], [1.0, 0.0]])
    s = K.strategie(P, [0, 1], 2)
    assert s.P[0, 1] == 0 and s.P[0, 0] == 1
    assert K.strategie(np.array([[1 - 1e-8, 1e-8], [1.0, 0.0]]), [0, 1], 2).P[0, 1] > 0
    with pytest.raises(ValueError):
        K.abschneiden(np.zeros((2, 2)))


def test_umlauf_mit_leck_ist_eine_andere_strategie():
    """Ein Umlauf, der mit Wahrscheinlichkeit 10⁻⁶ abweicht, hat nicht mehr den Wert 1: Der informierte Angreifer wartet auf die seltenen Zustände."""
    import optimierer
    g = Z.netz_zum_schluessel("halle5")
    weg = D.umlauf("halle5")
    ort = [v for _, v in S.kanten_zustaende(g, False)]
    ohne = K.strategie(optimierer.warm_vorwaerts(g, weg, 0.0, False), ort, g.n)
    leck = K.strategie(optimierer.warm_vorwaerts(g, weg, 1e-6, False), ort, g.n)
    assert K.wert(ohne, 25) == 1
    assert 0.5 < K.wert(leck, 25) < 0.9


def test_pruefer_findet_verletzungen():
    g = N.handnetz(1)
    assert K.pruefe_strategie(S.irrfahrt(g), g) == []
    sprung = np.zeros((6, 6))
    sprung[:, 0] = 1.0
    assert any("keine Kante" in f for f in K.pruefe_strategie(K.strategie(sprung, range(6), 6), g))
    s = S.irrfahrt(g)
    kaputt = K.Strategie(s.P * 0.5, s.ort, 6, s.namen)
    assert any("Zeilensumme" in f for f in K.pruefe_strategie(kaputt, g))
    assert K.pruefe_strategie(S.irrfahrt(N.gitter(3)), g) == ["Plätze passen nicht zum Netz"]


def test_einschraenken_nur_auf_abgeschlossene_mengen():
    with pytest.raises(ValueError):
        K.einschraenken(S.irrfahrt(N.handnetz(1)), [0, 1])


def test_nie_besuchter_platz_in_wegformeln():
    assert W.groesste_luecke([0, 1], 3) == float("inf")
    assert W.wert_ohne_zufall([0, 1], 3, 10) == 0
    assert W.blind_zeit_weg([0, 1], 3) == float("inf")


def test_groesstes_netz_am_reglermaximum():
    """Halle 6×6 bei τ = L = 36 mit der größten Kette (ein Schritt Gedächtnis): läuft durch, Werte bleiben in [0, 1]."""
    s = D.kette("halle6", 35, C.STRATEGIE_EINS)
    info = K.informiert(s, 36)
    assert 0 <= info.wert <= 1 and info.je_platz.shape == (36,)
    assert np.isfinite(K.blind(s, 36).zeit)
