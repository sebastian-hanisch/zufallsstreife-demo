"""Handrechnungen am Netz „zwei Hallen“ (Brüche von Hand; jeder Sollwert steht als Rechnung im Test)."""

import itertools
import math

import numpy as np
import pytest

import stf_evaluation as E
import stf_kette as K
import stf_netze as N
import stf_strategien as S
import stf_wege as W
from conftest import RUNDWEG, UMLAUF_EINE_TUER

b = pytest.approx


def test_beide_umlaeufe_sind_begehbar(hand1, hand2):
    assert W.ist_geschlossener_weg(hand2, RUNDWEG) and W.ist_geschlossener_weg(hand1, UMLAUF_EINE_TUER)
    assert not W.ist_geschlossener_weg(hand1, RUNDWEG)                     # ohne die Tür 5–0 ist der Rundweg kein Weg
    assert sum({a, c} == {2, 3} for a, c in zip(UMLAUF_EINE_TUER, UMLAUF_EINE_TUER[1:] + UMLAUF_EINE_TUER[:1])) == 2
    assert W.doppelte_gerichtete_kanten(UMLAUF_EINE_TUER) == 0


def test_kuerzester_umlauf_per_vollstaendiger_aufzaehlung(hand1, hand2):
    for g, laenge in ((hand2, 6), (hand1, 8)):
        for kuerzer in range(g.n, laenge):
            assert W.alle_umlaeufe(g, kuerzer) == ([], True)
        wege, vollstaendig = W.alle_umlaeufe(g, laenge)
        assert vollstaendig and wege and all(W.ist_geschlossener_weg(g, w) and W.doppelte_gerichtete_kanten(w) == 0 for w in wege)


# --- Rundtour auf dem Netz mit zwei Türen --------------------------------------------------------------------------------------------------------

def test_tour_blind(hand2):
    tour = S.weg_strategie(hand2, RUNDWEG)
    assert W.blind_zeit_weg(RUNDWEG, 6) == b(5 / 2)
    assert K.blind(tour, 1).zeit == b(5 / 2)
    for tau in range(1, 6):
        assert W.p_fenster(RUNDWEG, 6, tau) == b((tau + 1) / 6)
        assert K.blind(tour, tau).p == b((tau + 1) / 6)


def test_tour_informiert_null_bis_vier_eins_ab_fuenf(hand2):
    tour = S.weg_strategie(hand2, RUNDWEG)
    assert [K.wert(tour, t) for t in range(1, 7)] == [0, 0, 0, 0, 1, 1]
    assert [W.wert_ohne_zufall(RUNDWEG, 6, t) for t in range(1, 7)] == [0, 0, 0, 0, 1, 1]


# --- Eine Tür: Umlauf mit Wiederholung -------------------------------------------------------------------------------------------------------------

def test_eine_tuer_luecken_und_blinde_zeit(hand1):
    lue = W.luecken(UMLAUF_EINE_TUER, 6)
    assert sorted(lue[2]) == [3, 5] and sorted(lue[3]) == [3, 5] and lue[0] == [8]
    # Plätze 0, 1, 4, 5: Lücke 8 → 8·7/2/8 = 7/2; Plätze 2, 3: (3·2/2 + 5·4/2)/8 = 13/8
    soll = (4 * 7 / 2 + 2 * 13 / 8) / 6
    assert soll == b(23 / 8)
    assert W.blind_zeit_weg(UMLAUF_EINE_TUER, 6) == b(23 / 8)
    assert K.blind(S.weg_strategie(hand1, UMLAUF_EINE_TUER), 1).zeit == b(23 / 8)
    assert W.blind_zeit_weg(UMLAUF_EINE_TUER, 6) != b((8 - 1) / 2)            # nicht (L − 1)/2


@pytest.mark.parametrize("faktor", [1 - 8e-16, 1.0, 1 + 8e-16])
def test_eine_tuer_anzeige_haengt_nicht_an_der_letzten_stelle_des_gleichungssystems(hand1, monkeypatch, faktor):
    # 23/8 = 2,875 liegt genau zwischen 2,87 und 2,88; je nach Rechenkern lieferte np.linalg.solve 2,875 oder 2,874999999999999 (CI-Fehler 30.11.2026)
    echt = np.linalg.solve
    monkeypatch.setattr(np.linalg, "solve", lambda a, c: echt(a, c) * faktor)
    zeit = K.blind(S.weg_strategie(hand1, UMLAUF_EINE_TUER), 1).zeit
    assert zeit == 23 / 8 and E.schritte(zeit) == "2,88"


def test_eine_tuer_perfekt_ab_sieben(hand1):
    tour = S.weg_strategie(hand1, UMLAUF_EINE_TUER)
    assert [K.wert(tour, t) for t in (5, 6, 7)] == [0, 0, 1]
    assert [W.wert_ohne_zufall(UMLAUF_EINE_TUER, 6, t) for t in (5, 6, 7)] == [0, 0, 1]


# --- Zufallsketten ---------------------------------------------------------------------------------------------------------------------------------

def test_unter_dem_durchmesser_ist_jeder_wert_null(hand2):
    ketten = [S.irrfahrt(hand2), S.metropolis_hastings(hand2), S.umkehr(hand2, RUNDWEG, 0.5), S.weg_strategie(hand2, RUNDWEG)]
    assert [K.wert(s, 2) for s in ketten] == [0, 0, 0, 0]


def test_zufallsweg_auf_dem_rundweg_tau_3_alle_acht_richtungsfolgen(hand2):
    for abstand, soll in ((1, 5 / 8), (2, 1 / 4), (3, 1 / 4)):
        treffer = 0
        for richtungen in itertools.product((1, -1), repeat=3):
            ort, gefunden = 0, False
            for r in richtungen:
                ort = (ort + r) % 6
                gefunden = gefunden or ort == abstand
            treffer += gefunden
        assert treffer / 8 == soll
        s = S.umkehr(hand2, RUNDWEG, 0.5)
        F = K.erstbesuche(s, 3)
        assert F[0, abstand] == b(soll)                                      # Zustand 0: Stelle 0 des Rundwegs, vorwärts
    assert K.wert(S.umkehr(hand2, RUNDWEG, 0.5), 3) == b(1 / 4)


def test_irrfahrt_und_metropolis_tau_3(hand2):
    mh = S.metropolis_hastings(hand2)
    assert all(sorted(x for x in zeile if x > 0) == b([1 / 3] * 3) for zeile in mh.P)          # jede Zeile drei Einträge 1/3
    assert K.stationaer(mh.P) == b(np.full(6, 1 / 6))
    irr = S.irrfahrt(hand2)
    assert K.stationaer(irr.P) == b(np.array([3, 2, 3, 3, 2, 3]) / 16)
    assert K.wert(irr, 3) == b(1 / 9)
    assert K.wert(mh, 3) == b(2 / 27)
    assert K.wert(S.weg_strategie(hand2, RUNDWEG), 3) == 0


def test_entropie_der_drei_ketten(hand2):
    h_mh = K.entropie(S.metropolis_hastings(hand2), 3)
    h_irr = K.entropie(S.irrfahrt(hand2), 3)
    h_kreis = K.entropie(S.umkehr(hand2, RUNDWEG, 0.5), 3)
    assert h_mh == b(math.log2(3))
    assert h_irr == b(12 / 16 * math.log2(3) + 4 / 16 * 1.0)
    assert h_kreis == b(1.0)
    assert (round(h_mh, 3), round(h_irr, 3)) == (1.585, 1.439)
    assert h_mh > h_irr > h_kreis


@pytest.mark.parametrize("q,soll", [(1 / 3, 4 / 9), (0.5, 1 / 4)])
def test_umkehr_tau_4(hand2, q, soll):
    assert K.wert(S.umkehr(hand2, RUNDWEG, q), 4) == b(soll)


def test_bestes_gemeinsames_q_tau_4_ist_0_32(hand2):
    wert, q = S.beste_umkehr(RUNDWEG, 6, 4)
    assert q == 0.32 and wert == pytest.approx(0.4624, abs=5e-5)
    assert S.beste_umkehr(RUNDWEG, 6, 5) == (pytest.approx(0.9802, abs=5e-5), 0.01)


def test_platzabhaengige_umkehr_tau_4_genau_ein_halb(hand2):
    q = np.zeros(12)
    q[:6] = [0.5 if k % 2 == 0 else 0.0 for k in range(6)]                 # Münze an den Plätzen 0, 2, 4, sonst geradeaus
    q[6:] = q[:6]
    s = S.umkehr(hand2, RUNDWEG, q)
    assert len(K.klassen(s.P)) >= 1 and K.wert(s, 4) == b(1 / 2)


def test_blinde_zeiten_der_ketten(hand2):
    assert K.blind(S.metropolis_hastings(hand2), 1).zeit == pytest.approx(6.35, abs=0.005)
    assert K.blind(S.irrfahrt(hand2), 1).zeit == pytest.approx(5.67, abs=0.005)
    assert K.blind(S.umkehr(hand2, RUNDWEG, 0.5), 1).zeit == b(35 / 6)


def test_q_ein_halb_ist_die_gedaechtnislose_kette_auf_dem_rundweg(hand2):
    P = np.zeros((6, 6))
    for k in range(6):
        P[k, (k + 1) % 6] = P[k, (k - 1) % 6] = 0.5
    kreis = K.strategie(P, range(6), 6)
    mit_richtung = S.umkehr(hand2, RUNDWEG, 0.5)
    for tau in range(1, 8):
        assert K.wert(kreis, tau) == b(K.wert(mit_richtung, tau))
    assert K.blind(kreis, 3).zeit == b(K.blind(mit_richtung, 3).zeit)
    assert K.blind(kreis, 3).p == b(K.blind(mit_richtung, 3).p)


def test_schlechtester_zustand_hat_wirklich_den_wert(hand2):
    s = S.irrfahrt(hand2)
    info = K.informiert(s, 3)
    assert K.erstbesuche(s, 3)[info.zustand, info.platz] == b(info.wert)
    assert int(s.ort[info.zustand]) != info.platz
    assert info.je_platz.min() == b(info.wert) and info.je_platz[info.platz] == b(info.wert)


def test_metropolis_mit_ungleichem_ziel_trifft_das_ziel():
    g = N.gitter(3)
    ziel = np.arange(1, 10) / 45
    assert K.besuchsanteile(S.metropolis_hastings(g, ziel)) == pytest.approx(ziel, rel=1e-9)
