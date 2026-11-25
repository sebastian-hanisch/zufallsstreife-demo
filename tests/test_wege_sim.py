"""Einheiten für Wege, Rundenweg, Strategienbau und die Simulation der Animation."""

import numpy as np
import pytest

import stf_constants as C
import stf_kette as K
import stf_netze as N
import stf_rng as R
import stf_simulation as Sim
import stf_strategien as S
import stf_wege as W
from conftest import RUNDWEG


def test_rundenweg_aufbau():
    assert W.rundenweg([1, 2, 3], 0, 2) == [1, 0, 1, 2, 3, 1, 2, 3]
    assert len(W.rundenweg(list(range(24)), 0, 50)) == 2 + 24 * 50


def test_alle_umlaeufe_grenzen():
    g = N.handnetz(2)
    wege, vollstaendig = W.alle_umlaeufe(g, 6, grenze=1)
    assert len(wege) == 1 and not vollstaendig
    assert W.alle_umlaeufe(g, 5) == ([], True)


def test_umkehr_matrix_von_hand():
    M = S.umkehr_matrix(3, 0.25)
    assert M[0, 1] == 0.75 and M[0, 3 + 2] == 0.25            # Stelle 0 vorwärts: weiter nach 1, oder umkehren nach 2 (rückwärts)
    assert M[3 + 0, 3 + 2] == 0.75 and M[3 + 0, 1] == 0.25    # Stelle 0 rückwärts: weiter nach 2, oder umkehren nach 1
    assert M.sum(axis=1) == pytest.approx(np.ones(6))


def test_kanten_zustaende(hand1):
    ohne = S.kanten_zustaende(hand1, False)
    mit = S.kanten_zustaende(hand1, True)
    assert len(ohne) == 2 * 7 and len(mit) == 2 * 7 + 6 and set(mit) - set(ohne) == {(v, v) for v in range(6)}


def test_beste_umkehr_gleichstand_nimmt_das_kleinste_q():
    wert, q = S.beste_umkehr(RUNDWEG, 6, 2)
    assert wert == 0 and q == C.Q_MIN


def test_zustandsfolge_ist_begehbar_und_vom_seed_abhaengig(hand2):
    s = S.irrfahrt(hand2)
    a = Sim.plaetze(s, 200, 1)
    assert len(a) == 201 and all(N.hat_kante(hand2, x, y) for x, y in zip(a, a[1:]))
    assert a == Sim.plaetze(s, 200, 1) and a != Sim.plaetze(s, 200, 2)


def test_tour_in_der_simulation_laeuft_den_weg(hand2):
    a = Sim.plaetze(S.weg_strategie(hand2, RUNDWEG), 13, 5)
    start = a[0]
    assert a == [(start + i) % 6 for i in range(14)]


def test_simulierte_haeufigkeiten_nahe_der_exakten_wahrscheinlichkeit(hand2):
    """Gegenprobe zur exakten blinden Wahrscheinlichkeit: 4 000 Fenster aus einem langen simulierten Lauf (Band 0,04)."""
    s = S.umkehr(hand2, RUNDWEG, 0.5)
    weg = Sim.plaetze(s, 16004, 11)
    tau = 3
    treffer = [v in weg[t: t + tau + 1] for t in range(0, 16000, 4) for v in range(6)]
    assert np.mean(treffer) == pytest.approx(K.blind(s, tau).p, abs=0.04)


def test_rng_ist_splitmix64():
    # erster Wert der SplitMix64-Folge zum Seed 0 (aus der Definition gerechnet)
    z = 0x9E3779B97F4A7C15
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) % 2 ** 64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) % 2 ** 64
    assert R.SplitMix64(0).next_u64() == z ^ (z >> 31)
