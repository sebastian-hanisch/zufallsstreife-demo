"""Netze: Zahlen, die man an den Netzen abzählen kann."""

import pytest

import stf_netze as N
import stf_szenario as Z
import stf_constants as C


def test_handnetze(hand1, hand2):
    assert (hand1.n, len(hand1.kanten), len(hand2.kanten)) == (6, 7, 8)
    assert [len(x) for x in N.nachbarn(hand2)] == [3, 2, 3, 3, 2, 3]
    assert N.durchmesser(hand1) == N.durchmesser(hand2) == 3
    assert N.abstaende(hand2)[1, 4] == 3


@pytest.mark.parametrize("a", [3, 4, 5, 6])
def test_halle(a):
    g = N.gitter(a)
    assert g.n == a * a and len(g.kanten) == 2 * a * (a - 1)
    assert N.durchmesser(g) == 2 * (a - 1)


def test_zwei_hallen_familie_k2():
    assert N.tuerzeilen(3, 2) == [0, 2] and N.tuerzeilen(4, 1) == [2] and N.tuerzeilen(5, 2) == [1, 3]
    g = N.zwei_hallen_k(3, 2)
    assert g.n == 18 and len(g.kanten) == 2 * 12 + 2 and N.durchmesser(g) == 7
    assert N.hat_kante(g, N.hallenknoten(3, 0, 0, 2), N.hallenknoten(3, 1, 0, 0))
    assert not N.hat_kante(g, N.hallenknoten(3, 0, 1, 2), N.hallenknoten(3, 1, 1, 0))


def test_binaerbaum():
    g = N.binaerbaum(4)
    assert g.n == 15 and len(g.kanten) == 14 and N.durchmesser(g) == 6 and N.ist_zusammenhaengend(g)
    assert sorted(len(x) for x in N.nachbarn(g)) == [1] * 8 + [2] + [3] * 6


@pytest.mark.parametrize("key", C.SCHLUESSEL)
def test_durchmesser_wie_in_den_konstanten(key):
    g = Z.netz_zum_schluessel(key)
    assert N.durchmesser(g) == C.DURCHMESSER[key]
    assert N.ist_zusammenhaengend(g)


@pytest.mark.parametrize("kanten", [[(0, 0)], [(0, 1), (1, 0)], [(0, 3)]])
def test_ungueltige_kanten_werden_abgewiesen(kanten):
    with pytest.raises(ValueError):
        N.netz("x", 3, kanten)


def test_unzusammenhaengend():
    g = N.netz("x", 4, [(0, 1), (2, 3)])
    assert not N.ist_zusammenhaengend(g)
    with pytest.raises(ValueError):
        N.durchmesser(g)


def test_unbekannter_schluessel():
    with pytest.raises(ValueError):
        Z.netz_zum_schluessel("nirgends")
