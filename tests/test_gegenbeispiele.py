"""Zwei Gegenbeispiele in Brüchen: Ein kürzester Umlauf ist bei der blinden mittleren Zeit nicht immer das Beste.

Gerechnet wird durch Abzählen (je Startzeit einer Periode und je Platz die Schritte bis zum nächsten Besuch), zur Probe noch einmal mit `stf_kette.blind`.

(a) Gewichtete Plätze (Gitter 4×5 aus dem Kasten): Ein längerer geschlossener Weg liegt unter jeder Rundtour ohne Wiederholung.
(b) Gleich wahrscheinliche Plätze: vollständiges Netz mit 16 Plätzen und je einem Blatt an 6 davon. Ein längerer geschlossener Weg liegt unter jedem
    kürzesten Umlauf. Für die Netze der Demo ist damit nichts entschieden."""

import itertools
from fractions import Fraction

import pytest

import stf_evaluation as E
import stf_kette as K
import stf_netze as N
import stf_strategien as S
import stf_wege as W

KERN, BLAETTER = 16, 6                      # Plätze 0 … 15: jeder mit jedem; Platz 16 + j ist das Blatt am Platz j

# (a): 28 Schritte auf dem Gitter 4×5, jeder der drei schweren Plätze kommt zweimal vor
LANGER_WEG_GITTER = [3, 4, 9, 14, 13, 12, 17, 16, 15, 10, 5, 0, 1, 2, 7, 8, 9, 14, 19, 18, 17, 16, 11, 6, 5, 0, 1, 2]

# (b): 94 Schritte (jedes Blatt dreimal, jeder Platz ohne Blatt viermal), mit einer lokalen Suche gefunden
LANGER_WEG_BLAETTER = [
    12, 13, 5, 21, 5, 14, 15, 6, 0, 16, 0, 7, 8, 1, 17, 1, 9, 10, 2, 18, 2, 11, 12, 13, 3, 19, 3, 14, 4, 20, 4, 15, 6, 5, 21, 5, 7, 8, 9, 0, 16, 0,
    10, 11, 1, 17, 1, 12, 13, 2, 18, 2, 14, 15, 6, 3, 19, 3, 7, 8, 4, 20, 4, 9, 5, 21, 5, 10, 11, 12, 13, 0, 16, 0, 14, 15, 1, 17, 1, 6, 7, 2, 18, 2,
    8, 9, 3, 19, 3, 10, 11, 4, 20, 4]


def zeit_durch_abzaehlen(weg, gewichte) -> Fraction:
    """Gewichtete mittlere Schritte bis zum nächsten Besuch bei gleich verteilter Startzeit; 0, wenn die Streife schon dort steht."""
    P = len(weg)
    summe = Fraction(0)
    for v, w in enumerate(gewichte):
        schritte = sum(next(t for t in range(P) if weg[(t0 + t) % P] == v) for t0 in range(P))
        summe += w * Fraction(schritte, P)
    return summe


def summe_der_luecken(weg, n: int) -> int:
    """Σ über alle Plätze und Besuchslücken g von g·(g−1) (ganzzahlig, für die vollständige Aufzählung)."""
    P, erst, letzt, summe = len(weg), {}, {}, 0
    for i, v in enumerate(weg):
        if v in letzt:
            summe += (i - letzt[v]) * (i - letzt[v] - 1)
        else:
            erst[v] = i
        letzt[v] = i
    assert len(erst) == n
    return summe + sum((erst[v] + P - letzt[v]) * (erst[v] + P - letzt[v] - 1) for v in erst)


def test_gewichtetes_gitter_der_laengere_weg_ist_schneller_als_jede_rundtour():
    gw = E.gewichtet()
    g = gw["g"]
    gewichte = [Fraction(5 if v in E.GEWICHT_PLAETZE else 1, 32) for v in range(g.n)]
    assert [float(x) for x in gewichte] == pytest.approx(list(gw["gewichte"]))
    assert W.ist_geschlossener_weg(g, LANGER_WEG_GITTER) and len(LANGER_WEG_GITTER) == 28
    assert [LANGER_WEG_GITTER.count(v) for v in E.GEWICHT_PLAETZE] == [2, 2, 2]
    assert zeit_durch_abzaehlen(LANGER_WEG_GITTER, gewichte) == Fraction(73, 8)
    assert K.blind(S.weg_strategie(g, LANGER_WEG_GITTER), 1, gw["gewichte"]).zeit == pytest.approx(73 / 8, abs=1e-9)
    # jede Rundtour ohne Wiederholung: jeder Platz einmal in 20 Schritten, also für jeden Platz 19/2 und damit auch gewichtet
    tour = E.gewichtet_umlauf()
    assert zeit_durch_abzaehlen(tour, gewichte) == Fraction(19, 2) > Fraction(73, 8)
    assert gw["zeilen"][0]["zeit"] == pytest.approx(9.5)
    assert list(E.GEWICHT_LANGER_WEG) == LANGER_WEG_GITTER and gw["langer_weg_zeit"] == pytest.approx(73 / 8, abs=1e-9)


def netz_mit_blaettern() -> N.Netz:
    kanten = [(i, j) for i in range(KERN) for j in range(i + 1, KERN)] + [(j, KERN + j) for j in range(BLAETTER)]
    return N.netz("K16 mit 6 Blättern", KERN + BLAETTER, kanten)


def test_vollstaendiges_netz_mit_blaettern_der_laengere_weg_ist_schneller_als_jeder_kuerzeste_umlauf():
    """Länge eines kürzesten Umlaufs: jeder Blattgang zweimal (12) und auf den 16 Kernplätzen mindestens 16 Schritte, also 28. Bei 28 besucht er jeden
    Kernplatz einmal und macht an den 6 Wirten den Abstecher. Im vollständigen Kern sind die Plätze austauschbar, deshalb zählt nur, an welchen der 16
    Stellen der Runde die Wirte stehen: C(16, 6) = 8008 Anordnungen."""
    n = KERN + BLAETTER
    kuerzeste = []
    for wirte in itertools.combinations(range(KERN), BLAETTER):
        weg, blatt = [], KERN
        for k in range(KERN):
            weg.append(k)
            if k in wirte:
                weg += [blatt, k]
                blatt += 1
        assert len(weg) == KERN + 2 * BLAETTER
        kuerzeste.append(Fraction(summe_der_luecken(weg, n), 2 * len(weg) * n))
    assert len(kuerzeste) == 8008 and min(kuerzeste) == Fraction(2001, 154)

    g = netz_mit_blaettern()
    assert W.ist_geschlossener_weg(g, LANGER_WEG_BLAETTER) and len(LANGER_WEG_BLAETTER) == 94
    zeit = zeit_durch_abzaehlen(LANGER_WEG_BLAETTER, [Fraction(1, n)] * n)
    assert zeit == Fraction(6669, 517) < Fraction(2001, 154)
    assert K.blind(S.weg_strategie(g, LANGER_WEG_BLAETTER), 1).zeit == pytest.approx(6669 / 517, abs=1e-9)
