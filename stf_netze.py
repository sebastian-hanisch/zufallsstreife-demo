"""Netze: einfach, ungerichtet, mit Knotennamen und Koordinaten für die Karte (ohne Streamlit, nur numpy).

Übernommen aus dem gemeinsamen Baustein der Reihe „Irrfahrten auf Netzen“ (Demo „Trefferzeit“) und hier auf die Netze dieser Demo gekürzt und ergänzt
(Binärbaum, Abstände, Durchmesser).

Netze:
* Handnetz „zwei Hallen“: Dreiecke {0, 1, 2} und {3, 4, 5}, eine Tür 2–3, auf Wunsch eine zweite Tür 5–0.
* Halle a×a: ein Gitter mit Vierernachbarschaft.
* Zwei Hallen a×a mit k gleichmäßig verteilten Türen (Netzfamilie): Zeilen floor((i + 0,5)·a / k), i = 0 … k−1.
* Verzweigte Gänge: vollständiger Binärbaum mit 15 Plätzen.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Netz:
    name: str
    n: int
    kanten: tuple          # sortierte Paare (u, v) mit u < v
    knoten: tuple          # Name je Knoten
    pos: tuple             # (x, y) je Knoten, nur für die Karte


def netz(name: str, n: int, kanten, knoten=None, pos=None) -> Netz:
    """Netz aus einer Kantenliste; Schleifen, Doppelkanten und Knoten außerhalb 0 … n−1 werden abgewiesen."""
    paare = []
    for u, v in kanten:
        if u == v or not (0 <= u < n and 0 <= v < n):
            raise ValueError(f"ungültige Kante ({u}, {v}) bei {n} Knoten")
        paare.append((min(u, v), max(u, v)))
    if len(set(paare)) != len(paare):
        raise ValueError("doppelte Kante")
    knoten = tuple(str(i) for i in range(n)) if knoten is None else tuple(knoten)
    if pos is None:
        winkel = 2 * np.pi * np.arange(n) / max(n, 1)
        pos = tuple((float(np.cos(w)), float(np.sin(w))) for w in winkel)
    return Netz(name, n, tuple(sorted(paare)), knoten, tuple(pos))


def nachbarn(g: Netz) -> list:
    """Sortierte Nachbarlisten."""
    nb = [[] for _ in range(g.n)]
    for u, v in g.kanten:
        nb[u].append(v)
        nb[v].append(u)
    return [sorted(x) for x in nb]


def hat_kante(g: Netz, u: int, v: int) -> bool:
    return (min(u, v), max(u, v)) in g.kanten


def abstaende(g: Netz) -> np.ndarray:
    """Kürzeste Distanzen in Schritten (Breitensuche je Knoten); −1, wo nicht erreichbar."""
    nb = nachbarn(g)
    D = np.full((g.n, g.n), -1, dtype=np.int64)
    for s in range(g.n):
        D[s, s] = 0
        schlange = [s]
        for u in schlange:
            for v in nb[u]:
                if D[s, v] < 0:
                    D[s, v] = D[s, u] + 1
                    schlange.append(v)
    return D


def ist_zusammenhaengend(g: Netz) -> bool:
    return g.n > 0 and bool((abstaende(g)[0] >= 0).all())


def durchmesser(g: Netz) -> int:
    """Größte kürzeste Distanz zweier Plätze."""
    D = abstaende(g)
    if (D < 0).any():
        raise ValueError("Durchmesser nur auf zusammenhängenden Netzen")
    return int(D.max())


# ----------------------------------------------------------------------------------------------------------------------------------
# Handnetz „zwei Hallen“
# ----------------------------------------------------------------------------------------------------------------------------------

HANDNETZ_POS = ((0.0, 1.4), (0.0, 0.0), (1.2, 0.7), (2.8, 0.7), (4.0, 0.0), (4.0, 1.4))


def handnetz(tueren: int = 1) -> Netz:
    """Dreiecke {0,1,2} und {3,4,5}; Tür 2–3, bei zwei Türen zusätzlich 5–0."""
    if tueren not in (1, 2):
        raise ValueError("Handnetz mit einer oder zwei Türen")
    kanten = [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5), (2, 3)]
    if tueren == 2:
        kanten.append((0, 5))
    zusatz = "zwei Türen" if tueren == 2 else "eine Tür"
    return netz(f"Handnetz zwei Hallen, {zusatz}", 6, kanten, pos=HANDNETZ_POS)


# ----------------------------------------------------------------------------------------------------------------------------------
# Gitter und zwei Hallen
# ----------------------------------------------------------------------------------------------------------------------------------

def gitter(a: int, b: int = None, name: str = None) -> Netz:
    """Gitter mit a Zeilen und b Spalten (Standard: a×a), Vierernachbarschaft; Knoten zeilenweise nummeriert."""
    b = a if b is None else b
    kanten, namen, pos = [], [], []
    for z in range(a):
        for s in range(b):
            u = z * b + s
            if z + 1 < a:
                kanten.append((u, u + b))
            if s + 1 < b:
                kanten.append((u, u + 1))
            namen.append(f"({z},{s})")
            pos.append((float(s), float(a - 1 - z)))
    return netz(name or f"Halle {a}×{b}", a * b, kanten, namen, pos)


def hallenknoten(a: int, halle: int, zeile: int, spalte: int) -> int:
    """Knotennummer in den zwei Hallen: erst die linke Halle zeilenweise, dann die rechte."""
    if not (halle in (0, 1) and 0 <= zeile < a and 0 <= spalte < a):
        raise ValueError("Platz außerhalb der Halle")
    return halle * a * a + zeile * a + spalte


def tuerzeilen(a: int, k: int) -> list:
    """Zeilen der k gleichmäßig verteilten Türen: floor((i + 0,5)·a / k), in ganzen Zahlen gerechnet."""
    if not 1 <= k <= a:
        raise ValueError("1 bis a Türen")
    return [((2 * i + 1) * a) // (2 * k) for i in range(k)]


def zwei_hallen_k(a: int, k: int) -> Netz:
    """Zwei Gitter a×a; je eine Tür zwischen rechter Spalte links und linker Spalte rechts in den Zeilen tuerzeilen(a, k)."""
    if a < 2:
        raise ValueError("a mindestens 2")
    kanten, namen, pos = [], [], []
    for h, buchstabe in enumerate("LR"):
        for z in range(a):
            for s in range(a):
                u = hallenknoten(a, h, z, s)
                if z + 1 < a:
                    kanten.append((u, hallenknoten(a, h, z + 1, s)))
                if s + 1 < a:
                    kanten.append((u, hallenknoten(a, h, z, s + 1)))
                namen.append(f"{buchstabe}({z},{s})")
                pos.append((float(s + h * (a + 1)), float(a - 1 - z)))
    kanten += [(hallenknoten(a, 0, z, a - 1), hallenknoten(a, 1, z, 0)) for z in tuerzeilen(a, k)]
    return netz(f"Zwei Hallen {a}×{a}, {k} Türen", 2 * a * a, kanten, namen, pos)


# ----------------------------------------------------------------------------------------------------------------------------------
# Verzweigte Gänge (vollständiger Binärbaum)
# ----------------------------------------------------------------------------------------------------------------------------------

def binaerbaum(ebenen: int = 4) -> Netz:
    """Vollständiger Binärbaum mit `ebenen` Ebenen (4 Ebenen = 15 Plätze); Knoten ebenenweise, Kinder von i sind 2i+1 und 2i+2."""
    n = 2 ** ebenen - 1
    kanten = [((i - 1) // 2, i) for i in range(1, n)]
    pos = []
    for i in range(n):
        ebene = (i + 1).bit_length() - 1
        breite = 2 ** ebene
        stelle = i - (breite - 1)
        pos.append(((stelle + 0.5) * (2 ** (ebenen - 1)) / breite, float(1.4 * (ebenen - 1 - ebene))))
    return netz(f"Verzweigte Gänge (Baum, {n} Plätze)", n, kanten, pos=pos)
