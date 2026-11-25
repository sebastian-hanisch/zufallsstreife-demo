"""Unabhängige Rechenwege für die Orakel-Tests (benutzen keine Rechenfunktion der Demo, nur numpy, fractions und die Standardbibliothek).

* Erstbesuche: (a) vollständige Aufzählung aller Zustandspfade in Brüchen, (b) Potenzen der Matrix, aus der die Spalten des Zielplatzes gestrichen sind.
* blinde Zeit: Grundmatrix Z = (I − P + 1π)⁻¹; stationäre Verteilung per Potenziteration der trägen Kette.
* kürzester Umlauf: Held-Karp auf der Wegdistanz, dazu für kleine Netze alle Reihenfolgen.
* periodische Wege: Abzählen je Startzeit und Zielplatz.
"""

import itertools
from fractions import Fraction

import numpy as np


def zufallskette(rng, n_plaetze: int, nachbarn: list, gedaechtnis: int, nenner: int = 6, stehen: bool = True):
    """Zufällige Strategie in Brüchen: Zustände (Platz, Gedächtniszustand); je Zeile ganzzahlige Gewichte 0 … nenner, mindestens eines positiv.
    Gibt (Matrix als Liste von Listen aus Fraction, Platz je Zustand)."""
    zust = [(v, m) for v in range(n_plaetze) for m in range(gedaechtnis)]
    nr = {z: i for i, z in enumerate(zust)}
    P = [[Fraction(0)] * len(zust) for _ in zust]
    for i, (v, _) in enumerate(zust):
        ziele = [nr[(w, m)] for w in nachbarn[v] + ([v] if stehen else []) for m in range(gedaechtnis)]
        while True:
            gewichte = [int(rng.integers(0, nenner + 1)) if rng.random() < 0.7 else 0 for _ in ziele]
            if sum(gewichte):
                break
        for j, g in zip(ziele, gewichte):
            P[i][j] = Fraction(g, sum(gewichte))
    return P, [v for v, _ in zust]


def als_float(P) -> np.ndarray:
    return np.array([[float(x) for x in zeile] for zeile in P])


def erstbesuche_pfade(P, ort, n: int, s: int, tau: int) -> list:
    """Je Platz v die Wahrscheinlichkeit (Bruch), ihn in den Schritten 1 … tau zu besuchen: alle Pfade ab s einzeln."""
    treffer = [Fraction(0)] * n
    stapel = [(Fraction(1), s, frozenset(), 0)]
    while stapel:
        p, u, gesehen, t = stapel.pop()
        if t == tau:
            for v in gesehen:
                treffer[v] += p
            continue
        for w, pw in enumerate(P[u]):
            if pw:
                stapel.append((p * pw, w, gesehen | {ort[w]}, t + 1))
    return treffer


def erstbesuche_potenz(P: np.ndarray, ort, n: int, tau: int) -> np.ndarray:
    """F[s, v] = 1 − Überlebenswahrscheinlichkeit: Zeilen der Matrix ohne die Spalten an v, tau-mal auf den Einsvektor angewandt."""
    ort = np.asarray(ort)
    F = np.zeros((len(P), n))
    for v in range(n):
        M = P.copy()
        M[:, ort == v] = 0.0
        F[:, v] = 1.0 - np.linalg.matrix_power(M, tau) @ np.ones(len(P))
    return F


def wert_aus_pfaden(P, ort, n: int, klasse, tau: int) -> Fraction:
    bester = Fraction(1)
    for s in klasse:
        t = erstbesuche_pfade(P, ort, n, s, tau)
        bester = min([bester] + [t[v] for v in range(n) if v != ort[s]])
    return bester


def abgeschlossene_klassen(P) -> list:
    """Abgeschlossene Klassen über die Erreichbarkeitsmatrix (Warshall)."""
    k = len(P)
    R = [[bool(P[i][j]) or i == j for j in range(k)] for i in range(k)]
    for m in range(k):
        for i in range(k):
            if R[i][m]:
                R[i] = [a or c for a, c in zip(R[i], R[m])]
    erg = []
    for i in range(k):
        klasse = [j for j in range(k) if R[i][j] and R[j][i]]
        if all(R[j][i] for j in range(k) if R[i][j]) and klasse not in erg:
            erg.append(klasse)
    return erg


def stationaer_potenz(P: np.ndarray, verdopplungen: int = 60) -> np.ndarray:
    """Stationäre Verteilung per wiederholtem Quadrieren der trägen Kette (P + I)/2."""
    M = (P + np.eye(len(P))) / 2
    for _ in range(verdopplungen):
        M = M @ M
        M /= M.sum(axis=1)[:, None]
    return M[0]


def blind_zeit_grundmatrix(P: np.ndarray, ort, n: int) -> float:
    """Mittlere Schritte bis zum nächsten Besuch eines gleich wahrscheinlichen Platzes, für eine irreduzible Kette: Für eine Zustandsmenge A wird A zu
    einem Zustand zusammengelegt (Zeilen von A durch einen Sprung in sich selbst ersetzt) und je Startzustand per Potenzreihe der Restmatrix summiert:
    E[T] = Σ_t P(T > t)."""
    ort = np.asarray(ort)
    pi = stationaer_potenz(P)
    gesamt = 0.0
    for v in range(n):
        rest = np.flatnonzero(ort != v)
        if len(rest) == 0:
            continue
        Q = P[np.ix_(rest, rest)]
        # Σ_t Q^t · 1 durch Verdoppeln: S_2m = S_m + Q^m S_m
        S, M = np.ones(len(rest)), Q.copy()
        for _ in range(60):
            S = S + M @ S
            M = M @ M
            if M.max(initial=0) < 1e-17:
                break
        gesamt += float(pi[rest] @ S) / n
    return gesamt


def held_karp(D) -> int:
    """Kürzeste Rundreise über alle Plätze auf der Wegdistanz D (= Länge des kürzesten geschlossenen Weges durch alle Plätze)."""
    D = np.asarray(D, dtype=np.int64)
    n = len(D)
    m = n - 1
    gross = 10 ** 9
    dp = np.full((1 << m, m), gross, dtype=np.int64)
    for j in range(m):
        dp[1 << j, j] = D[0, j + 1]
    innen = D[1:, 1:]
    bits = 1 << np.arange(m)
    for maske in range(1, 1 << m):
        zeile = dp[maske]
        if zeile.min() >= gross:
            continue
        kandidaten = (zeile[:, None] + innen).min(axis=0)
        for k in np.flatnonzero((maske & bits) == 0):
            neu = maske | (1 << k)
            if kandidaten[k] < dp[neu, k]:
                dp[neu, k] = kandidaten[k]
    return int((dp[(1 << m) - 1] + D[1:, 0]).min())


def umlauf_alle_reihenfolgen(D) -> int:
    n = len(D)
    return min(sum(int(D[a][b]) for a, b in zip((0,) + r, r + (0,))) for r in itertools.permutations(range(1, n)))


def abzaehlen_periodisch(weg, n: int, tau: int):
    """(mittlere Schritte, P(entdeckt), Wert) eines periodischen Weges durch Abzählen je Startzeit und Zielplatz."""
    L = len(weg)
    summe, treffer, wert = 0, 0, 1
    for t in range(L):
        for v in range(n):
            k = next((k for k in range(L) if weg[(t + k) % L] == v), None)
            if k is None:
                return float("inf"), None, 0
            summe += k
            treffer += k <= tau
            if v != weg[t] and k > tau:
                wert = 0
    return summe / (L * n), treffer / (L * n), wert


def periodischer_weg_mit_luecken_bis(nachbarn: list, grenze: int) -> bool:
    """Gibt es (bei beliebiger Periode) einen Weg mit Stehen, in dem jede Besuchslücke jedes Platzes höchstens `grenze` ist? Kreissuche im
    Zustandsgraphen (Platz, Zeit seit dem letzten Besuch je Platz)."""
    n = len(nachbarn)
    if grenze < 1:
        return n == 1

    def schritt(zust, w):
        _, alter = zust
        neu = [a + 1 for a in alter]
        neu[w] = 0
        if max(neu) > grenze - 1:                       # Lücke höchstens `grenze` heißt: die Zeit seit dem letzten Besuch bleibt unter `grenze`
            return None
        return w, tuple(neu)

    # Ein periodischer Weg mit diesen Lücken besucht jeden Platz, also auch Platz 0; in jedem Augenblick sind die Alter verschieden (ein Platz je Zeitpunkt).
    # Gesucht ist die größte Menge erreichbarer Zustände, aus der man immer weiterlaufen kann (wiederholtes Streichen der Sackgassen).
    starts = [(0, (0,) + rest) for rest in itertools.permutations(range(1, grenze), n - 1)]
    nachfolger = {}
    stapel = list(starts)
    while stapel:
        z = stapel.pop()
        if z in nachfolger:
            continue
        nf = [x for x in (schritt(z, w) for w in nachbarn[z[0]] + [z[0]]) if x is not None]
        nachfolger[z] = nf
        stapel.extend(nf)
    lebend = set(nachfolger)
    while True:
        tot = {z for z in lebend if not any(x in lebend for x in nachfolger[z])}
        if not tot:
            return bool(lebend)
        lebend -= tot
