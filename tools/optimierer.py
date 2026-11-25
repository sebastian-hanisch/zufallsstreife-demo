"""Bauwerkzeug (nicht Teil der App): lokale Suche nach Ketten mit großem Wert gegen den informierten Angreifer.

Parametrisierung: je Zustand eine Softmax-Verteilung über die erlaubten Nachfolger. Zielgröße: eine glatte Untergrenze des Minimums über (Zustand, Platz)
(−log Σ exp(−s·F)/s) mit wachsender Schärfe s, je Stufe L-BFGS-B; der Gradient kommt aus der Rückwärtsrechnung der Rekursion. Gemessen wird immer der echte Wert
(`stf_kette.wert`, mit Abschneiden). Die Suche ist nicht konvex: Jedes Ergebnis ist nur die **beste gefundene** Kette. L-BFGS-Ergebnisse sind plattformabhängig;
deshalb speichert die Demo die Matrizen und rechnet nur deren Werte nach. Tests optimieren nie neu.
"""

import sys
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import stf_kette as K  # noqa: E402
import stf_netze as N  # noqa: E402
import stf_rng as R  # noqa: E402
import stf_strategien as S  # noqa: E402

STUFEN = (20.0, 60.0, 200.0, 700.0, 2500.0)            # Schärfe der glatten Untergrenze bei Zufallsstarts
STUFEN_WARM = (200.0, 700.0, 2500.0, 10000.0)          # bei Warmstarts
STREUUNGEN = (0.5, 1.0, 2.0, 4.0, 8.0)                 # Streuung der Anfangs-Logits der gedächtnislosen Zufallsstarts
LOGIT_GRENZE = 25.0
DICHT_BIS = 90                                         # bis zu dieser Zustandszahl rechnet die Suche mit dichten Matrizen


class Suche:
    """Eine Kettenklasse: `ort[i]` ist der Platz von Zustand i, `paare` die erlaubten Übergänge (i, j)."""

    def __init__(self, ort, paare, n: int):
        paare = sorted(set(paare))
        self.ort = np.asarray(ort, dtype=np.int64)
        self.n = n
        self.N = len(self.ort)
        self.zi = np.array([a for a, _ in paare])
        self.zj = np.array([b for _, b in paare])
        self.ptr = np.searchsorted(self.zi, np.arange(self.N + 1))
        if (np.diff(self.ptr) == 0).any():
            raise ValueError("Zustand ohne erlaubten Nachfolger")
        self.T = np.zeros((self.N, n), dtype=bool)
        self.T[np.arange(self.N), self.ort] = True

    def wahrscheinlichkeiten(self, theta):
        mx = np.maximum.reduceat(theta, self.ptr[:-1])
        e = np.exp(theta - mx[self.zi])
        return e / np.add.reduceat(e, self.ptr[:-1])[self.zi]

    def matrix(self, theta):
        P = np.zeros((self.N, self.N))
        P[self.zi, self.zj] = self.wahrscheinlichkeiten(theta)
        return P

    def ziel(self, theta, tau: int, schaerfe: float):
        """(−glatte Untergrenze, Gradient nach theta)."""
        p = self.wahrscheinlichkeiten(theta)
        dicht = self.N <= DICHT_BIS
        if dicht:
            P = np.zeros((self.N, self.N))
            P[self.zi, self.zj] = p
            PT = P.T
        else:
            P = sparse.csr_matrix((p, self.zj, self.ptr), shape=(self.N, self.N))
            PT = P.T.tocsr()
        F = np.zeros((self.N, self.n))
        spur = []
        for _ in range(tau):
            H = np.where(self.T, 1.0, F)
            spur.append(H)
            F = P @ H
        z = np.where(self.T, -np.inf, -schaerfe * F)
        m = z.max()
        e = np.exp(z - m)
        summe = e.sum()
        wert = (m + np.log(summe)) / schaerfe
        W = -e / summe
        if dicht:
            G = np.zeros((self.N, self.N))
            for t in range(tau - 1, -1, -1):
                G += W @ spur[t].T
                W = PT @ W
                W[self.T] = 0.0
            gp = G[self.zi, self.zj]
        else:
            gp = np.zeros(len(p))
            for t in range(tau - 1, -1, -1):
                gp += np.einsum("ij,ij->i", W.take(self.zi, axis=0), spur[t].take(self.zj, axis=0))
                W = PT @ W
                W[self.T] = 0.0
        mittel = np.add.reduceat(p * gp, self.ptr[:-1])
        return wert, p * (gp - mittel[self.zi])

    def kette(self, P) -> K.Strategie:
        return K.strategie(P, self.ort, self.n)

    def wert(self, P, tau: int) -> float:
        return K.wert(self.kette(P), tau)

    def lauf(self, theta, tau: int, stufen=STUFEN, maxiter: int = 150):
        """Ein Start: Stufen wachsender Schärfe. Gibt (bester echter Wert, dessen Matrix) zurück."""
        beste_matrix = self.matrix(theta)
        bester = self.wert(beste_matrix, tau)
        for schaerfe in stufen:
            theta = minimize(self.ziel, theta, args=(tau, schaerfe), jac=True, method="L-BFGS-B", bounds=[(-LOGIT_GRENZE, LOGIT_GRENZE)] * len(theta),
                             options={"maxiter": maxiter}).x
            P = self.matrix(theta)
            w = self.wert(P, tau)
            if w > bester:
                bester, beste_matrix = w, P
        return bester, beste_matrix

    def logits(self, ziel_matrix):
        """Anfangs-Logits, die eine gegebene Matrix annähern."""
        return np.clip(np.log(np.maximum(ziel_matrix[self.zi, self.zj], 1e-11)), -LOGIT_GRENZE, 0)

    def zufall(self, rng: R.SplitMix64, streuung: float):
        return np.array([rng.normal() for _ in range(len(self.zi))]) * streuung


# ----------------------------------------------------------------------------------------------------------------------------------
# Die drei optimierten Klassen
# ----------------------------------------------------------------------------------------------------------------------------------

def suche_platz(g: N.Netz) -> Suche:
    """Gedächtnislos: Kette auf den Plätzen, Stehen erlaubt."""
    nb = N.nachbarn(g)
    return Suche(range(g.n), [(u, v) for u in range(g.n) for v in nb[u] + [u]], g.n)


def suche_kanten(g: N.Netz, stehen: bool = True) -> Suche:
    """Ein Schritt Gedächtnis: Zustände (Herkunft, Platz), Reihenfolge wie `stf_strategien.kanten_zustaende(g, stehen)`."""
    nb = N.nachbarn(g)
    z = S.kanten_zustaende(g, stehen)
    nr = {t: i for i, t in enumerate(z)}
    paare = [(i, nr[(v, x)]) for i, (_, v) in enumerate(z) for x in nb[v] + ([v] if stehen else [])]
    return Suche([v for _, v in z], paare, g.n)


def suche_phase(g: N.Netz, weg) -> Suche:
    """Platzabhängige Umkehr auf dem Umlauf `weg`: Zustände wie `stf_strategien.umkehr_matrix`."""
    L = len(weg)
    paare = []
    for k in range(L):
        paare += [(k, (k + 1) % L), (k, L + (k - 1) % L), (L + k, L + (k - 1) % L), (L + k, (k + 1) % L)]
    return Suche(list(weg) * 2, paare, g.n)


def warm_vorwaerts(g: N.Netz, weg, q: float, stehen: bool) -> np.ndarray:
    """Matrix auf (Herkunft, Platz): folgt dem Umlauf nur vorwärts, mit Wahrscheinlichkeit q Abweichung auf die übrigen Nachfolger. Setzt voraus, dass der
    Umlauf keine gerichtete Kante zweimal benutzt (bei kürzesten Umläufen erfüllt)."""
    nb = N.nachbarn(g)
    z = S.kanten_zustaende(g, stehen)
    nr = {t: i for i, t in enumerate(z)}
    L = len(weg)
    nach = {(weg[i - 1], weg[i]): weg[(i + 1) % L] for i in range(L)}
    if len(nach) != L:
        raise ValueError("der Umlauf benutzt eine gerichtete Kante zweimal")
    M = np.zeros((len(z), len(z)))
    for i, (u, v) in enumerate(z):
        ziele = [nr[(v, x)] for x in nb[v] + ([v] if stehen else [])]
        if (u, v) in nach:
            gut = nr[(v, nach[(u, v)])]
            for j in ziele:
                M[i, j] = 1 - q if j == gut else q / max(len(ziele) - 1, 1)
        else:
            M[i, ziele] = 1.0 / len(ziele)
    return M


def einbetten_platz(g: N.Netz, P_platz: np.ndarray, stehen: bool = True) -> np.ndarray:
    """Eine gedächtnislose Kette exakt als Kette auf (Herkunft, Platz) (mit Stehen; ohne Stehen nur, wenn P_platz nicht steht)."""
    z = S.kanten_zustaende(g, stehen)
    nr = {t: i for i, t in enumerate(z)}
    nb = N.nachbarn(g)
    M = np.zeros((len(z), len(z)))
    for i, (_, v) in enumerate(z):
        for x in nb[v] + ([v] if stehen else []):
            M[i, nr[(v, x)]] = P_platz[v, x]
    return M


def phase_ist_darstellbar(weg) -> bool:
    """Ist jede Kette auf (Stelle, Richtung) als Kette auf (Herkunft, Platz) darstellbar? Ja, wenn kein Platz im Umlauf doppelt vorkommt
    (dann bestimmt (Herkunft, Platz) Stelle und Richtung eindeutig) und der Umlauf mindestens 3 Plätze hat."""
    return len(set(weg)) == len(weg) and len(weg) >= 3


def einbetten_phase(g: N.Netz, weg, P_phase: np.ndarray, stehen: bool = True) -> np.ndarray:
    """Eine Kette auf (Stelle, Richtung) exakt als Kette auf (Herkunft, Platz), wenn `phase_ist_darstellbar(weg)`."""
    if not phase_ist_darstellbar(weg):
        raise ValueError("nicht darstellbar: ein Platz kommt im Umlauf doppelt vor")
    L = len(weg)
    z = S.kanten_zustaende(g, stehen)
    nr = {t: i for i, t in enumerate(z)}
    bild = [nr[(weg[(k - 1) % L], weg[k])] for k in range(L)] + [nr[(weg[(k + 1) % L], weg[k])] for k in range(L)]
    M = warm_vorwaerts(g, weg, 0.5, stehen)
    for a, ba in enumerate(bild):
        M[ba] = 0.0
        for b, bb in enumerate(bild):
            M[ba, bb] += P_phase[a, b]
    return M


def einbetten_ohne_stehen(g: N.Netz, P_ohne: np.ndarray) -> np.ndarray:
    """Eine Kette auf (Herkunft, Platz) ohne Stehen exakt in die Klasse mit Stehen einsetzen (die Zustände (u, u) kommen aus den anderen nie vor
    und bekommen eine beliebige zulässige Zeile)."""
    klein, gross = S.kanten_zustaende(g, False), S.kanten_zustaende(g, True)
    nr = {t: i for i, t in enumerate(gross)}
    nb = N.nachbarn(g)
    M = np.zeros((len(gross), len(gross)))
    for i, (u, v) in enumerate(gross):
        if u == v:
            for x in nb[v]:
                M[i, nr[(v, x)]] = 1.0 / len(nb[v])
    for a, ta in enumerate(klein):
        for b, tb in enumerate(klein):
            M[nr[ta], nr[tb]] = P_ohne[a, b]
    return M
