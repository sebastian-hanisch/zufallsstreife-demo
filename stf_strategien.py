"""Die Strategien der Demo als Ketten (ohne Streamlit): einfache Irrfahrt, Metropolis-Hastings, Rundtour, Umkehr-Tour, Ketten auf Plätzen und gerichteten Kanten.

Jede Funktion baut eine `stf_kette.Strategie`; Zustände und Namen stehen im jeweiligen Docstring.
"""

import numpy as np
from scipy import sparse

import stf_kette as K
import stf_netze as N

Q_RASTER = tuple(i / 100 for i in range(1, 100))          # gemeinsames q der Umkehr-Tour: 0,01 … 0,99 (bei q = 1 pendelt der Wächter auf einer Kante: Wert 0)


def irrfahrt(g: N.Netz) -> K.Strategie:
    """Einfache Irrfahrt: Zustand = Platz, jeder Nachbar gleich wahrscheinlich."""
    nb = N.nachbarn(g)
    P = np.zeros((g.n, g.n))
    for u in range(g.n):
        P[u, nb[u]] = 1.0 / len(nb[u])
    return K.strategie(P, range(g.n), g.n, g.knoten)


def metropolis_hastings(g: N.Netz, ziel=None) -> K.Strategie:
    """Metropolis-Hastings mit Vorschlag „gleich wahrscheinlicher Nachbar“ und Zielverteilung `ziel` (Standard: gleichverteilt): Annahme mit
    min(1, ziel_v·d_u / (ziel_u·d_v)), sonst bleibt der Wächter stehen."""
    nb = N.nachbarn(g)
    z = np.full(g.n, 1.0 / g.n) if ziel is None else np.asarray(ziel, dtype=float)
    P = np.zeros((g.n, g.n))
    for u in range(g.n):
        for v in nb[u]:
            P[u, v] = min(1.0 / len(nb[u]), z[v] / (z[u] * len(nb[v])))
        P[u, u] = max(0.0, 1.0 - P[u].sum())
    return K.strategie(P, range(g.n), g.n, g.knoten)


def weg_strategie(g: N.Netz, weg) -> K.Strategie:
    """Fester periodischer Weg ohne Zufall: Zustand = Stelle im Weg (bei zufälliger Phase gleichverteilt)."""
    P_ = len(weg)
    M = np.zeros((P_, P_))
    M[np.arange(P_), (np.arange(P_) + 1) % P_] = 1.0
    return K.strategie(M, weg, g.n, [f"Stelle {i}: {g.knoten[v]}" for i, v in enumerate(weg)])


def umkehr_matrix(laenge: int, q) -> np.ndarray:
    """Matrix der Umkehr-Tour auf den Zuständen (Stelle k, Richtung): Zustand k < L läuft vorwärts, Zustand L+k rückwärts.

    `q` ist eine Zahl oder ein Vektor der Länge 2L: im Zustand i wechselt der Wächter vor dem Schritt mit Wahrscheinlichkeit q[i] die Richtung."""
    L = laenge
    q = np.full(2 * L, float(q)) if np.isscalar(q) else np.asarray(q, dtype=float)
    M = np.zeros((2 * L, 2 * L))
    k = np.arange(L)
    np.add.at(M, (k, (k + 1) % L), 1 - q[:L])
    np.add.at(M, (k, L + (k - 1) % L), q[:L])
    np.add.at(M, (L + k, L + (k - 1) % L), 1 - q[L:])
    np.add.at(M, (L + k, (k + 1) % L), q[L:])
    return M


def umkehr(g: N.Netz, weg, q) -> K.Strategie:
    """Rundtour mit Zufalls-Umkehr (q gemeinsam oder je Zustand)."""
    namen = [f"Stelle {k}: {g.knoten[v]}, vorwärts" for k, v in enumerate(weg)]
    namen += [f"Stelle {k}: {g.knoten[v]}, rückwärts" for k, v in enumerate(weg)]
    return K.strategie(umkehr_matrix(len(weg), q), list(weg) * 2, g.n, namen)


def umkehr_werte(weg, n: int, tau_max: int, raster=Q_RASTER) -> np.ndarray:
    """Werte[q, τ] der Umkehr-Tour mit gemeinsamem q für alle q des Rasters und τ = 0 … tau_max (alle q in einem Rutsch, dieselbe Rekursion wie
    `stf_kette.erstbesuche_verlauf`). Für q in (0, 1) hat die Kette genau eine abgeschlossene Klasse."""
    L = len(weg)
    ort = np.array(list(weg) * 2)
    T = np.zeros((2 * L, n), dtype=bool)
    T[np.arange(2 * L), ort] = True
    maske = ~T
    bloecke = [sparse.csr_matrix(umkehr_matrix(L, q)) for q in raster]
    S = sparse.block_diag(bloecke, format="csr")
    m = len(raster)
    ziel = np.tile(T, (m, 1))
    F = np.zeros((2 * L * m, n))
    erg = np.zeros((m, tau_max + 1))
    wahl = np.flatnonzero(maske.ravel())
    for t in range(1, tau_max + 1):
        F = S @ np.where(ziel, 1.0, F)
        erg[:, t] = F.reshape(m, -1)[:, wahl].min(axis=1)
    return erg


def beste_umkehr(weg, n: int, tau: int, raster=Q_RASTER):
    """(bester Wert, bestes q) der Umkehr-Tour mit gemeinsamem q; bei Gleichstand (1e-12) das kleinste q."""
    werte = umkehr_werte(weg, n, tau, raster)[:, tau]
    i = int(np.flatnonzero(werte >= werte.max() - K.GLEICHSTAND)[0])
    return float(werte[i]), raster[i]


def kanten_zustaende(g: N.Netz, stehen: bool = True) -> list:
    """Zustände (Herkunft, Platz) einer Kette mit einem Schritt Gedächtnis, sortiert; mit `stehen` auch (u, u)."""
    nb = N.nachbarn(g)
    return [(u, v) for u in range(g.n) for v in sorted(nb[u] + ([u] if stehen else []))]


def kanten_namen(g: N.Netz, zustaende) -> list:
    return [f"an {g.knoten[v]}, davor {g.knoten[u]}" for u, v in zustaende]
