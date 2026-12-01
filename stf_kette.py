"""Strategien als Markov-Ketten und ihre Bewertung (ohne Streamlit): informierter Angreifer, blinder Angreifer, Entropie, Prüfer.

Eine **Strategie** ist eine Übergangsmatrix über Zustände und je Zustand der Platz, an dem der Wächter dann steht. Zustände sind je nach Klasse ein Platz,
ein Paar (Herkunft, Platz), eine Stelle im Umlauf mit Richtung oder eine Stelle im Weg. Übergänge ≤ 1e-9 werden auf 0 gesetzt und die Zeilen neu normiert; die so
entstandene Matrix **ist** die Strategie (der Angreifer würde sonst auf beliebig seltene Zustände warten). Von den abgeschlossenen Klassen wählt der Verteidiger die
für ihn beste.

Angreifermodell: Angriff an Platz v ab Zeitpunkt t0, Dauer τ Schritte; entdeckt, wenn der Wächter zu irgendeinem Zeitpunkt t0 … t0+τ an v ist.
* informiert: kennt Strategie und Zustand, wartet beliebig lange und wählt Zustand s (aus der Klasse) und Platz v ≠ Wächterort; Wert = min P(Besuch von v in 1 … τ | s).
* blind: t0 aus dem eingeschwungenen Betrieb, v gleich wahrscheinlich.
"""

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

import stf_netze as N

SCHNITT = 1e-9
GLEICHSTAND = 1e-12
# Nachkommastellen, auf die die blinden Mittelwerte gerundet werden. Die Gleichungssysteme liefern die letzte Stelle je nach Rechenkern des Prozessors
# verschieden; ein Wert genau auf der Grenze zwischen zwei Anzeigen (Handnetz mit einer Tür: 23/8 = 2,875) erschiene sonst als 2,87 oder 2,88.
STELLEN = 12


@dataclass(frozen=True, eq=False)
class Strategie:
    P: np.ndarray         # Zustände × Zustände, Zeilensummen 1, bereits abgeschnitten
    ort: np.ndarray       # Platz je Zustand
    n: int                # Zahl der Plätze
    namen: tuple          # Name je Zustand (für die Anzeige)

    @property
    def zustaende(self) -> int:
        return len(self.ort)


@dataclass(frozen=True)
class Informiert:
    wert: float
    zustand: int          # schlechtester Zustand (kleinste Nummer bei Gleichstand)
    platz: int            # schlechtester Platz (kleinste Nummer bei Gleichstand)
    klasse: tuple         # Zustände der gewählten abgeschlossenen Klasse
    je_platz: np.ndarray  # je Platz v: min über Zustände s der Klasse mit ort(s) ≠ v; 1 bei n = 1


def abschneiden(P: np.ndarray) -> np.ndarray:
    """Übergänge ≤ 1e-9 auf 0 setzen und die Zeilen neu normieren."""
    Q = np.where(P > SCHNITT, P, 0.0)
    summe = Q.sum(axis=1)
    if (summe <= 0).any():
        raise ValueError("Zustand ohne Nachfolger nach dem Abschneiden")
    return Q / summe[:, None]


def strategie(P, ort, n: int, namen=None) -> Strategie:
    """Baut eine Strategie aus einer Matrix (schneidet ab und normiert)."""
    Q = abschneiden(np.asarray(P, dtype=float))
    ort = np.asarray(ort, dtype=np.int64)
    if Q.shape != (len(ort), len(ort)):
        raise ValueError("Matrix und Plätze passen nicht zusammen")
    namen = tuple(str(i) for i in range(len(ort))) if namen is None else tuple(namen)
    return Strategie(Q, ort, int(n), namen)


def klassen(P: np.ndarray) -> list:
    """Abgeschlossene stark zusammenhängende Klassen als sortierte Zustandslisten, geordnet nach dem kleinsten Zustand."""
    _, etikett = connected_components(sparse.csr_matrix(P > 0), directed=True, connection="strong")
    erg = []
    for c in np.unique(etikett):
        drin = etikett == c
        if not (P[drin][:, ~drin] > 0).any():
            erg.append(np.flatnonzero(drin))
    return sorted(erg, key=lambda r: int(r[0]))


def einschraenken(s: Strategie, klasse) -> Strategie:
    """Die Strategie auf eine abgeschlossene Klasse eingeschränkt (Zustände neu nummeriert)."""
    R = np.asarray(klasse)
    P = s.P[np.ix_(R, R)]
    if not np.allclose(P.sum(axis=1), 1.0, atol=1e-12):
        raise ValueError("die Zustandsmenge ist nicht abgeschlossen")
    return Strategie(P, s.ort[R], s.n, tuple(s.namen[i] for i in R))


def ziel_maske(s: Strategie) -> np.ndarray:
    """T[Zustand, Platz] = 1, wenn der Zustand an diesem Platz ist."""
    T = np.zeros((s.zustaende, s.n), dtype=bool)
    T[np.arange(s.zustaende), s.ort] = True
    return T


def erstbesuche_verlauf(s: Strategie, tau_max: int):
    """Erzeugt (t, F) für t = 0 … tau_max mit F[Zustand, v] = P(Besuch von v in den Schritten 1 … t | Zustand).

    Rekursion: F_t = P · (1, wo der Nachfolger schon an v ist, sonst F_{t−1})."""
    T = ziel_maske(s)
    S = sparse.csr_matrix(s.P)
    F = np.zeros((s.zustaende, s.n))
    yield 0, F
    for t in range(1, tau_max + 1):
        F = S @ np.where(T, 1.0, F)
        yield t, F


def erstbesuche(s: Strategie, tau: int) -> np.ndarray:
    for t, F in erstbesuche_verlauf(s, tau):
        if t == tau:
            return F
    raise ValueError("tau muss mindestens 0 sein")


def _wert_je_klasse(F: np.ndarray, maske: np.ndarray, teile: list) -> list:
    werte = []
    for R in teile:
        m = maske[R]
        werte.append(float(F[R][m].min()) if m.any() else 1.0)
    return werte


def informiert(s: Strategie, tau: int) -> Informiert:
    """Wert gegen den informierten Angreifer mit schlechtestem Zustand und Platz. Gibt es mehrere Klassen, wählt der Verteidiger die beste."""
    F = erstbesuche(s, tau)
    maske = ~ziel_maske(s)
    teile = klassen(s.P)
    werte = _wert_je_klasse(F, maske, teile)
    beste = max(werte)
    R = next(r for r, w in zip(teile, werte) if w >= beste - GLEICHSTAND)
    G = np.where(maske[R], F[R], np.inf)
    je_platz = G.min(axis=0)
    je_platz = np.where(np.isfinite(je_platz), je_platz, 1.0)
    if not maske[R].any():                                  # nur ein Platz: nichts zu wählen
        return Informiert(1.0, int(R[0]), int(s.ort[R[0]]), tuple(int(i) for i in R), je_platz)
    wert = float(G.min())
    treffer = np.argwhere(G <= wert + GLEICHSTAND)         # zeilenweise: kleinster Zustand, dann kleinster Platz
    i, v = treffer[0]
    return Informiert(min(max(wert, 0.0), 1.0), int(R[i]), int(v), tuple(int(i) for i in R), je_platz)


def wert(s: Strategie, tau: int) -> float:
    return informiert(s, tau).wert


def wertkurve(s: Strategie, tau_max: int) -> np.ndarray:
    """Wert gegen den informierten Angreifer für τ = 0 … tau_max in einem Durchlauf."""
    maske = ~ziel_maske(s)
    teile = klassen(s.P)
    erg = np.zeros(tau_max + 1)
    for t, F in erstbesuche_verlauf(s, tau_max):
        erg[t] = max(_wert_je_klasse(F, maske, teile))
    return np.clip(erg, 0.0, 1.0)


def beste_klasse(s: Strategie, tau: int) -> Strategie:
    return einschraenken(s, informiert(s, tau).klasse)


def stationaer(P: np.ndarray) -> np.ndarray:
    """Stationäre Verteilung einer Kette mit genau einer abgeschlossenen Klasse, die alle Zustände enthält (Gleichungssystem; bei periodischen
    Ketten ist es der Anteil der Zeit je Zustand)."""
    k = len(P)
    M = np.vstack([(P.T - np.eye(k))[:-1], np.ones(k)])
    b = np.zeros(k)
    b[-1] = 1.0
    return np.linalg.solve(M, b)


def schritte_bis(s: Strategie, v: int) -> np.ndarray:
    """Erwartete Schritte bis zum nächsten Besuch von Platz v je Zustand (0, wenn der Wächter dort ist). `inf`, wenn v nie erreicht wird."""
    h = np.zeros(s.zustaende)
    rest = np.flatnonzero(s.ort != v)
    if len(rest) == s.zustaende:
        return np.full(s.zustaende, np.inf)
    if len(rest):
        h[rest] = np.linalg.solve(np.eye(len(rest)) - s.P[np.ix_(rest, rest)], np.ones(len(rest)))
    return h


@dataclass(frozen=True)
class Blind:
    zeit: float            # mittlere Schritte bis zur Entdeckung, Platz gleich wahrscheinlich
    p: float               # P(entdeckt) bei Dauer τ
    zeit_je_platz: np.ndarray
    p_je_platz: np.ndarray


def blind(s: Strategie, tau: int, gewichte=None) -> Blind:
    """Blinder Angreifer: t0 aus dem eingeschwungenen Betrieb der besten Klasse (bei einer Klasse ist das die einzige), Platz gleich wahrscheinlich
    (oder nach `gewichte`, Summe 1)."""
    k = beste_klasse(s, tau)
    pi = stationaer(k.P)
    T = ziel_maske(k)
    F = np.where(T, 1.0, erstbesuche(k, tau))
    p_je = pi @ F
    zeit_je = np.array([float(pi @ schritte_bis(k, v)) if T[:, v].any() else np.inf for v in range(k.n)])
    w = np.full(k.n, 1.0 / k.n) if gewichte is None else np.asarray(gewichte, dtype=float)
    return Blind(round(float(w @ zeit_je), STELLEN), round(float(w @ p_je), STELLEN), zeit_je, p_je)


def besuchsanteile(s: Strategie, tau: int = 0) -> np.ndarray:
    """Anteil der Zeit je Platz im eingeschwungenen Betrieb."""
    k = beste_klasse(s, tau)
    return np.bincount(k.ort, weights=stationaer(k.P), minlength=k.n)


def entropie(s: Strategie, tau: int = 0) -> float:
    """Entropie der Zustandsfolge in Bit je Schritt (Mittel der Zeilenentropien über die stationäre Verteilung).

    Bei Zuständen mit Richtung oder Herkunft ist das nicht ohne Weiteres die Entropie der Platzfolge."""
    k = beste_klasse(s, tau)
    pi = stationaer(k.P)
    L = np.where(k.P > 0, k.P * np.log2(np.where(k.P > 0, k.P, 1.0)), 0.0)
    return max(0.0, float(-(pi[:, None] * L).sum()))


def pruefe_strategie(s: Strategie, g: N.Netz, toleranz: float = 1e-9) -> list:
    """Unabhängiger Prüfer: nur Kanten oder Stehenbleiben, Zeilensummen 1, keine Wahrscheinlichkeit zwischen 0 und 1e-9. Gibt die Verletzungen zurück."""
    fehler = []
    if s.n != g.n or len(s.ort) != len(s.P) or s.ort.min(initial=0) < 0 or s.ort.max(initial=0) >= g.n:
        return ["Plätze passen nicht zum Netz"]
    if (s.P < 0).any():
        fehler.append("negative Wahrscheinlichkeit")
    if np.abs(s.P.sum(axis=1) - 1).max() > toleranz:
        fehler.append("Zeilensumme ungleich 1")
    if ((s.P > 0) & (s.P < SCHNITT * (1 - 1e-6))).any():
        fehler.append("Wahrscheinlichkeit unter der Abschneidegrenze")
    for i, j in zip(*np.nonzero(s.P)):
        a, b = int(s.ort[i]), int(s.ort[j])
        if a != b and not N.hat_kante(g, a, b):
            fehler.append(f"Übergang {s.namen[i]} nach {s.namen[j]} ist keine Kante")
            break
    return fehler
