"""Ein simulierter Wächterweg für die Animation (ohne Streamlit): Zustandsfolge einer Strategie mit SplitMix64.

Die Simulation dient nur der Anschauung; alle Kennzahlen der Demo werden exakt gerechnet.
"""

import stf_kette as K
import stf_rng as R


def zustandsfolge(s: K.Strategie, schritte: int, seed: int) -> list:
    """`schritte` + 1 Zustände: der erste nach der stationären Verteilung der besten Klasse gezogen, danach Schritt für Schritt nach der Zeile.
    Gezogen wird je Schritt genau ein Wert (auch bei Zeilen ohne Zufall)."""
    k = K.beste_klasse(s, 1)
    rng = R.SplitMix64(seed)
    pi = K.stationaer(k.P).clip(0)
    z = rng.choice(pi / pi.sum())
    folge = [z]
    for _ in range(schritte):
        zeile = k.P[folge[-1]]
        nachfolger = [i for i in range(len(zeile)) if zeile[i] > 0]
        j = rng.choice([zeile[i] for i in nachfolger])
        folge.append(nachfolger[j])
    return folge


def plaetze(s: K.Strategie, schritte: int, seed: int) -> list:
    """Platzfolge des simulierten Wegs."""
    k = K.beste_klasse(s, 1)
    return [int(k.ort[z]) for z in zustandsfolge(s, schritte, seed)]
