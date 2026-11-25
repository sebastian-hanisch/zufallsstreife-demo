"""Gespeicherte Daten: kürzeste Umläufe (daten/netze.json) und vorgerechnete Ketten (daten/ketten.json), ohne Streamlit.

Die Dateien enthalten Wege und Matrizen; alle Werte der Demo werden daraus exakt neu gerechnet (nichts wird in der App optimiert).
"""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

import stf_constants as C
import stf_kette as K
import stf_netze as N
import stf_strategien as S
import stf_szenario as Z

ORDNER = Path(__file__).resolve().parent / "daten"


@lru_cache(maxsize=None)
def netze_daten() -> dict:
    return json.loads((ORDNER / "netze.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=None)
def ketten_daten() -> dict:
    return json.loads((ORDNER / "ketten.json").read_text(encoding="utf-8"))


def umlauf(schluessel: str) -> tuple:
    return tuple(netze_daten()[schluessel]["weg"])


def zustandsraum(schluessel: str, klasse: str, g: N.Netz = None):
    """(Platz je Zustand, Name je Zustand) der vollen Klasse „platz“, „eins“, „eins_ohne“ oder „phase“."""
    g = Z.netz_zum_schluessel(schluessel) if g is None else g
    if klasse == "platz":
        return list(range(g.n)), list(g.knoten)
    if klasse in ("eins", "eins_ohne"):
        zust = S.kanten_zustaende(g, klasse == "eins")
        return [v for _, v in zust], S.kanten_namen(g, zust)
    if klasse == "phase":
        weg = umlauf(schluessel)
        namen = [f"Stelle {k}: {g.knoten[v]}, vorwärts" for k, v in enumerate(weg)]
        return list(weg) * 2, namen + [f"Stelle {k}: {g.knoten[v]}, rückwärts" for k, v in enumerate(weg)]
    raise ValueError(f"unbekannte Klasse {klasse}")


def strategie_aus_paket(pk: dict, ort, n: int, namen=None) -> K.Strategie:
    """Strategie aus den gespeicherten Einträgen, eingeschränkt auf die gespeicherte abgeschlossene Klasse."""
    klasse = pk["klasse"]
    nr = {z: i for i, z in enumerate(klasse)}
    P = np.zeros((len(klasse), len(klasse)))
    for i, j, p in pk["eintraege"]:
        P[nr[i], nr[j]] = p
    return K.strategie(P, [ort[z] for z in klasse], n, None if namen is None else [namen[z] for z in klasse])


def zelle(schluessel: str, tau: int) -> dict:
    return ketten_daten()["zellen"][f"{schluessel}:{tau}"]


@lru_cache(maxsize=512)
def kette(schluessel: str, tau: int, klasse: str) -> K.Strategie:
    """Die beste gefundene Kette der Klasse für die vorgerechnete Angriffsdauer tau."""
    g = Z.netz_zum_schluessel(schluessel)
    ort, namen = zustandsraum(schluessel, klasse, g)
    return strategie_aus_paket(zelle(schluessel, tau)["klassen"][klasse], ort, g.n, namen)


def naechstes_tau(schluessel: str, tau: int) -> int:
    """Die vorgerechnete Angriffsdauer, die tau am nächsten liegt (bei Gleichstand die kleinere)."""
    return min(C.TAU_VORGERECHNET[schluessel], key=lambda t: (abs(t - tau), t))
