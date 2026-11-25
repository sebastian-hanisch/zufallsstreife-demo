"""Gemeinsame Fixtures: das Handnetz „zwei Hallen“, an dem jede Einheit von Hand geprüft wird."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import stf_netze as N  # noqa: E402


@pytest.fixture
def hand2():
    """Dreiecke {0,1,2} und {3,4,5}, Türen 2–3 und 5–0: jeder Platz außer 1 und 4 hat 3 Nachbarn, 8 Kanten; 0-1-2-3-4-5-0 ist ein Rundweg."""
    return N.handnetz(2)


@pytest.fixture
def hand1():
    """Dieselben Dreiecke mit nur der Tür 2–3."""
    return N.handnetz(1)


RUNDWEG = (0, 1, 2, 3, 4, 5)                       # Handnetz mit zwei Türen
UMLAUF_EINE_TUER = (0, 1, 2, 3, 4, 5, 3, 2)       # Handnetz mit einer Tür: die Tür wird zweimal begangen
