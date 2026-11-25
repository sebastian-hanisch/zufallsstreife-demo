"""Karte und Abbildungen: gesperrte Achsen, ein Punkt je Platz, Animation mit einem Bild je Schritt, Annotationen für die Pfeile."""

import numpy as np

import stf_constants as C
import stf_karte as KA
import stf_netze as N
import stf_visualization as V


def _achsen_gesperrt(fig):
    return fig.layout.xaxis.fixedrange and fig.layout.yaxis.fixedrange


def test_karte_ein_punkt_je_platz_und_gesperrte_achsen(hand2):
    fig = KA.karte(hand2, werte=np.linspace(0, 1, 6), farbtitel="x", cmin=0, cmax=1, marken={0: ("W", "#d1495b")})
    punkte = [t for t in fig.data if t.customdata is not None]
    assert len(punkte) == 1 and list(punkte[0].customdata) == list(range(6))
    assert _achsen_gesperrt(fig)
    assert sum(1 for a in fig.layout.annotations if a.text == "<b>W</b>") == 1


def test_animation_ein_bild_je_zeitpunkt(hand2):
    fig = V.animation(hand2, [0, 1, 2, 3, 3])
    assert len(fig.frames) == 5 and _achsen_gesperrt(fig)
    assert fig.frames[0].layout.title.text == "Schritt 0: 1 von 6 Plätzen besucht"
    assert fig.frames[4].layout.title.text == "Schritt 4: 4 von 6 Plätzen besucht"
    assert [b.label for b in fig.layout.updatemenus[0].buttons] == ["▶ Abspielen", "⏸ Halt"]


def test_pfeile_mit_wahrscheinlichkeiten_und_stehen(hand2):
    fig = V.pfeile_figur(hand2, 0, [(0, 0.25), (1, 0.25), (5, 0.5)], davor=2)
    texte = [a.text for a in fig.layout.annotations]
    assert "bleibt 0,25" in texte and "0,50" in texte and "<b>jetzt</b>" in texte and "<b>davor</b>" in texte
    assert _achsen_gesperrt(fig)


def test_alle_diagramme_haben_gesperrte_achsen():
    h = {"tau": [0, 1, 2], "schranke": [0, 0.5, 1]}
    for name in C.STRATEGIEN:
        h[name] = np.array([0.0, 0.1, 0.2])
    assert _achsen_gesperrt(V.fenster_figur(h, 1, 3, 1, (1, 2)))
    assert _achsen_gesperrt(V.p_kurven_figur({"tau": [0, 1], "schranke": [0.5, 1], C.STRATEGIE_TOUR: [0.5, 1]}, 1))
    starts = {k: {"zufall": [0.1, 0.2], "warm": {"a": 0.3}, "exakt": {}, "wert": 0.3} for k in C.OPTIMIERTE}
    assert _achsen_gesperrt(V.starts_figur(starts))
    punkte = [{"text": "a", "art": "irrfahrt", "entropie": 1.0, "wert": 0.1, "zeit": float("inf")}]
    assert _achsen_gesperrt(V.entropie_figur(punkte, "wert", "y"))
    assert _achsen_gesperrt(V.entropie_figur(punkte, "zeit", "y"))


def test_karte_der_erfassung_hat_feste_skala():
    g = N.gitter(3)
    fig = V.karte_erfassung(g, np.full(9, 0.5), "t")
    marker = [t for t in fig.data if t.customdata is not None][0].marker
    assert marker.cmin == 0 and marker.cmax == 1
