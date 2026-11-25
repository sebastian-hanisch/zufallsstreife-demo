"""Verdikte als reine Funktionen an von Hand gesetzten Werten: jede Schwelle, jede Art und jede genannte Zahl."""

import pytest

import stf_constants as C
import stf_evaluation as E


# --- Schreibweise ------------------------------------------------------------------------------------------------------------------------------

def test_zahl_rundet_nie_auf_0_oder_1():
    assert E.zahl(0.0) == "0" and E.zahl(1.0) == "1"
    assert E.zahl(0.99996) == "knapp unter 1" and E.zahl(0.0001) == "knapp über 0"
    assert E.zahl(0.25) == "0,250" and E.zahl(2 / 27) == "0,074"
    assert E.schritte(float("inf")) == "unendlich" and E.schritte(2.5) == "2,50"
    assert E.prozent(0.256) == "25,6 %"


# --- Ansicht ------------------------------------------------------------------------------------------------------------------------------------

def test_verdict_ansicht_drei_arten():
    art, text = E.verdict_ansicht(1.0, 0.75, 2.5, 5, "wo")
    assert art == "success" and "τ = 5" in text and "0,750" in text and "2,50 Schritten" in text
    art, text = E.verdict_ansicht(0.0, 0.5, 2.5, 3, "Angriff auf Platz 4")
    assert art == "warning" and "nie entdeckt (Angriff auf Platz 4)" in text
    art, text = E.verdict_ansicht(0.25, 0.5, 5.833, 3, "X")
    assert art == "info" and "0,250 (X)" in text and "5,83" in text


# --- Experiment 1 -----------------------------------------------------------------------------------------------------------------------------

def test_verdict_blind_ohne_wiederholung():
    art, text = E.verdict_blind(False, 16, 7.5, 24.0, 8, 0.5)
    assert art == "success" and "(n − 1)/2 = 7,50" in text and "das 3,20-Fache" in text and "(Satz)" in text
    assert "Rundenweg" not in text and "entscheidet die Demo nicht" not in text


def test_verdict_blind_mit_wiederholung_ohne_rundenweg():
    art, text = E.verdict_blind(True, 15, 11.0, 46.2, 8, 0.5)
    assert art == "info" and "11,00" in text and "(n − 1)/2 = 7,00" in text and "4,20-Fache" in text
    assert "auf diesem Netz bei der mittleren Zeit das Beste ist, entscheidet die Demo nicht" in text and "Rundenweg" not in text


def test_verdict_blind_rundenweg_besser_und_nicht_besser():
    art, text = E.verdict_blind(True, 25, 12.24, 43.4, 12, 0.5031, 0.5196, 0.5185)
    assert art == "warning" and "0,5196 gegen 0,5031" in text and "größerer Wahrscheinlichkeit" in text and "entscheidet die Demo nicht" in text
    assert "gegenüber jedem kürzesten Umlauf" in text
    text = E.verdict_blind(True, 25, 12.24, 43.4, 12, 0.5031, 0.5196, 0.5196)[1]            # Gleichstand mit dem besten Umlauf zählt nicht
    assert "Ein anderer kürzester Umlauf ist hier mindestens so gut" in text and "gegenüber jedem" not in text
    art, text = E.verdict_blind(True, 25, 12.24, 43.4, 24, 0.9631, 0.9601)
    assert art == "info" and "nicht mit größerer Wahrscheinlichkeit" in text and "0,9601 gegen 0,9631" in text
    assert E.verdict_blind(True, 25, 12.24, 43.4, 24, 0.5, 0.5)[0] == "info"                  # Gleichstand ist nicht „größer“


def test_satz_rundenweg_drei_faelle():
    assert E.satz_rundenweg([], 10) == "Er entdeckt bei keinem τ von 0 bis 10 mit größerer Wahrscheinlichkeit als der kürzeste Umlauf."
    assert "bei jedem τ von 2 bis 4 mit größerer" in E.satz_rundenweg([2, 3, 4], 10)
    assert "bei τ = 5 mit größerer" in E.satz_rundenweg([5], 10)
    assert "bei τ = 2, 5 mit größerer" in E.satz_rundenweg([2, 5], 10)
    assert E.satz_rundenweg([5], 10, "jeder von ihnen").endswith("mit größerer Wahrscheinlichkeit als jeder von ihnen (gerechnet für τ = 0 bis 10).")


# --- Experiment 2 -----------------------------------------------------------------------------------------------------------------------------

def test_zone_grenzen_sind_inklusive():
    assert [E.zone(t, 6, 16) for t in (5, 6, 14, 15, 16)] == ["unter", "fenster", "fenster", "ueber", "ueber"]


def test_verdict_fenster():
    art, text = E.verdict_fenster(5, 6, 16, 0.0, C.STRATEGIE_TOUR)
    assert art == "warning" and "τ = 5 liegt unter dem Durchmesser 6" in text and "Keine Strategie" in text
    art, text = E.verdict_fenster(14, 6, 16, 0.6728, C.STRATEGIE_EINS)
    assert art == "info" and "Fenster 6 bis 14" in text and "Wert 0" in text and "0,673 (ein Schritt)" in text and "nicht das Optimum" in text
    art, text = E.verdict_fenster(15, 6, 16, 1.0, C.STRATEGIE_TOUR)
    assert art == "success" and "L − 1 = 15" in text and "mehr kann Zufall nicht erreichen" in text


def test_beste_gefundene_nimmt_bei_gleichstand_die_einfachere():
    h = {n: [0.0, 0.2] for n in (C.STRATEGIE_TOUR, C.STRATEGIE_IRRFAHRT, C.STRATEGIE_MH, C.STRATEGIE_UMKEHR, C.STRATEGIE_PHASE, C.STRATEGIE_PLATZ,
                                 C.STRATEGIE_EINS)}
    assert E.beste_gefundene(h, 1) == (0.2, C.STRATEGIE_TOUR)
    h[C.STRATEGIE_EINS] = [0.0, 0.3]
    assert E.beste_gefundene(h, 1) == (0.3, C.STRATEGIE_EINS)
    h[C.STRATEGIE_PLATZ] = [0.0, 0.3 - 5e-10]
    assert E.beste_gefundene(h, 1) == (0.3, C.STRATEGIE_PLATZ)


# --- Experiment 3 -----------------------------------------------------------------------------------------------------------------------------

def werte(eins, umkehr=0.1, phase=0.2, platz=0.3):
    return {C.STRATEGIE_EINS: eins, C.STRATEGIE_UMKEHR: umkehr, C.STRATEGIE_PHASE: phase, C.STRATEGIE_PLATZ: platz}


@pytest.mark.parametrize("eins,urteil", [(0.3101, "vorn"), (0.3099, "gleich"), (0.3, "gleich"), (0.2991, "gleich"), (0.2989, "hinten")])
def test_ordnung_der_zelle_schwellen(eins, urteil):
    assert E.ordnung_der_zelle(werte(eins))[0] == urteil
    assert E.ordnung_der_zelle(werte(eins))[1] == pytest.approx(eins - 0.3)


def test_verdict_gedaechtnis_im_fenster_und_ausserhalb():
    z = {"gesamt": 40, "vorn": 31, "gleich": 8, "hinten": 1}
    art, text = E.verdict_gedaechtnis(z, "halle4", 12, 6, 16, werte(0.537, platz=0.5))
    assert art == "info" and "In 31 von 40 gemessenen Fensterzellen" in text and "in 8 knapp davor oder gleichauf, in 1 dahinter" in text
    assert "liegt sie um 0,037 vorn (0,537)" in text and "nicht das Optimum" in text
    assert "liegt nicht im Fenster" in E.verdict_gedaechtnis(z, "halle4", 15, 6, 16, werte(1.0))[1]
    assert "knapp davor oder gleichauf (0,300)" in E.verdict_gedaechtnis(z, "halle4", 12, 6, 16, werte(0.3))[1]
    assert "um 0,100 dahinter" in E.verdict_gedaechtnis(z, "halle4", 12, 6, 16, werte(0.2))[1]


# --- Experiment 4 -----------------------------------------------------------------------------------------------------------------------------

def punkt(text, entropie, wert):
    return {"text": text, "entropie": entropie, "wert": wert}


def test_verdict_entropie_nennt_das_paar_mit_dem_groessten_abstand():
    punkte = [punkt("A", 1.5, 0.1), punkt("B", 0.5, 0.5), punkt("C", 1.0, 0.2)]
    assert [(a["text"], b["text"]) for a, b in E.verkehrte_paare(punkte)] == [("A", "B"), ("C", "B"), ("A", "C")]
    art, text = E.verdict_entropie(punkte)
    assert art == "warning" and "A hat mehr Entropie als B (1,50 gegen 0,50 Bit je Schritt)" in text and "(0,100 gegen 0,500)" in text


def test_verdict_entropie_ohne_paar_und_alles_null():
    art, text = E.verdict_entropie([punkt("A", 1.5, 0.5), punkt("B", 0.5, 0.1)])
    assert art == "info" and "kein Paar" in text
    art, text = E.verdict_entropie([punkt("A", 1.5, 0.0), punkt("B", 0.5, 0.0)])
    assert art == "info" and "alle gezeigten Strategien den Wert 0" in text
    assert E.verkehrte_paare([punkt("A", 1.0, 0.1), punkt("B", 1.0 - 1e-9, 0.5)]) == []        # gleiche Entropie zählt nicht


def test_verkehrte_paare_nennen_zuerst_irrfahrt_oder_metropolis():
    punkte = [dict(punkt("Umkehr", 0.9, 0.0), art=C.STRATEGIE_UMKEHR), dict(punkt("MH", 1.8, 0.1), art=C.STRATEGIE_MH),
              dict(punkt("ein Schritt", 0.4, 0.5), art=C.STRATEGIE_EINS)]
    a, b = E.verkehrte_paare(punkte)[0]
    assert (a["text"], b["text"]) == ("MH", "ein Schritt")                                   # obwohl (Umkehr, ein Schritt) den größeren Abstand hat
