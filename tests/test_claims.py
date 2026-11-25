"""Jede Zahl der README-Befundtabellen wird hier neu gerechnet: Der Test baut die Textstelle aus der Rechnung und sucht sie in der README.

Zahl und Text bleiben so verbunden: Ändert sich die Rechnung, passt die Textstelle nicht mehr. Gerechnet wird aus den gespeicherten Matrizen und Wegen (nie neu
optimiert); die Werte sind exakte Rechnungen ohne Stichproben."""

from pathlib import Path

import numpy as np
import pytest

import orakel as O
import stf_constants as C
import stf_daten as D
import stf_evaluation as E
import stf_kette as K
import stf_netze as N
import stf_strategien as S
import stf_szenario as Z
import stf_wege as W

README = (Path(__file__).resolve().parent.parent / "README.md").read_text(encoding="utf-8")


def steht(*teile):
    for teil in teile:
        assert teil in README, f"nicht in der README: {teil!r}"


def d(x, stellen=3):
    return E.de(x, stellen)


# --- Textstellen aus der Rechnung -------------------------------------------------------------------------------------------------------------

def blind_dreier(key):
    info = E.netzinfo(key)
    return (K.blind(S.weg_strategie(info.g, info.weg), 1).zeit, K.blind(S.irrfahrt(info.g), 1).zeit, K.blind(S.metropolis_hastings(info.g), 1).zeit)


def zeile_netz(key):
    info = E.netzinfo(key)
    tour, irr, mh = blind_dreier(key)
    return (f"| {Z.anzeigename(key)} | {info.g.n} | {info.D} | {info.L} | {info.D} bis {info.L - 2} | {d(tour, 2)} | {d(irr, 2)} ({d(irr / tour, 1)}-fach) "
            f"| {d(mh, 2)} ({d(mh / tour, 1)}-fach) |")


def faktoren():
    alle = []
    for key in C.SCHLUESSEL:
        tour, irr, mh = blind_dreier(key)
        alle += [irr / tour, mh / tour]
    return min(alle), max(alle)


def zeile_zelle(key, tau):
    g = Z.netz_zum_schluessel(key)
    w = E.zellenwerte(key, tau)
    urteil, _ = E.ordnung_der_zelle(w)
    return (f"| {Z.anzeigename(key)} | {tau} | {d(K.wert(S.irrfahrt(g), tau))} | {d(K.wert(S.metropolis_hastings(g), tau))} | {d(w['umkehr'])} "
            f"({d(D.zelle(key, tau)['umkehr_q'], 2)}) | {d(w['phase'])} | {d(w['platz'])} | {d(w['eins'])} | {d(min(1, tau / (g.n - 1)))} | "
            f"{E.URTEIL_TEXT[urteil]} |")


def satz_zaehlung():
    z = E.zaehlung()
    gleich = ", ".join(f"{Z.anzeigename(k)} mit τ = {t}" for k, t in z["gleich_zellen"])
    return (f"In {z['vorn']} von {z['gesamt']} Fensterzellen lag die beste gefundene Kette mit einem Schritt Gedächtnis um mehr als 0,01 vor jedem anderen "
            f"Kandidaten, in {z['gleich']} knapp davor oder gleichauf ({gleich}), in {z['hinten']} dahinter. Der kleinste Vorsprung unter den Zellen „vorn“ war {d(z['kleinster_vorsprung'])}. "
            f"Einfache Irrfahrt und Metropolis-Hastings erreichten höchstens das {d(z['zufall_anteil_max'], 3)}-Fache des Werts der Kette mit einem Schritt.")


def vorsprung_gegen_gedaechtnislos():
    """(Zahl der Netze, Fensterzellen auf Netzen mit Rundtour ohne Wiederholung, auf denen der eine Schritt die Umkehr enthält)."""
    return [(k, t) for k, t in E.fensterzellen() if C.UMLAUF_LAENGE[k] == Z.netz_zum_schluessel(k).n]


def satz_zerlegung():
    """Zählung getrennt nach Netzen mit und ohne doppelt besuchten Platz."""
    teile = []
    for wiederholung in (False, True):
        zellen = [(k, t) for k, t in E.fensterzellen() if (C.UMLAUF_LAENGE[k] > Z.netz_zum_schluessel(k).n) == wiederholung]
        vorn = sum(E.ordnung_der_zelle(E.zellenwerte(k, t))[0] == "vorn" for k, t in zellen)
        teile.append(f"{vorn} von {len(zellen)}")
    return f"Netze mit Rundtour ohne Wiederholung: vorn in {teile[0]}; Netze, auf denen jeder kürzeste Umlauf einen Platz doppelt besucht: vorn in {teile[1]}."


def satz_schranke_erreicht(key):
    """Bis zu welchem τ erreicht der gespeicherte kürzeste Umlauf die Schranke (τ+1)/n genau (ohne Lücke)?"""
    info = E.netzinfo(key)
    bis = 0
    while bis < info.L and abs(W.p_fenster(info.weg, info.g.n, bis + 1) - (bis + 2) / info.g.n) < 1e-12:
        bis += 1
    return f"{Z.anzeigename(key)}: Bei τ = 0 bis {bis} erreicht der gespeicherte Umlauf die Schranke (τ + 1)/n genau"


def satz_umlauf_aus_zufall():
    ohne_p, zp, tp, gp = E.umlauf_aus_zufall(C.STRATEGIE_PLATZ)
    ohne_e, ze, te, ge = E.umlauf_aus_zufall(C.STRATEGIE_EINS)
    return (f"Bei τ = L − 1 erreichten einen Wert ab 0,999: gedächtnislos {tp} von {gp} Zufallsstarts ({zp} Netze mit Rundtour ohne Wiederholung; in {ohne_p} "
            f"davon kein einziger), mit einem Schritt Gedächtnis {te} von {ge} ({ze} Netze; in {ohne_e} davon kein einziger).")


def zeile_suchaufwand(key, tau):
    z = D.zelle(key, tau)["klassen"]["platz"]["zufallswerte"]
    return f"| {Z.anzeigename(key)}, τ = {tau} | {d(max(z[:4]))} | {d(max(z[:12]))} | {d(max(z))} |"


SUCHAUFWAND_ZELLEN = (("halle4", 14), ("halle5", 20), ("halle6", 32))


def zeile_gespeichert_blind(key):
    gb = E.gespeicherte_blind(E.netzinfo(key))
    return f"| {Z.anzeigename(key)} | {gb['anzahl']} | {gb['schneller']} | {d(gb['umlauf'], 2)} | {d(gb['beste_zeit'], 2)} |"


def zeile_rundenweg(key, tau):
    info = E.netzinfo(key)
    kur = E.p_kurven(info)
    return f"| {Z.anzeigename(key)} | {tau} | {d(kur[C.STRATEGIE_TOUR][tau], 4)} | {d(kur[C.STRATEGIE_RUNDENWEG][tau], 4)} |"


RUNDENWEG_ZEILEN = (("halle5", 2), ("halle5", 12), ("halle5", 23), ("halle5", 24), ("halle3", 2), ("halle3", 7))


def satz_rundenweg_bereich(key):
    info = E.netzinfo(key)
    kurven = E.p_kurven(info)
    vor_allen = E.rundenweg_vor_allen(key, kurven)
    lang = W.blind_zeit_weg(E.rundenweg_von(key), info.g.n)
    kurz = W.blind_zeit_weg(info.weg, info.g.n)
    return (f"{Z.anzeigename(key)}, gegen jeden der {D.netze_daten()[key]['gefunden']} kürzesten Umläufe: "
            f"{E.satz_rundenweg(vor_allen, info.L, 'jeder von ihnen')} Bei der mittleren Zeit {d(lang, 2)} gegen {d(kurz, 2)} Schritte.")


def maxima_aller_umlaeufe(key):
    """Neu aufgezählt: das größte P(entdeckt) je τ über alle kürzesten Umläufe."""
    g = Z.netz_zum_schluessel(key)
    L = C.UMLAUF_LAENGE[key]
    wege, vollstaendig = W.alle_umlaeufe(g, L, grenze=200_000, knotengrenze=150_000_000)
    assert vollstaendig and len(wege) == D.netze_daten()[key]["gefunden"]
    return [max(W.p_fenster(w, g.n, t) for w in wege) for t in range(L + 1)]


def satz_blind_runden(key):
    info = E.netzinfo(key)
    werte = " / ".join(d(W.blind_zeit_weg(E.rundenweg_von(key, k), info.g.n), 2) for k in (3, 10, 50))
    return f"mittlere Zeit des Rundenwegs mit 3 / 10 / 50 Runden auf der {Z.anzeigename(key)}: {werte} Schritte"


def satz_5x5_umlaeufe():
    e = D.netze_daten()["halle5"]
    return (f"{e['gefunden']} geschlossene Wege der Länge 26 ab einer Ecke (Aufzählung vollständig), mit {e['blind_werte']} verschiedenen blinden Zeiten von "
            f"{d(e['blind_min'], 2)} bis {d(e['blind_max'], 2)} Schritten")


def zeile_tripel(z):
    return f"| {z['text']} | {d(z['entropie'])} | {d(z['wert'], 4)} | {d(z['zeit'], 2)} |"


def zeile_entropie(key, tau, name):
    p = next(x for x in E.entropie_punkte(E.netzinfo(key), tau) if x["text"] == name)
    return f"| {Z.anzeigename(key)}, τ = {tau}: {name} | {d(p['entropie'], 2)} | {d(p['wert'])} |"


ENTROPIE_ZEILEN = (("halle4", 12, "Metropolis-Hastings"), ("halle4", 12, "einfache Irrfahrt"), ("halle4", 12, C.STRATEGIE_TEXT["eins"]),
                   ("halle4", 12, "kürzester Umlauf"))


def zeile_gewichtet(z):
    return f"| {z['name']} | {d(z['zeit'], 2)} | {d(z['abstand'])} |"


def satz_platzabhaengig_hand():
    w = E.zellenwerte("hand2", 4)
    return (f"Handnetz mit zwei Türen, τ = 4: bestes gemeinsames q (0,32) {d(w['umkehr'], 4)}; platzabhängig von Hand (Münze an den Plätzen 0, 2, 4) genau 1/2, "
            f"gefunden {d(w['phase'], 4)}; ein Schritt {d(w['eins'], 4)}; gedächtnislos {d(w['platz'], 4)}")


# --- Tests -------------------------------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("key", C.SCHLUESSEL)
def test_netz_tabelle(key):
    steht(zeile_netz(key))


def test_faktoren_irrfahrt_und_metropolis():
    lo, hi = faktoren()
    steht(f"das {d(lo, 1)}- bis {d(hi, 1)}-Fache")


@pytest.mark.parametrize("key", C.SCHLUESSEL)
def test_fensterzellen_tabelle(key):
    for k, t in E.fensterzellen():
        if k == key:
            steht(zeile_zelle(k, t))


def test_zaehlung():
    steht(satz_zaehlung(), satz_zerlegung(), E.satz_ohne_einsetzen(E.zaehlung_ohne_einsetzen()))


def test_schranke_erreicht():
    for key in C.RUNDENWEG_NETZE:
        steht(satz_schranke_erreicht(key))


def test_aussagen_der_kernbotschaft():
    """Die Sätze, die an der Zählung hängen: nie dahinter, die Rundtour hat im Fenster den Wert 0. Der größte Anteil einfacher Zufallsketten liegt knapp
    ÜBER der Hälfte (Halle 3×3, τ = 6); „höchstens die Hälfte“ darf die Demo deshalb nicht sagen. Dieser Anteil zusätzlich auf dem zweiten Rechenweg."""
    z = E.zaehlung()
    assert z["hinten"] == 0 and 0.5 < z["zufall_anteil_max"] < 0.51
    g = Z.netz_zum_schluessel("halle3")
    kette = D.kette("halle3", 6, C.STRATEGIE_EINS)
    werte = []
    for s in (S.irrfahrt(g), kette):
        F = O.erstbesuche_potenz(s.P, s.ort, g.n, 6)
        F[np.arange(s.zustaende), s.ort] = np.inf
        werte.append(float(F.min()))
    assert werte[0] / werte[1] == pytest.approx(z["zufall_anteil_max"], abs=1e-8)
    assert "höchstens die Hälfte" not in README
    for k, t in E.fensterzellen():
        assert W.wert_ohne_zufall(D.umlauf(k), Z.netz_zum_schluessel(k).n, t) == 0
        assert E.zellenwerte(k, t)[C.STRATEGIE_EINS] > 0


def test_handnetz_bei_tau_4():
    steht(satz_platzabhaengig_hand())


def test_umlauf_aus_zufallsstarts():
    steht(satz_umlauf_aus_zufall())


def test_suchaufwand():
    for key, tau in SUCHAUFWAND_ZELLEN:
        steht(zeile_suchaufwand(key, tau))


@pytest.mark.parametrize("key", C.SCHLUESSEL)
def test_gespeicherte_ketten_blind(key):
    steht(zeile_gespeichert_blind(key))


def test_keine_gespeicherte_kette_ist_blind_schneller_als_der_umlauf():
    for key in C.SCHLUESSEL:
        assert E.gespeicherte_blind(E.netzinfo(key))["schneller"] == 0, key


@pytest.mark.parametrize("key", C.RUNDENWEG_NETZE)
def test_maxima_ueber_alle_kuerzesten_umlaeufe(key):
    assert maxima_aller_umlaeufe(key) == pytest.approx(D.netze_daten()[key]["p_max_je_tau"])


def test_rundenweg_bereiche_vor_allen_umlaeufen():
    assert E.rundenweg_vor_allen("halle5", E.p_kurven(E.netzinfo("halle5"))) == list(range(12, 24))
    assert E.rundenweg_vor_allen("halle3", E.p_kurven(E.netzinfo("halle3"))) == list(range(2, 8))


def test_rundenweg():
    for key, tau in RUNDENWEG_ZEILEN:
        steht(zeile_rundenweg(key, tau))
    for key in C.RUNDENWEG_NETZE:
        steht(satz_rundenweg_bereich(key))
    steht(satz_blind_runden("halle5"))
    steht(satz_5x5_umlaeufe())


def test_hand_tripel_und_entropie():
    for z in E.handnetz_tripel():
        steht(zeile_tripel(z))
    for key, tau, name in ENTROPIE_ZEILEN:
        steht(zeile_entropie(key, tau, name))


def test_gewichtete_plaetze():
    gw = E.gewichtet()
    assert W.ist_geschlossener_weg(gw["g"], E.gewichtet_umlauf()) and len(E.gewichtet_umlauf()) == gw["g"].n
    for z in gw["zeilen"]:
        steht(zeile_gewichtet(z))
    steht(f"mindestens {d(gw['schranke'], 2)}")
    zeiten = {z["name"]: z["zeit"] for z in gw["zeilen"]}
    assert max(zeiten, key=zeiten.get).startswith("Metropolis") and min(zeiten.values()) > gw["schranke"]


def test_hand_blinde_zeiten_in_der_readme():
    g = N.handnetz(2)
    irr, mh = K.blind(S.irrfahrt(g), 1).zeit, K.blind(S.metropolis_hastings(g), 1).zeit
    kreis = K.blind(S.umkehr(g, D.umlauf("hand2"), 0.5), 1).zeit
    nah = K.blind(S.umkehr(g, D.umlauf("hand2"), 0.01), 1).zeit
    steht(f"Metropolis-Hastings {d(mh, 2)}, einfache Irrfahrt {d(irr, 2)}, Zufallsweg auf dem Rundweg {d(kreis, 2)}, Umkehr-Tour mit q = 0,01 {d(nah, 2)}, Rundtour 2,50")


def test_leck_und_abschneiden():
    """Ein Umlauf, der mit Wahrscheinlichkeit 10⁻⁶ abweicht (nicht abgeschnitten), auf der Halle 5×5 bei τ = 25."""
    import optimierer
    g = Z.netz_zum_schluessel("halle5")
    ort = [v for _, v in S.kanten_zustaende(g, False)]
    leck = K.wert(K.strategie(optimierer.warm_vorwaerts(g, D.umlauf("halle5"), 1e-6, False), ort, g.n), 25)
    steht(f"hat auf der Halle 5×5 bei τ = 25 den Wert {d(leck, 2)} statt 1")


def test_pfeile_der_umkehr_touren():
    """Bildunterschrift der Pfeile: Bei beiden Umkehr-Touren gehen sie nur zu den Plätzen davor und danach im Umlauf; es ist genau dann nur einer, wenn
    beide derselbe Platz sind oder die Kette in diesem Zustand mit q = 0 oder q = 1 umkehrt (gemeinsames q: alle 99 Werte liegen dazwischen)."""
    ein_pfeil_gemeinsam = {}
    for key in C.SCHLUESSEL:
        info = E.netzinfo(key)
        weg, L = list(info.weg), info.L
        ketten = [("umkehr", S.umkehr(info.g, weg, q), range(2 * L)) for q in (C.Q_MIN, 0.5, C.Q_MAX)]
        ketten += [("phase", D.kette(key, t, "phase"), D.zelle(key, t)["klassen"]["phase"]["klasse"]) for t in C.TAU_VORGERECHNET[key]]
        for art, s, nummern in ketten:
            ein = 0
            for zeile, voll in enumerate(nummern):
                stelle, richtung = voll % L, 1 if voll < L else -1
                davor, danach = weg[(stelle - 1) % L], weg[(stelle + 1) % L]
                ziele = {int(s.ort[j]) for j in np.flatnonzero(s.P[zeile] > 0)}
                umkehren = sum(s.P[zeile, j] for j in np.flatnonzero(s.P[zeile] > 0) if (1 if nummern[j] < L else -1) != richtung)
                sicher = umkehren < 1e-12 or umkehren > 1 - 1e-12
                assert ziele <= {davor, danach} and (len(ziele) == 1) == (davor == danach or sicher), (key, art, voll)
                assert art == "phase" or not sicher, (key, voll)
                ein += len(ziele) == 1
            if art == "umkehr":
                ein_pfeil_gemeinsam[key] = (ein, 2 * L)
    assert ein_pfeil_gemeinsam["baum"] == (16, 56) and ein_pfeil_gemeinsam["halle3"] == (2, 20)


def test_gegenbeispiel_saetze_in_der_readme():
    gw = E.gewichtet()
    steht(f"73/8 = {d(gw['langer_weg_zeit'])} statt 19/2 = {d(gw['zeilen'][0]['zeit'])} Schritte")
    steht(f"2001/154 ≈ {d(2001 / 154, 2)} Schritte, ein längerer geschlossener Weg 6669/517 ≈ {d(6669 / 517, 2)}")
    assert "weder bewiesen noch widerlegt" not in README and "nicht widerlegt" not in README and "ist, ist offen" not in README
    assert "an jedem τ desselben Netzes" not in README


def test_vorrechnen_angaben():
    daten = D.ketten_daten()
    assert daten["seed_basis"] == 505000 and daten["starts"]["platz"] == 200
    anzahl = len(daten["zellen"])
    assert anzahl == sum(len(t) for t in C.TAU_VORGERECHNET.values())
    steht(f"{anzahl} Zellen (davon {len(E.fensterzellen())} im Fenster)")
