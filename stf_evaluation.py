"""Kennzahlen, Auswertungen der vier Experimente und die Verdikte als reine Funktionen (ohne Streamlit)."""

from dataclasses import dataclass

import numpy as np

import stf_constants as C
import stf_daten as D
import stf_kette as K
import stf_netze as N
import stf_strategien as S
import stf_szenario as Z
import stf_wege as W

VORN = 0.01           # „ein Schritt vorn“: um mehr als diesen Betrag über jedem anderen Kandidaten
GLEICH = 0.001        # „knapp“: höchstens VORN darüber und nicht mehr als diesen Betrag darunter
URTEIL_TEXT = {"vorn": "vorn", "gleich": "knapp oder gleichauf", "hinten": "dahinter"}
ENTROPIE_Q = (0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9)
GEWICHT_PLAETZE = (0, 9, 17)
GEWICHT = 5
# Geschlossener Weg auf dem Gitter 4×5, der jeden schweren Platz zweimal je Periode besucht und gewichtet unter jeder Rundtour ohne Wiederholung liegt
GEWICHT_LANGER_WEG = (3, 4, 9, 14, 13, 12, 17, 16, 15, 10, 5, 0, 1, 2, 7, 8, 9, 14, 19, 18, 17, 16, 11, 6, 5, 0, 1, 2)


@dataclass(frozen=True)
class Settings:
    netz: str = C.NETZ_HAND2
    a: int = C.DEFAULT_A
    tau: int = 3
    strategie: str = C.STRATEGIE_UMKEHR
    q: float = 0.5
    tau_opt: int = 3
    kandidat: str = C.STRATEGIE_PHASE
    seed: int = C.DEFAULT_SEED

    @property
    def schluessel(self) -> str:
        return C.netz_schluessel(self.netz, self.a)


@dataclass(frozen=True)
class Netzinfo:
    schluessel: str
    g: N.Netz
    D: int                 # Durchmesser
    L: int                 # Länge des kürzesten Umlaufs
    weg: tuple             # der gespeicherte kürzeste Umlauf

    @property
    def wiederholung(self) -> bool:
        """Muss ein kürzester Umlauf einen Platz mehrfach besuchen?"""
        return self.L > self.g.n

    @property
    def fenster(self) -> tuple:
        return self.D, self.L - 2


def netzinfo(schluessel: str) -> Netzinfo:
    g = Z.netz_zum_schluessel(schluessel)
    return Netzinfo(schluessel, g, N.durchmesser(g), C.UMLAUF_LAENGE[schluessel], D.umlauf(schluessel))


# ----------------------------------------------------------------------------------------------------------------------------------
# Schreibweise
# ----------------------------------------------------------------------------------------------------------------------------------

def de(x: float, stellen: int = 2) -> str:
    """Deutsche Zahl mit Komma."""
    return f"{x:.{stellen}f}".replace(".", ",")


def prozent(x: float, stellen: int = 1) -> str:
    return de(100 * x, stellen) + " %"


def zahl(x: float, stellen: int = 3) -> str:
    """Ein Wert zwischen 0 und 1 (Wahrscheinlichkeit); exakte 0 und 1 ohne Nachkommastellen. Werte knapp unter 1 bzw. über 0 werden nicht auf 1 bzw. 0
    gerundet."""
    if abs(x) <= 1e-12:
        return "0"
    if abs(x - 1) <= 1e-12:
        return "1"
    grenze = 0.5 * 10 ** -stellen
    if x > 1 - grenze:
        return "knapp unter 1"
    if x < grenze:
        return "knapp über 0"
    return de(x, stellen)


def schritte(x: float) -> str:
    return "unendlich" if not np.isfinite(x) else de(x, 2)


# ----------------------------------------------------------------------------------------------------------------------------------
# Strategien
# ----------------------------------------------------------------------------------------------------------------------------------

def strategien_fuer(schluessel: str) -> tuple:
    """Die auf diesem Netz ansehbaren Strategien."""
    return C.STRATEGIEN + ((C.STRATEGIE_RUNDENWEG,) if schluessel in C.RUNDENWEG_NETZE else ())


def rundenweg_von(schluessel: str, runden: int = C.RUNDEN) -> list:
    teile = D.netze_daten()[schluessel]["rundenweg"]
    return W.rundenweg(teile["kreis"], teile["abstecher"], runden)


def enthaltene(info: Netzinfo, klasse: str) -> tuple:
    """Die Linien aus Experiment 2, die die optimierte Klasse auf diesem Netz darstellen kann. Den Umlauf enthält „gedächtnislos“ nur, wenn er keinen
    Platz doppelt besucht; „ein Schritt“ enthält die beiden Umkehr-Touren nur dann (dann bestimmen Herkunft und Platz die Stelle und die Richtung)."""
    ohne_wiederholung = not info.wiederholung
    if klasse == C.STRATEGIE_PHASE:
        return C.STRATEGIE_TOUR, C.STRATEGIE_UMKEHR
    if klasse == C.STRATEGIE_PLATZ:
        return (C.STRATEGIE_IRRFAHRT, C.STRATEGIE_MH) + ((C.STRATEGIE_TOUR,) if ohne_wiederholung else ())
    if klasse == C.STRATEGIE_EINS:
        basis = (C.STRATEGIE_TOUR, C.STRATEGIE_IRRFAHRT, C.STRATEGIE_MH, C.STRATEGIE_PLATZ)
        return basis + ((C.STRATEGIE_UMKEHR, C.STRATEGIE_PHASE) if ohne_wiederholung else ())
    raise ValueError(f"keine optimierte Klasse: {klasse}")


def gespeicherte_klassen(klasse: str) -> tuple:
    """Die gespeicherten Klassen, deren Ketten zur gezeigten Klasse gehören; zu „ein Schritt“ gehört auch die getrennt gesuchte Teilklasse ohne Stehen."""
    return (klasse, "eins_ohne") if klasse == C.STRATEGIE_EINS else (klasse,)


def _beste_vorliegende(info: Netzinfo, klasse: str, tau: int) -> tuple:
    """(Strategie, optimiert_fuer, Beschreibung) mit dem größten Wert bei tau unter allen gespeicherten Ketten der Klasse und allem, was sie enthält;
    bei Gleichstand (1e-12) zuerst eine eigene Kette der nächstliegenden vorgerechneten Angriffsdauer."""
    nah = sorted(C.TAU_VORGERECHNET[info.schluessel], key=lambda t: (abs(t - tau), t))
    kandidaten = []
    for gespeichert in gespeicherte_klassen(klasse):
        text = "eine gespeicherte Kette " + ("der Teilklasse ohne Stehen" if gespeichert == "eins_ohne" else "dieser Klasse")
        kandidaten += [(D.kette(info.schluessel, t, gespeichert), t, f"{text}, optimiert für τ = {t}") for t in nah]
    for name in enthaltene(info, klasse):
        if name in C.OPTIMIERTE:
            s, fuer, text = _beste_vorliegende(info, name, tau)
            kandidaten.append((s, fuer, text.replace("dieser Klasse", f"der enthaltenen Klasse „{C.STRATEGIE_KURZ[name]}“")))
        elif name == C.STRATEGIE_UMKEHR:
            _, q = S.beste_umkehr(info.weg, info.g.n, tau)
            kandidaten.append((S.umkehr(info.g, info.weg, q), None, f"die enthaltene Umkehr-Tour mit q = {de(q)}"))
        else:
            s, _ = strategie(info, name, tau)
            kandidaten.append((s, None, f"die enthaltene Strategie „{C.STRATEGIE_TEXT[name]}“"))
    werte = [K.wert(s, tau) for s, _, _ in kandidaten]
    return kandidaten[next(i for i, w in enumerate(werte) if w >= max(werte) - K.GLEICHSTAND)]


def beste_kette(info: Netzinfo, klasse: str, tau: int) -> tuple:
    """(Strategie, optimiert_fuer, herkunft) der optimierten Klasse bei tau. An den vorgerechneten Angriffsdauern ist es die gespeicherte Kette
    (herkunft None), sonst die beste vorliegende (`_beste_vorliegende`); `herkunft` sagt, welche das ist."""
    if tau in C.TAU_VORGERECHNET[info.schluessel]:
        return D.kette(info.schluessel, tau, klasse), tau, None
    s, fuer, text = _beste_vorliegende(info, klasse, tau)
    return s, fuer, f"Für τ = {tau} ist nicht eigens optimiert. Gezeigt ist die hier beste vorliegende Strategie der Klasse. Es ist {text}."


def strategie(info: Netzinfo, name: str, tau: int, q: float = 0.5) -> tuple:
    """(Strategie, optimiert_fuer): `optimiert_fuer` ist die vorgerechnete Angriffsdauer einer optimierten Kette, sonst None."""
    g = info.g
    if name == C.STRATEGIE_TOUR:
        return S.weg_strategie(g, info.weg), None
    if name == C.STRATEGIE_IRRFAHRT:
        return S.irrfahrt(g), None
    if name == C.STRATEGIE_MH:
        return S.metropolis_hastings(g), None
    if name == C.STRATEGIE_UMKEHR:
        return S.umkehr(g, info.weg, q), None
    if name == C.STRATEGIE_RUNDENWEG:
        return S.weg_strategie(g, rundenweg_von(info.schluessel)), None
    if name in C.OPTIMIERTE:
        return beste_kette(info, name, tau)[:2]
    raise ValueError(f"unbekannte Strategie {name}")


@dataclass(frozen=True)
class Ansicht:
    s: K.Strategie
    optimiert_fuer: int | None
    informiert: K.Informiert
    blind: K.Blind
    fehler: tuple          # Verletzungen aus dem unabhängigen Prüfer
    herkunft: str | None = None   # optimierte Klasse bei nicht vorgerechnetem τ: welche Kette gezeigt wird


def ansicht(info: Netzinfo, name: str, tau: int, q: float) -> Ansicht:
    if name in C.OPTIMIERTE:
        s, t, herkunft = beste_kette(info, name, tau)
    else:
        (s, t), herkunft = strategie(info, name, tau, q), None
    return Ansicht(s, t, K.informiert(s, tau), K.blind(s, tau), tuple(K.pruefe_strategie(s, info.g)), herkunft)


def verdict_ansicht(wert: float, p_blind: float, zeit_blind: float, tau: int, wo: str) -> tuple:
    """Kurzbefund zur angesehenen Strategie; `wo` beschreibt den schlechtesten Zustand und Platz (nur bei Wert < 1)."""
    basis = f"Blind entdeckt sie mit Wahrscheinlichkeit {zahl(p_blind)} (im Mittel nach {schritte(zeit_blind)} Schritten)."
    if wert >= 1 - 1e-12:
        return "success", f"Bei τ = {tau} entdeckt diese Strategie jeden Angriff sicher, auch den eines informierten Angreifers. {basis}"
    if wert <= 1e-12:
        return "warning", f"Ein informierter Angreifer findet hier einen Angriff, den diese Strategie nie entdeckt ({wo}). {basis}"
    return "info", f"Gegen den informierten Angreifer entdeckt diese Strategie mit Wahrscheinlichkeit {zahl(wert)} ({wo}). {basis}"


# ----------------------------------------------------------------------------------------------------------------------------------
# Experiment 1: blinder Angreifer
# ----------------------------------------------------------------------------------------------------------------------------------

def blind_zeilen(info: Netzinfo, tau: int, q: float) -> list:
    namen = [C.STRATEGIE_TOUR, C.STRATEGIE_IRRFAHRT, C.STRATEGIE_MH, C.STRATEGIE_UMKEHR]
    if info.schluessel in C.RUNDENWEG_NETZE:
        namen.append(C.STRATEGIE_RUNDENWEG)
    zeilen = []
    for name in namen:
        s, _ = strategie(info, name, tau, q)
        b = K.blind(s, tau)
        zeilen.append({"name": name, "zeit": b.zeit, "p": b.p})
    return zeilen


def schranke_zeit(n: int) -> float:
    return (n - 1) / 2


def schranke_p(n: int, tau: int) -> float:
    return min(1.0, (tau + 1) / n)


def p_kurven(info: Netzinfo) -> dict:
    """P(entdeckt) je τ = 0 … L für den kürzesten Umlauf und (falls vorhanden) den Rundenweg, dazu die Schranke."""
    taus = list(range(info.L + 1))
    erg = {"tau": taus, "schranke": [schranke_p(info.g.n, t) for t in taus],
           C.STRATEGIE_TOUR: [W.p_fenster(info.weg, info.g.n, t) for t in taus]}
    if info.schluessel in C.RUNDENWEG_NETZE:
        w = rundenweg_von(info.schluessel)
        erg[C.STRATEGIE_RUNDENWEG] = [W.p_fenster(w, info.g.n, t) for t in taus]
    return erg


def rundenweg_besser(kurven: dict) -> list:
    """Angriffsdauern, bei denen der Rundenweg mit größerer Wahrscheinlichkeit entdeckt als der kürzeste Umlauf."""
    if C.STRATEGIE_RUNDENWEG not in kurven:
        return []
    return [t for t, a, b in zip(kurven["tau"], kurven[C.STRATEGIE_RUNDENWEG], kurven[C.STRATEGIE_TOUR]) if a > b + 1e-12]


def rundenweg_vor_allen(schluessel: str, kurven: dict) -> list:
    """Angriffsdauern, bei denen der Rundenweg vor JEDEM kürzesten Umlauf liegt (Maximum über die vollständige Aufzählung, vorgerechnet)."""
    maxima = D.netze_daten()[schluessel]["p_max_je_tau"]
    return [t for t, a, b in zip(kurven["tau"], kurven[C.STRATEGIE_RUNDENWEG], maxima) if a > b + 1e-12]


def bereich_text(werte: list) -> str:
    """„bei τ = 3“, „bei jedem τ von 2 bis 7“ oder die einzelnen Werte."""
    if len(werte) == 1:
        return f"bei τ = {werte[0]}"
    if werte == list(range(werte[0], werte[-1] + 1)):
        return f"bei jedem τ von {werte[0]} bis {werte[-1]}"
    return "bei τ = " + ", ".join(str(t) for t in werte)


def satz_rundenweg(besser: list, L: int, gegen: str = "der kürzeste Umlauf") -> str:
    """Satz über die Angriffsdauern, bei denen der Rundenweg vorn liegt (gerechnet für τ = 0 … L)."""
    if not besser:
        return f"Er entdeckt bei keinem τ von 0 bis {L} mit größerer Wahrscheinlichkeit als {gegen}."
    return f"Er entdeckt {bereich_text(besser)} mit größerer Wahrscheinlichkeit als {gegen} (gerechnet für τ = 0 bis {L})."


def luecken_zeilen(info: Netzinfo) -> list:
    """Besuchslücken der Plätze, die der Umlauf mehrfach besucht, mit ihrem Beitrag in Schritten (Lückenformel)."""
    lue = W.luecken(info.weg, info.g.n)
    zeit = W.zeit_je_platz(info.weg, info.g.n)
    return [{"platz": info.g.knoten[v], "luecken": sorted(lue[v]), "zeit": zeit[v]} for v in range(info.g.n) if len(lue[v]) > 1]


def gespeicherte_blind(info: Netzinfo) -> dict:
    """Blinde mittlere Zeit der gespeicherten Ketten MIT Zufall (Entropie über 1e-9; gespeicherte Umläufe ohne Zufall zählen nicht): wie viele sind schneller
    als der gespeicherte kürzeste Umlauf, und welche ist die schnellste?"""
    umlauf = W.blind_zeit_weg(info.weg, info.g.n)
    werte = []
    for t in C.TAU_VORGERECHNET[info.schluessel]:
        for klasse in C.OPTIMIERTE:
            kette = D.kette(info.schluessel, t, klasse)
            if K.entropie(kette, t) > 1e-9:
                werte.append((K.blind(kette, t).zeit, t, klasse))
    schnellste = min(werte)
    return {"anzahl": len(werte), "schneller": sum(1 for w, _, _ in werte if w < umlauf - 1e-6), "umlauf": umlauf, "beste_zeit": schnellste[0],
            "beste_tau": schnellste[1], "beste_klasse": schnellste[2]}


def verdict_blind(wiederholung: bool, n: int, zeit_umlauf: float, zeit_irrfahrt: float, tau: int, p_umlauf: float, p_rundenweg=None, p_max_alle=None) -> tuple:
    faktor = zeit_irrfahrt / zeit_umlauf
    if not wiederholung:
        return "success", (f"Die Rundtour braucht im Mittel (n − 1)/2 = {de(schranke_zeit(n))} Schritte; weniger kann keine Strategie, wenn der Zielplatz "
                           f"gleich wahrscheinlich und unabhängig vom Weg des Wächters gewählt wird (Satz). Die einfache Irrfahrt braucht hier das {de(faktor)}-Fache.")
    kopf = (f"Hier muss jeder Umlauf einen Platz mehrfach besuchen: Der gespeicherte kürzeste Umlauf braucht im Mittel {de(zeit_umlauf)} Schritte, mehr als die "
            f"Schranke (n − 1)/2 = {de(schranke_zeit(n))}; die einfache Irrfahrt braucht das {de(faktor)}-Fache.")
    offen = " Ob ein kürzester Umlauf auf diesem Netz bei der mittleren Zeit das Beste ist, entscheidet die Demo nicht."
    if p_rundenweg is None:
        return "info", kopf + offen
    if p_rundenweg > p_umlauf + 1e-12:
        alle = (" Das gilt gegenüber jedem kürzesten Umlauf dieses Netzes." if p_max_alle is not None and p_rundenweg > p_max_alle + 1e-12
                else " Ein anderer kürzester Umlauf ist hier mindestens so gut wie der Rundenweg.")
        return "warning", (kopf + f" Bei τ = {tau} entdeckt ein anderer fester Weg (Rundenweg) mit größerer Wahrscheinlichkeit als der gespeicherte kürzeste "
                           f"Umlauf: {de(p_rundenweg, 4)} gegen {de(p_umlauf, 4)}." + alle + offen)
    return "info", (kopf + f" Bei τ = {tau} entdeckt der Rundenweg nicht mit größerer Wahrscheinlichkeit als der gespeicherte kürzeste Umlauf: "
                    f"{de(p_rundenweg, 4)} gegen {de(p_umlauf, 4)}." + offen)


def gewichtet() -> dict:
    """Kasten „Gewichtete Plätze“: Gitter 4×5, drei Plätze mit fünffachem Gewicht."""
    g = N.gitter(4, 5)
    w = np.ones(g.n)
    w[list(GEWICHT_PLAETZE)] = GEWICHT
    w = w / w.sum()
    weg = gewichtet_umlauf()
    zeilen = []
    for name, s in (("kürzester Umlauf (ohne Rücksicht auf die Gewichte)", S.weg_strategie(g, weg)),
                    ("Metropolis-Hastings mit Zielverteilung = Gewichte", S.metropolis_hastings(g, w)), ("einfache Irrfahrt", S.irrfahrt(g))):
        anteile = K.besuchsanteile(s)
        zeilen.append({"name": name, "zeit": K.blind(s, 1, w).zeit, "abstand": float(0.5 * np.abs(anteile - w).sum())})
    return {"g": g, "gewichte": w, "schranke": float((np.sqrt(w).sum() ** 2 - 1) / 2), "zeilen": zeilen,
            "langer_weg_zeit": K.blind(S.weg_strategie(g, GEWICHT_LANGER_WEG), 1, w).zeit}


def gewichtet_umlauf() -> list:
    """Eine Rundtour ohne Wiederholung auf dem Gitter 4×5: erste Spalte als Rückweg, sonst Zeile für Zeile hin und her (L = 20)."""
    zeilen, spalten = 4, 5
    weg = []
    for z in range(zeilen):
        s = range(1, spalten) if z % 2 == 0 else range(spalten - 1, 0, -1)
        weg += [z * spalten + x for x in s]
    weg += [z * spalten for z in range(zeilen - 1, -1, -1)]
    return weg


# ----------------------------------------------------------------------------------------------------------------------------------
# Experiment 2: informierter Angreifer, das Fenster
# ----------------------------------------------------------------------------------------------------------------------------------

def huellen(info: Netzinfo) -> dict:
    """Wert je τ = 0 … L: Umlauf, Irrfahrt, Metropolis-Hastings, Umkehr-Tour (bestes q je τ) und je optimierter Klasse das Maximum über alle
    gespeicherten Ketten des Netzes (jede Kette ist an jedem τ eine gültige Strategie) und über alles, was die Klasse enthält (`enthaltene`).
    Dazu die obere Schranke."""
    L, n = info.L, info.g.n
    taus = list(range(L + 1))
    erg = {"tau": taus, "schranke": [min(1.0, t / (n - 1)) for t in taus],
           C.STRATEGIE_TOUR: np.array([W.wert_ohne_zufall(info.weg, n, t) for t in taus], dtype=float),
           C.STRATEGIE_IRRFAHRT: K.wertkurve(S.irrfahrt(info.g), L),
           C.STRATEGIE_MH: K.wertkurve(S.metropolis_hastings(info.g), L)}
    umkehr = S.umkehr_werte(info.weg, n, L)
    erg[C.STRATEGIE_UMKEHR] = umkehr.max(axis=0)
    erg["umkehr_q"] = [S.Q_RASTER[int(np.flatnonzero(umkehr[:, t] >= umkehr[:, t].max() - K.GLEICHSTAND)[0])] for t in taus]
    for klasse in C.OPTIMIERTE:                       # Reihenfolge der Klassen: „ein Schritt“ zuletzt, es enthält die schon fertigen Linien
        kurven = [K.wertkurve(D.kette(info.schluessel, t, c), L) for c in gespeicherte_klassen(klasse) for t in C.TAU_VORGERECHNET[info.schluessel]]
        erg[klasse] = np.max(np.array(kurven + [erg[name] for name in enthaltene(info, klasse)]), axis=0)
    return erg


def beste_gefundene(h: dict, tau: int) -> tuple:
    """(Wert, Name) der besten hier vorliegenden Strategie bei τ; bei Gleichstand (1e-9) die einfachere (frühere in der Liste)."""
    reihe = (C.STRATEGIE_TOUR, C.STRATEGIE_IRRFAHRT, C.STRATEGIE_MH, C.STRATEGIE_UMKEHR, C.STRATEGIE_PHASE, C.STRATEGIE_PLATZ, C.STRATEGIE_EINS)
    beste = max(float(h[name][tau]) for name in reihe)
    name = next(x for x in reihe if float(h[x][tau]) >= beste - 1e-9)
    return beste, name


def zone(tau: int, durchmesser: int, L: int) -> str:
    if tau < durchmesser:
        return "unter"
    if tau <= L - 2:
        return "fenster"
    return "ueber"


def verdict_fenster(tau: int, durchmesser: int, L: int, beste: float, name: str) -> tuple:
    z = zone(tau, durchmesser, L)
    if z == "unter":
        return "warning", (f"τ = {tau} liegt unter dem Durchmesser {durchmesser}: Keine Strategie entdeckt jeden Angriff mit positiver Wahrscheinlichkeit; "
                         "der informierte Angreifer findet immer einen Angriff mit Wert 0.")
    if z == "fenster":
        return "info", (f"τ = {tau} liegt im Fenster {durchmesser} bis {L - 2}: Jede Strategie ohne Zufall hat hier den Wert 0; die beste gefundene Strategie mit "
                        f"Zufall erreicht {zahl(beste)} ({C.STRATEGIE_KURZ[name]}). Das ist eine gefundene Strategie, nicht das Optimum.")
    return "success", (f"τ = {tau} ist mindestens L − 1 = {L - 1}: Der kürzeste Umlauf entdeckt hier jeden Angriff sicher; mehr kann Zufall nicht erreichen.")


# ----------------------------------------------------------------------------------------------------------------------------------
# Experiment 3: Zufall mit oder ohne Gedächtnis
# ----------------------------------------------------------------------------------------------------------------------------------

def kandidaten_zeilen(info: Netzinfo, tau: int, q: float) -> list:
    """Die Kandidaten an einer vorgerechneten Angriffsdauer: Wert, blinde Zeit, P(entdeckt), Entropie."""
    zeilen = []
    z = D.zelle(info.schluessel, tau)
    for name in (C.STRATEGIE_IRRFAHRT, C.STRATEGIE_MH, "umkehr_best", C.STRATEGIE_UMKEHR, C.STRATEGIE_PHASE, C.STRATEGIE_PLATZ, C.STRATEGIE_EINS):
        if name == "umkehr_best":
            s = S.umkehr(info.g, info.weg, z["umkehr_q"])
            text = f"Umkehr-Tour, bestes q = {de(z['umkehr_q'])}"
        else:
            s, _ = strategie(info, name, tau, q)
            text = f"Umkehr-Tour, Ihr q = {de(q)}" if name == C.STRATEGIE_UMKEHR else C.STRATEGIE_TEXT[name]
        b = K.blind(s, tau)
        zeilen.append({"name": name, "text": text, "wert": K.wert(s, tau), "zeit": b.zeit, "p": b.p, "entropie": K.entropie(s, tau)})
    return zeilen


def zellenwerte(schluessel: str, tau: int) -> dict:
    """Die gespeicherten Werte einer Zelle: bestes gemeinsames q, platzabhängig, gedächtnislos, ein Schritt."""
    z = D.zelle(schluessel, tau)
    return {C.STRATEGIE_UMKEHR: z["umkehr_wert"], C.STRATEGIE_PHASE: z["klassen"]["phase"]["wert"], C.STRATEGIE_PLATZ: z["klassen"]["platz"]["wert"],
            C.STRATEGIE_EINS: z["klassen"]["eins"]["wert"]}


def ordnung_der_zelle(werte: dict) -> tuple:
    """(Urteil, Abstand) des einen Schritts gegen den besten anderen Kandidaten: „vorn“, „gleich“ (knapp oder gleichauf) oder „hinten“."""
    abstand = werte[C.STRATEGIE_EINS] - max(werte[C.STRATEGIE_UMKEHR], werte[C.STRATEGIE_PHASE], werte[C.STRATEGIE_PLATZ])
    if abstand > VORN:
        return "vorn", abstand
    if abstand >= -GLEICH:
        return "gleich", abstand
    return "hinten", abstand


def fensterzellen() -> list:
    """Alle vorgerechneten Zellen (Netz, τ) mit τ im Fenster."""
    return [(k, t) for k in C.SCHLUESSEL for t in C.TAU_VORGERECHNET[k] if C.DURCHMESSER[k] <= t <= C.UMLAUF_LAENGE[k] - 2]


def zaehlung() -> dict:
    """Zählung über alle Fensterzellen, dazu der kleinste Vorsprung, der größte Anteil von Irrfahrt bzw. Metropolis-Hastings und die gleichauf liegenden Zellen."""
    erg = {"gesamt": 0, "vorn": 0, "gleich": 0, "hinten": 0, "kleinster_vorsprung": None, "gleich_zellen": [], "zufall_anteil_max": 0.0}
    for key, t in fensterzellen():
        urteil, abstand = ordnung_der_zelle(zellenwerte(key, t))
        erg["gesamt"] += 1
        erg[urteil] += 1
        if urteil == "vorn" and (erg["kleinster_vorsprung"] is None or abstand < erg["kleinster_vorsprung"]):
            erg["kleinster_vorsprung"] = abstand
        if urteil == "gleich":
            erg["gleich_zellen"].append((key, t))
        g = Z.netz_zum_schluessel(key)
        einfach = max(K.wert(S.irrfahrt(g), t), K.wert(S.metropolis_hastings(g), t))
        erg["zufall_anteil_max"] = max(erg["zufall_anteil_max"], einfach / zellenwerte(key, t)[C.STRATEGIE_EINS])
    return erg


def zaehlung_ohne_einsetzen() -> dict:
    """Dieselbe Zählung für die getrennt gesuchte Teilklasse „ein Schritt ohne Stehen“: In sie ist keine Kette der anderen Klassen eingesetzt (nur der Umlauf,
    eigene Starts und Ketten derselben Teilklasse von anderen Angriffsdauern). Hier ist „dahinter“ gegen keinen der drei anderen durch Einsetzen
    ausgeschlossen."""
    erg = {"gesamt": 0, "vorn": 0, "gleich": 0, "hinten": 0, "hinten_zellen": []}
    for key, t in fensterzellen():
        werte = zellenwerte(key, t)
        werte[C.STRATEGIE_EINS] = D.zelle(key, t)["klassen"]["eins_ohne"]["wert"]
        urteil, abstand = ordnung_der_zelle(werte)
        erg["gesamt"] += 1
        erg[urteil] += 1
        if urteil == "hinten":
            erg["hinten_zellen"].append((key, t, abstand))
    return erg


def satz_ohne_einsetzen(z: dict) -> str:
    wo = "; ".join(f"{Z.anzeigename(k)}, τ = {t}: {de(-a, 3)}" for k, t, a in z["hinten_zellen"])
    return (f"Ohne eingesetzte Ketten (nur die getrennt gesuchte Teilklasse ohne Stehen) lag der eine Schritt in {z['vorn']} von {z['gesamt']} Fensterzellen um mehr "
            f"als 0,01 vorn, in {z['gleich']} knapp davor oder gleichauf und in {z['hinten']} dahinter" + (f" ({wo})" if wo else "") + ".")


def starts(schluessel: str, tau: int, klasse: str) -> dict:
    """Werte je Zufallsstart (in Reihenfolge), Warmstarts und exakte Kandidaten einer Klasse; beste Werte nach den ersten 4, 20 und allen Starts."""
    pk = D.zelle(schluessel, tau)["klassen"][klasse]
    z = pk["zufallswerte"]
    return {"zufall": z, "warm": pk["warmwerte"], "exakt": pk["exaktwerte"], "wert": pk["wert"], "herkunft": pk["herkunft"],
            "praefix": [(m, max(z[:m])) for m in (4, 20, len(z)) if m <= len(z)]}


def netze_mit_darstellbarem_umlauf(klasse: str) -> list:
    """Netze, auf denen die Klasse eine Kette ohne Zufall mit Wert 1 bei τ = L − 1 enthält: gedächtnislos nur mit Rundtour ohne Wiederholung (L = n),
    mit einem Schritt Gedächtnis auf jedem Netz (Hilfssatz)."""
    return [k for k in C.SCHLUESSEL if klasse != C.STRATEGIE_PLATZ or C.UMLAUF_LAENGE[k] == Z.netz_zum_schluessel(k).n]


def umlauf_aus_zufall(klasse: str, schwelle: float = 0.999) -> tuple:
    """(Zahl der Zellen mit τ = L − 1, in denen kein einziger Zufallsstart die Schwelle erreicht, Zahl dieser Zellen, Zahl der Zufallsstarts über der
    Schwelle, Zahl aller Zufallsstarts) für die Klasse, über die Netze aus `netze_mit_darstellbarem_umlauf`."""
    ohne = zellen = treffer = gesamt = 0
    for key in netze_mit_darstellbarem_umlauf(klasse):
        t = C.UMLAUF_LAENGE[key] - 1
        z = D.zelle(key, t)["klassen"][klasse]["zufallswerte"]
        h = sum(x >= schwelle for x in z)
        zellen += 1
        ohne += h == 0
        treffer += h
        gesamt += len(z)
    return ohne, zellen, treffer, gesamt


def verdict_gedaechtnis(z: dict, schluessel: str, tau: int, durchmesser: int, L: int, werte: dict) -> tuple:
    kopf = (f"In {z['vorn']} von {z['gesamt']} gemessenen Fensterzellen (acht Netze) lag die beste gefundene Kette mit einem Schritt Gedächtnis um mehr als 0,01 "
            f"vor Umkehr-Tour, platzabhängiger Umkehr und gedächtnisloser Kette, in {z['gleich']} knapp davor oder gleichauf, in {z['hinten']} dahinter.")
    if zone(tau, durchmesser, L) != "fenster":
        ende = f" Ihre Zelle (τ = {tau}) liegt nicht im Fenster; dort ist der Vergleich nicht Teil der Zählung."
    else:
        urteil, abstand = ordnung_der_zelle(werte)
        wort = {"vorn": f"liegt sie um {de(abstand, 3)} vorn", "gleich": "liegt sie knapp davor oder gleichauf",
                "hinten": f"liegt sie um {de(-abstand, 3)} dahinter"}[urteil]
        ende = f" In Ihrer Zelle (τ = {tau}) {wort} ({zahl(werte[C.STRATEGIE_EINS])})."
    return "info", kopf + ende + " Gezeigt sind gefundene Ketten, nicht das Optimum."


# ----------------------------------------------------------------------------------------------------------------------------------
# Experiment 4: Zufälligkeit ist kein Schutzmaß
# ----------------------------------------------------------------------------------------------------------------------------------

def entropie_punkte(info: Netzinfo, tau: int) -> list:
    """Punkte (Name, Entropie der Zustandsfolge, informierter Wert, blinde Zeit) bei einer vorgerechneten Angriffsdauer."""
    punkte = []

    def merke(text, art, s):
        punkte.append({"text": text, "art": art, "entropie": K.entropie(s, tau), "wert": K.wert(s, tau), "zeit": K.blind(s, tau).zeit})

    merke("kürzester Umlauf", C.STRATEGIE_TOUR, S.weg_strategie(info.g, info.weg))
    merke("einfache Irrfahrt", C.STRATEGIE_IRRFAHRT, S.irrfahrt(info.g))
    merke("Metropolis-Hastings", C.STRATEGIE_MH, S.metropolis_hastings(info.g))
    for q in ENTROPIE_Q:
        merke(f"Umkehr-Tour, q = {de(q)}", C.STRATEGIE_UMKEHR, S.umkehr(info.g, info.weg, q))
    for klasse in C.OPTIMIERTE:
        merke(C.STRATEGIE_TEXT[klasse], klasse, D.kette(info.schluessel, tau, klasse))
    return punkte


def verkehrte_paare(punkte: list) -> list:
    """Paare (A, B), in denen A mehr Entropie, aber den kleineren Wert hat (Abstände jeweils über 1e-6). Zuerst Paare, in denen A die einfache Irrfahrt oder
    Metropolis-Hastings ist (die naheliegenden „zufälligen“ Ketten), darin nach Werteabstand absteigend."""
    erg = [(a, b) for a in punkte for b in punkte if a["entropie"] > b["entropie"] + 1e-6 and a["wert"] < b["wert"] - 1e-6]
    return sorted(erg, key=lambda p: (p[0].get("art") not in (C.STRATEGIE_IRRFAHRT, C.STRATEGIE_MH), -(p[1]["wert"] - p[0]["wert"]), p[0]["text"], p[1]["text"]))


def verdict_entropie(punkte: list) -> tuple:
    paare = verkehrte_paare(punkte)
    if all(p["wert"] <= 1e-12 for p in punkte):
        return "info", "Bei diesem τ haben alle gezeigten Strategien den Wert 0; ein Vergleich mit der Entropie sagt hier nichts."
    if not paare:
        return "info", "Bei diesen Ketten und diesem τ findet sich kein Paar, in dem mehr Entropie mit kleinerem Wert einhergeht."
    a, b = paare[0]
    return "warning", (f"Bei diesen Ketten ordnet die Entropie den Schutz nicht: {a['text']} hat mehr Entropie als {b['text']} ({de(a['entropie'])} gegen "
                       f"{de(b['entropie'])} Bit je Schritt) und trotzdem den kleineren Wert ({zahl(a['wert'])} gegen {zahl(b['wert'])}).")


def handnetz_tripel() -> list:
    """Das Handnetz mit zwei Türen bei τ = 3: Metropolis-Hastings, einfache Irrfahrt und der Zufallsweg auf dem Rundweg (Umkehr-Tour, q = 0,5)."""
    g = N.handnetz(2)
    ketten = (("Metropolis-Hastings", S.metropolis_hastings(g)), ("einfache Irrfahrt", S.irrfahrt(g)),
              ("Zufallsweg auf dem Rundweg (Umkehr, q = 0,5)", S.umkehr(g, D.umlauf("hand2"), 0.5)))
    return [{"text": t, "entropie": K.entropie(s, 3), "wert": K.wert(s, 3), "zeit": K.blind(s, 3).zeit} for t, s in ketten]
