"""Konstanten: Netze, Regler-Grenzen, Raster der vorgerechneten Angriffsdauern, Presets, Farben."""

NETZ_HAND2 = "hand2"
NETZ_HAND1 = "hand1"
NETZ_HALLE = "halle"
NETZ_HALLEN33 = "hallen33"
NETZ_BAUM = "baum"
NETZE = (NETZ_HAND2, NETZ_HAND1, NETZ_HALLE, NETZ_HALLEN33, NETZ_BAUM)
NETZ_TEXT = {
    NETZ_HAND2: "Handnetz zwei Hallen, zwei Türen (6 Plätze)",
    NETZ_HAND1: "Handnetz zwei Hallen, eine Tür (6 Plätze)",
    NETZ_HALLE: "Halle a×a (Gitter)",
    NETZ_HALLEN33: "Zwei Hallen 3×3, zwei gleichmäßig verteilte Türen (18 Plätze)",
    NETZ_BAUM: "Verzweigte Gänge (Baum, 15 Plätze)",
}
A_MIN, A_MAX, DEFAULT_A = 3, 6, 4

# Netzschlüssel (ein Eintrag je vorgerechnetem Netz) -> Länge L des kürzesten Umlaufs und vorgerechnete Angriffsdauern τ
SCHLUESSEL = ("hand2", "hand1", "halle3", "halle4", "halle5", "halle6", "hallen33", "baum")
UMLAUF_LAENGE = {"hand2": 6, "hand1": 8, "halle3": 10, "halle4": 16, "halle5": 26, "halle6": 36, "hallen33": 18, "baum": 28}
DURCHMESSER = {"hand2": 3, "hand1": 3, "halle3": 4, "halle4": 6, "halle5": 8, "halle6": 10, "hallen33": 7, "baum": 6}
TAU_VORGERECHNET = {
    "hand2": (3, 4, 5),
    "hand1": (3, 4, 5, 6, 7),
    "halle3": (4, 5, 6, 7, 8, 9),
    "halle4": (6, 8, 10, 12, 14, 15),
    "halle5": (8, 12, 16, 20, 24, 25),
    "halle6": (10, 16, 22, 28, 32, 34, 35),
    "hallen33": (7, 9, 11, 13, 15, 16, 17),
    "baum": (6, 10, 14, 18, 20, 23, 26, 27),
}
RUNDEN = 50                       # Runden des Rundenwegs vor jedem Abstecher (nur Hallen mit ungerader Seite)
RUNDENWEG_NETZE = ("halle3", "halle5")

STRATEGIE_TOUR = "tour"
STRATEGIE_IRRFAHRT = "irrfahrt"
STRATEGIE_MH = "mh"
STRATEGIE_UMKEHR = "umkehr"
STRATEGIE_PHASE = "phase"
STRATEGIE_PLATZ = "platz"
STRATEGIE_EINS = "eins"
STRATEGIE_RUNDENWEG = "rundenweg"
STRATEGIEN = (STRATEGIE_TOUR, STRATEGIE_IRRFAHRT, STRATEGIE_MH, STRATEGIE_UMKEHR, STRATEGIE_PHASE, STRATEGIE_PLATZ, STRATEGIE_EINS)
OPTIMIERTE = (STRATEGIE_PHASE, STRATEGIE_PLATZ, STRATEGIE_EINS)
KANDIDATEN = (STRATEGIE_UMKEHR, STRATEGIE_PHASE, STRATEGIE_PLATZ, STRATEGIE_EINS)
STRATEGIE_TEXT = {
    STRATEGIE_TOUR: "kürzester Umlauf (ohne Zufall)",
    STRATEGIE_IRRFAHRT: "einfache Irrfahrt",
    STRATEGIE_MH: "Metropolis-Hastings (gleichverteilt)",
    STRATEGIE_UMKEHR: "Umkehr-Tour, gemeinsames q",
    STRATEGIE_PHASE: "platzabhängige Umkehr (beste gefundene)",
    STRATEGIE_PLATZ: "gedächtnislos (beste gefundene)",
    STRATEGIE_EINS: "ein Schritt Gedächtnis (beste gefundene)",
    STRATEGIE_RUNDENWEG: "Rundenweg (ohne Zufall)",
}
STRATEGIE_KURZ = {
    STRATEGIE_TOUR: "Umlauf",
    STRATEGIE_IRRFAHRT: "Irrfahrt",
    STRATEGIE_MH: "Metropolis-Hastings",
    STRATEGIE_UMKEHR: "Umkehr-Tour",
    STRATEGIE_PHASE: "platzabh. Umkehr",
    STRATEGIE_PLATZ: "gedächtnislos",
    STRATEGIE_EINS: "ein Schritt",
    STRATEGIE_RUNDENWEG: "Rundenweg",
}
FARBEN = {
    STRATEGIE_TOUR: "#222222",
    STRATEGIE_IRRFAHRT: "#8c8c8c",
    STRATEGIE_MH: "#b07aa1",
    STRATEGIE_UMKEHR: "#4c78a8",
    STRATEGIE_PHASE: "#72b7b2",
    STRATEGIE_PLATZ: "#e69f00",
    STRATEGIE_EINS: "#2F6B65",
    STRATEGIE_RUNDENWEG: "#d1495b",
}

Q_MIN, Q_MAX, Q_SCHRITT = 0.01, 0.99, 0.01
SEED_MAX = 999999
ANIMATION_SCHRITTE = 60

DEFAULT_SEED = 20


def netz_schluessel(netz: str, a: int) -> str:
    return f"halle{int(a)}" if netz == NETZ_HALLE else netz


def tau_standard(schluessel: str) -> int:
    """Ein vorgerechneter Wert in der Mitte des Fensters."""
    taus = [t for t in TAU_VORGERECHNET[schluessel] if t <= UMLAUF_LAENGE[schluessel] - 2]
    return taus[len(taus) // 2]


def _preset(netz, a, tau, strategie, q=0.5, tau_opt=None, kandidat=STRATEGIE_EINS):
    return {"netz": netz, "a": a, "tau": tau, "strategie": strategie, "q": q, "tau_opt": tau if tau_opt is None else tau_opt, "kandidat": kandidat,
            "seed": DEFAULT_SEED}


PRESETS = {
    "Von Hand: zwei Türen, τ = 3": _preset(NETZ_HAND2, DEFAULT_A, 3, STRATEGIE_UMKEHR, q=0.5, kandidat=STRATEGIE_PHASE),
    "Eine Tür: Umlauf mit Wiederholung": _preset(NETZ_HAND1, DEFAULT_A, 5, STRATEGIE_TOUR),
    "Halle 4×4, τ = 12": _preset(NETZ_HALLE, 4, 12, STRATEGIE_EINS),
    "Halle 5×5: ein Platz doppelt": _preset(NETZ_HALLE, 5, 12, STRATEGIE_TOUR),
    "Verzweigte Gänge (Baum, 15 Plätze)": _preset(NETZ_BAUM, DEFAULT_A, 20, STRATEGIE_EINS),
}
PRESET_HELP = {
    "Von Hand: zwei Türen, τ = 3": "Das kleinste Netz zum Nachrechnen: τ liegt am unteren Rand des Fensters. Gezeigt wird die Umkehr-Tour mit q = 0,5, also der Zufallsweg auf dem Rundweg.",
    "Eine Tür: Umlauf mit Wiederholung": "Mit nur einer Tür muss der Umlauf sie zweimal benutzen: Länge 8 statt 6, und die blinde Zeit ist nicht mehr (n − 1)/2.",
    "Halle 4×4, τ = 12": "16 Plätze, Angriffsdauer im Fenster. Gezeigt wird die beste gefundene Kette mit einem Schritt Gedächtnis.",
    "Halle 5×5: ein Platz doppelt": "25 Plätze, ungerade Seite: Jeder kürzeste Umlauf besucht einen Platz doppelt. Hier lohnt der Blick auf den Rundenweg gegen den blinden Angreifer.",
    "Verzweigte Gänge (Baum, 15 Plätze)": "Binärbaum: Jeder kürzeste Umlauf begeht jeden Gang zweimal. Kontrastnetz zu den Hallen.",
}
