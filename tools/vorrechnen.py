"""Vorrechnen (Bauwerkzeug, offline): kürzeste Umläufe und die optimierten Ketten der Demo.

Aufruf (aus dem Demo-Ordner, mit OMP_NUM_THREADS=1):
    python tools/vorrechnen.py wege                              -> daten/netze.json
    python tools/vorrechnen.py zellen --ablage ORDNER [--sekunden 420] [--netze hand2,baum]
                                                                 -> je Zelle (Netz, τ) eine Datei in ORDNER, vorhandene werden übersprungen
    python tools/vorrechnen.py zusammen --ablage ORDNER          -> daten/ketten.json (Kreuzprüfung über die vorgerechneten τ, Einbettungen dort,
                                                                    Werte neu gerechnet)

Zufall: SplitMix64 mit festen Zufalls-Seeds je Zelle und Klasse (`seed_der_zelle`). Er steuert nur die Anfangswerte des Optimierers; L-BFGS-Ergebnisse
sind plattformabhängig, ein neuer Lauf kann andere Ketten finden. Deshalb werden die Matrizen gespeichert.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import optimierer as O  # noqa: E402
import stf_constants as C  # noqa: E402
import stf_kette as K  # noqa: E402
import stf_rng as R  # noqa: E402
import stf_strategien as S  # noqa: E402
import stf_szenario as Z  # noqa: E402
import stf_wege as W  # noqa: E402

SEED_BASIS = 505000
KLASSEN_NR = {"phase": 1, "platz": 2, "eins": 3, "eins_ohne": 4}
STARTS = {"phase": 12, "platz": 200, "eins": 24, "eins_ohne": 12}
STELLEN = 12                      # gespeicherte Wahrscheinlichkeiten auf so viele Nachkommastellen


def seed_der_zelle(schluessel: str, tau: int, klasse: str) -> int:
    return SEED_BASIS + 10000 * C.SCHLUESSEL.index(schluessel) + 10 * tau + KLASSEN_NR[klasse]


# ----------------------------------------------------------------------------------------------------------------------------------
# Umläufe
# ----------------------------------------------------------------------------------------------------------------------------------

def rechne_wege() -> dict:
    erg = {}
    for key in C.SCHLUESSEL:
        g = Z.netz_zum_schluessel(key)
        L = C.UMLAUF_LAENGE[key]
        wege, vollstaendig = W.alle_umlaeufe(g, L, grenze=5000, knotengrenze=150_000_000 if key == "halle5" else 3_000_000)
        assert wege, key
        zeiten = [W.blind_zeit_weg(w, g.n) for w in wege]
        beste = min(zeiten)
        weg = min(w for w, z in zip(wege, zeiten) if z <= beste + 1e-12)
        assert W.ist_geschlossener_weg(g, weg) and len(weg) == L and W.doppelte_gerichtete_kanten(weg) == 0
        eintrag = {"weg": list(weg), "L": L, "gefunden": len(wege), "vollstaendig": bool(vollstaendig),
                   "blind_min": beste, "blind_max": max(zeiten), "blind_werte": len({round(z, 9) for z in zeiten})}
        if key in C.RUNDENWEG_NETZE:
            eintrag["rundenweg"] = rundenweg_bauteile(g)
            # größte blinde Entdeckungswahrscheinlichkeit je τ über ALLE kürzesten Umläufe (nur sinnvoll bei vollständiger Aufzählung)
            assert vollstaendig, key
            eintrag["p_max_je_tau"] = [max(W.p_fenster(w, g.n, t) for w in wege) for t in range(L + 1)]
        erg[key] = eintrag
        print(key, {k: v for k, v in eintrag.items() if k != "weg"}, flush=True)
    return erg


def rundenweg_bauteile(g) -> dict:
    """Kreis durch alle Plätze außer der Ecke 0 und der Abstecher dorthin (Hallen mit ungerader Seite)."""
    import stf_netze as N
    rest = [v for v in range(g.n) if v != 0]
    nr = {v: i for i, v in enumerate(rest)}
    teil = N.netz("ohne Ecke", len(rest), [(nr[u], nr[v]) for u, v in g.kanten if u and v])
    kreise, _ = W.alle_umlaeufe(teil, len(rest), grenze=1, knotengrenze=20_000_000)
    kreis = [rest[i] for i in kreise[0]]
    start = next(i for i, v in enumerate(kreis) if N.hat_kante(g, v, 0))
    return {"kreis": kreis[start:] + kreis[:start], "abstecher": 0}


# ----------------------------------------------------------------------------------------------------------------------------------
# Zellen
# ----------------------------------------------------------------------------------------------------------------------------------

def eintraege(P: np.ndarray, klasse) -> list:
    """Dünn besetzte Darstellung der auf die Klasse eingeschränkten Matrix: [Zustand, Nachfolger, Wahrscheinlichkeit] in den Nummern der vollen Klasse."""
    return [[int(i), int(j), round(float(P[i, j]), STELLEN)] for i in klasse for j in np.flatnonzero(P[i] > 0)]


def paket(suche: O.Suche, P: np.ndarray, tau: int, herkunft: str) -> dict:
    s = suche.kette(P)
    info = K.informiert(s, tau)
    return {"wert": info.wert, "klasse": list(info.klasse), "eintraege": eintraege(s.P, info.klasse), "herkunft": herkunft}


def suche_klasse(suche: O.Suche, tau: int, exakt: dict, warm: dict, starts: int, seed: int, streuungen=O.STREUUNGEN):
    """exakt: {Name: Matrix} (ohne Optimierung gültige Kandidaten); warm: {Name: Matrix} als Ausgangspunkt. Gibt (Paket, Zufallswerte, Warmwerte, Exaktwerte)."""
    bester, bm, woher = -1.0, None, ""
    exaktwerte, warmwerte, zufallswerte = {}, {}, []
    for name, M in exakt.items():
        w = suche.wert(M, tau)
        exaktwerte[name] = w
        if w > bester + K.GLEICHSTAND:
            bester, bm, woher = w, M, f"exakt: {name}"
    for name, M in warm.items():
        w, P = suche.lauf(suche.logits(M), tau, O.STUFEN_WARM)
        warmwerte[name] = w
        if w > bester + K.GLEICHSTAND:
            bester, bm, woher = w, P, f"Warmstart: {name}"
    rng = R.SplitMix64(seed)
    for i in range(starts):
        w, P = suche.lauf(suche.zufall(rng, streuungen[i % len(streuungen)]), tau, O.STUFEN)
        zufallswerte.append(w)
        if w > bester + K.GLEICHSTAND:
            bester, bm, woher = w, P, f"Zufallsstart {i + 1}"
    return paket(suche, bm, tau, woher), zufallswerte, warmwerte, exaktwerte


def rechne_zelle(key: str, tau: int, weg: list) -> dict:
    t0 = time.time()
    g = Z.netz_zum_schluessel(key)
    L = len(weg)
    u_wert, u_q = S.beste_umkehr(weg, g.n, tau)
    umkehr = S.umkehr_matrix(L, u_q)
    zelle = {"netz": key, "tau": tau, "umkehr_wert": u_wert, "umkehr_q": u_q, "klassen": {}}
    dauer = {}

    def merke(name, ergebnis, seit):
        pk, zufall, warm, exakt = ergebnis
        pk.update(zufallswerte=[round(x, 5) for x in zufall], warmwerte={k: round(v, 6) for k, v in warm.items()},
                  exaktwerte={k: round(v, 6) for k, v in exakt.items()}, seed=seed_der_zelle(key, tau, name))
        zelle["klassen"][name] = pk
        dauer[name] = round(time.time() - seit, 1)

    # platzabhängige Umkehr
    t = time.time()
    sp = O.suche_phase(g, weg)
    # Der Umlauf selbst (q = 0, ohne Zufall) ist in jeder Klasse, die ihn darstellen kann, ein exakter Kandidat
    merke("phase", suche_klasse(sp, tau, {"Umlauf ohne Zufall": S.umkehr_matrix(L, 0.0), "Umkehr-Tour": umkehr},
                                {"Umkehr-Tour": umkehr, "q = 0,05": S.umkehr_matrix(L, 0.05), "q = 0,5": S.umkehr_matrix(L, 0.5)},
                                STARTS["phase"], seed_der_zelle(key, tau, "phase"), streuungen=(1.0, 2.0, 4.0)), t)

    # gedächtnislos
    t = time.time()
    spl = O.suche_platz(g)
    warm = {}
    for q in (0.01, 0.5):
        M = np.zeros((g.n, g.n))
        for i in range(L):
            M[weg[i], weg[(i + 1) % L]] += 1 - q
            M[weg[i], weg[i - 1]] += q
        warm[f"Umlauf mit q = {q}"] = M / M.sum(axis=1)[:, None]
    basis = {"einfache Irrfahrt": S.irrfahrt(g).P, "Metropolis-Hastings": S.metropolis_hastings(g).P}
    if len(set(weg)) == L:
        M = np.zeros((g.n, g.n))
        M[list(weg), list(weg[1:]) + [weg[0]]] = 1.0
        basis["Umlauf ohne Zufall"] = M
    merke("platz", suche_klasse(spl, tau, basis, warm, STARTS["platz"], seed_der_zelle(key, tau, "platz")), t)
    beste_platz = voll(zelle["klassen"]["platz"], spl.N)

    # ein Schritt Gedächtnis ohne Stehen (Teilklasse)
    t = time.time()
    se0 = O.suche_kanten(g, stehen=False)
    warm0 = {f"Umlauf vorwärts, q = {q}": O.warm_vorwaerts(g, weg, q, False) for q in (0.03, 0.2)}
    merke("eins_ohne", suche_klasse(se0, tau, {"Umlauf ohne Zufall": O.warm_vorwaerts(g, weg, 0.0, False)}, warm0,STARTS["eins_ohne"], seed_der_zelle(key, tau, "eins_ohne"), streuungen=(0.5, 1.0, 2.0, 4.0)), t)
    beste_ohne = voll(zelle["klassen"]["eins_ohne"], se0.N)

    # ein Schritt Gedächtnis mit Stehen; enthält alle gedächtnislosen Ketten, die Teilklasse ohne Stehen und (auf Umläufen ohne doppelten Platz) beide Umkehr-Touren
    t = time.time()
    se = O.suche_kanten(g, stehen=True)
    einbettungen = {"gedächtnislos": O.einbetten_platz(g, beste_platz), "ohne Stehen": O.einbetten_ohne_stehen(g, beste_ohne)}
    if O.phase_ist_darstellbar(weg):
        einbettungen["Umkehr-Tour"] = O.einbetten_phase(g, weg, umkehr)
        einbettungen["platzabhängige Umkehr"] = O.einbetten_phase(g, weg, voll(zelle["klassen"]["phase"], 2 * L))
    warm = {f"Umlauf vorwärts, q = {q}": O.warm_vorwaerts(g, weg, q, True) for q in (0.03, 0.2)}
    warm.update(einbettungen)
    exakt = {"Umlauf ohne Zufall": O.warm_vorwaerts(g, weg, 0.0, True), **einbettungen}
    merke("eins", suche_klasse(se, tau, exakt, warm, STARTS["eins"], seed_der_zelle(key, tau, "eins"), streuungen=(0.5, 1.0, 2.0, 4.0)), t)

    zelle["dauer"] = dauer
    zelle["sekunden"] = round(time.time() - t0, 1)
    return zelle


def voll(pk: dict, groesse: int) -> np.ndarray:
    """Matrix in voller Größe aus einem Paket; Zeilen außerhalb der Klasse bekommen die Gleichverteilung über die Klasse (nur für Einbettungen, deren
    Wert ohnehin neu über alle abgeschlossenen Klassen gerechnet wird)."""
    P = np.zeros((groesse, groesse))
    for i, j, p in pk["eintraege"]:
        P[i, j] = p
    leer = np.flatnonzero(P.sum(axis=1) == 0)
    if len(leer):
        P[np.ix_(leer, pk["klasse"])] = 1.0 / len(pk["klasse"])
    return P / P.sum(axis=1)[:, None]


def rechne_zellen(ablage: Path, sekunden: float, netze) -> None:
    wege = json.loads((ROOT / "daten" / "netze.json").read_text(encoding="utf-8"))
    ablage.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    je_netz = {}
    offen = [(k, t) for k in netze for t in C.TAU_VORGERECHNET[k] if not (ablage / f"{k}_{t}.json").exists()]
    print(f"{len(offen)} Zellen offen", flush=True)
    for key, tau in offen:
        geschaetzt = je_netz.get(key, {"halle6": 200.0, "halle5": 90.0}.get(key, 45.0))
        if time.time() - t0 + 1.15 * geschaetzt > sekunden:
            print("Zeitbudget erreicht", flush=True)
            break
        zelle = rechne_zelle(key, tau, wege[key]["weg"])
        (ablage / f"{key}_{tau}.json").write_text(json.dumps(zelle, ensure_ascii=False), encoding="utf-8")
        je_netz[key] = zelle["sekunden"]
        k = zelle["klassen"]
        print(f"{key} tau={tau}: umkehr {zelle['umkehr_wert']:.4f} (q={zelle['umkehr_q']}) phase {k['phase']['wert']:.4f} platz {k['platz']['wert']:.4f} "
              f"ohne {k['eins_ohne']['wert']:.4f} eins {k['eins']['wert']:.4f} [{zelle['sekunden']} s]", flush=True)
    rest = sum(1 for k in netze for t in C.TAU_VORGERECHNET[k] if not (ablage / f"{k}_{t}.json").exists())
    print(f"noch offen: {rest}; Laufzeit {time.time() - t0:.0f} s")


# ----------------------------------------------------------------------------------------------------------------------------------
# Zusammenführen
# ----------------------------------------------------------------------------------------------------------------------------------

def strategie_aus(pk: dict, ort, n: int) -> K.Strategie:
    """Wie `stf_daten.strategie_aus_paket`, hier ohne die Datei daten/ketten.json."""
    import stf_daten as D
    return D.strategie_aus_paket(pk, ort, n)


def zusammen(ablage: Path) -> dict:
    wege = json.loads((ROOT / "daten" / "netze.json").read_text(encoding="utf-8"))
    erg = {"zellen": {}}
    for key in C.SCHLUESSEL:
        g = Z.netz_zum_schluessel(key)
        weg = wege[key]["weg"]
        L = len(weg)
        suchen = {"phase": O.suche_phase(g, weg), "platz": O.suche_platz(g), "eins": O.suche_kanten(g, True), "eins_ohne": O.suche_kanten(g, False)}
        taus = C.TAU_VORGERECHNET[key]
        zellen = {t: json.loads((ablage / f"{key}_{t}.json").read_text(encoding="utf-8")) for t in taus}
        # Kreuzprüfung und Einbettungen wechseln sich ab, bis sich nichts mehr ändert
        for runde in range(10):
            geaendert = 0
            # 1. Kreuzprüfung: jede gespeicherte Kette wird an jedem vorgerechneten τ desselben Netzes bewertet; die bessere gewinnt
            stand = {t: {c: dict(zellen[t]["klassen"][c]) for c in suchen} for t in taus}
            for c, su in suchen.items():
                for quelle in taus:
                    pk = stand[quelle][c]
                    kurve = K.wertkurve(strategie_aus(pk, su.ort, g.n), taus[-1])
                    for t in taus:
                        if t != quelle and kurve[t] > zellen[t]["klassen"][c]["wert"] + 1e-9:
                            zellen[t]["klassen"][c].update(wert=float(kurve[t]), klasse=pk["klasse"], eintraege=pk["eintraege"],
                                                           herkunft=f"übernommen von τ = {quelle}")
                            geaendert += 1
            # 2. Einbettungen (nur an den vorgerechneten τ): „ein Schritt“ bekommt gedächtnislos, ohne Stehen und, wenn darstellbar, beide Umkehr-Touren,
            #    die platzabhängige Umkehr bekommt die Umkehr-Tour
            for t in taus:
                z = zellen[t]
                kandidaten = [("gedächtnislos", O.einbetten_platz(g, voll(z["klassen"]["platz"], g.n))),
                              ("ohne Stehen", O.einbetten_ohne_stehen(g, voll(z["klassen"]["eins_ohne"], suchen["eins_ohne"].N)))]
                if O.phase_ist_darstellbar(weg):
                    kandidaten.append(("platzabhängige Umkehr", O.einbetten_phase(g, weg, voll(z["klassen"]["phase"], 2 * L))))
                    kandidaten.append(("Umkehr-Tour", O.einbetten_phase(g, weg, S.umkehr_matrix(L, z["umkehr_q"]))))
                for name, M in kandidaten:
                    pk = paket(suchen["eins"], M, t, f"exakt: {name}")
                    if pk["wert"] > z["klassen"]["eins"]["wert"] + 1e-9:
                        z["klassen"]["eins"].update(pk)
                        geaendert += 1
                pu = paket(suchen["phase"], S.umkehr_matrix(L, z["umkehr_q"]), t, "exakt: Umkehr-Tour")
                if pu["wert"] > z["klassen"]["phase"]["wert"] + 1e-9:
                    z["klassen"]["phase"].update(pu)
                    geaendert += 1
            print(f"  {key} Runde {runde + 1}: {geaendert} Übernahmen", flush=True)
            if not geaendert:
                break
        else:
            raise RuntimeError(f"{key}: die Übernahmen kommen nicht zur Ruhe")
        # 3. Werte aus den gerundeten Matrizen neu rechnen (diese Zahlen stehen in der Datei)
        for t in taus:
            z = zellen[t]
            for c, su in suchen.items():
                z["klassen"][c]["wert"] = K.wert(strategie_aus(z["klassen"][c], su.ort, g.n), t)
            del z["netz"], z["tau"], z["dauer"]
            erg["zellen"][f"{key}:{t}"] = z
        print(key, "fertig", flush=True)
    erg["starts"] = STARTS
    erg["seed_basis"] = SEED_BASIS
    return erg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("teil", choices=("wege", "zellen", "zusammen"))
    p.add_argument("--ablage", type=Path)
    p.add_argument("--sekunden", type=float, default=420.0)
    p.add_argument("--netze", default=",".join(C.SCHLUESSEL))
    a = p.parse_args()
    (ROOT / "daten").mkdir(exist_ok=True)
    if a.teil == "wege":
        (ROOT / "daten" / "netze.json").write_text(json.dumps(rechne_wege(), ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    elif a.teil == "zellen":
        rechne_zellen(a.ablage, a.sekunden, a.netze.split(","))
    else:
        (ROOT / "daten" / "ketten.json").write_text(json.dumps(zusammen(a.ablage), ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8",
                                                    newline="\n")


if __name__ == "__main__":
    main()
