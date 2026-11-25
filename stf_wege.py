"""Geschlossene Wege durch alle Plätze (Umläufe), Rundenweg und die Rechnungen für periodische Wege ohne Zufall (ohne Streamlit).

Ein Weg ist eine Liste von Plätzen w[0 … P−1]; nach w[P−1] folgt wieder w[0]. Besuchslücke eines Platzes = Abstand zweier aufeinanderfolgender Besuche
(zyklisch). Für periodische Wege mit zufälliger Phase gilt: mittlere Schritte bis zum nächsten Besuch = Σ_Lücken g·(g−1)/2 / P je Platz (Lückenformel),
und gegen den informierten Angreifer ist der Wert 1 genau dann, wenn jede Lücke ≤ τ + 1 ist, sonst 0.
"""

import stf_netze as N


def ist_geschlossener_weg(g: N.Netz, weg) -> bool:
    """Jeder Schritt (auch der letzte zurück zum Anfang) ist eine Kante und jeder Platz kommt vor."""
    return len(weg) > 0 and set(weg) == set(range(g.n)) and all(N.hat_kante(g, weg[i], weg[(i + 1) % len(weg)]) for i in range(len(weg)))


def luecken(weg, n: int) -> list:
    """Je Platz die Liste der Besuchslücken; leere Liste, wenn der Platz nie besucht wird."""
    P = len(weg)
    erg = []
    for v in range(n):
        z = [t for t, x in enumerate(weg) if x == v]
        erg.append([((z[(i + 1) % len(z)] - a) % P) or P for i, a in enumerate(z)])
    return erg


def groesste_luecke(weg, n: int) -> float:
    return max(max(x) if x else float("inf") for x in luecken(weg, n))


def wert_ohne_zufall(weg, n: int, tau: int) -> int:
    """Wert gegen den informierten Angreifer: 1, wenn jede Besuchslücke ≤ τ + 1 ist, sonst 0."""
    return int(groesste_luecke(weg, n) <= tau + 1)


def zeit_je_platz(weg, n: int) -> list:
    """Mittlere Schritte bis zum nächsten Besuch je Platz bei zufälliger Phase (Lückenformel)."""
    P = len(weg)
    return [sum(g * (g - 1) for g in x) / (2 * P) if x else float("inf") for x in luecken(weg, n)]


def blind_zeit_weg(weg, n: int) -> float:
    """Mittlere Schritte bis zur Entdeckung, Platz gleich wahrscheinlich."""
    return sum(zeit_je_platz(weg, n)) / n


def p_fenster(weg, n: int, tau: int) -> float:
    """P(entdeckt) bei zufälliger Phase: mittlere Zahl verschiedener Plätze im Fenster der Zeitpunkte 0 … τ, geteilt durch n."""
    P = len(weg)
    return sum(len({weg[(t + i) % P] for i in range(tau + 1)}) for t in range(P)) / (P * n)


def doppelte_gerichtete_kanten(weg) -> int:
    """Wie oft eine gerichtete Kante mehr als einmal benutzt wird (bei kürzesten Umläufen nie)."""
    P = len(weg)
    return P - len({(weg[i], weg[(i + 1) % P]) for i in range(P)})


def alle_umlaeufe(g: N.Netz, laenge: int, grenze: int = 5000, knotengrenze: int = 20_000_000, start: int = 0):
    """Geschlossene Wege der Länge `laenge` durch alle Plätze ab `start`, per Tiefensuche mit Beschneidung (höchstens `grenze` Stück).

    Gibt (Wege, vollständig). Nachbarn mit wenigen unbesuchten Nachbarn zuerst. Beschneidung: mehr offene Plätze als Restschritte − 1, oder der Rückweg zum Start
    passt nicht mehr."""
    nb = N.nachbarn(g)
    D = N.abstaende(g)
    bipartit = all((D[0, u] + D[0, v]) % 2 == 1 for u, v in g.kanten)      # dann hat jeder Rückweg die Parität des Abstands
    weg, zahl, wege = [start], [0] * g.n, []
    zahl[start] = 1
    knoten = 0

    def suche(offen):
        nonlocal knoten
        knoten += 1
        if len(wege) >= grenze or knoten > knotengrenze:
            return
        t = len(weg) - 1
        u = weg[-1]
        if t == laenge:
            if u == start and offen == 0:
                wege.append(tuple(weg[:-1]))
            return
        rest = laenge - t
        if offen > rest - 1 and offen > 0:
            return
        if D[u, start] > rest or (bipartit and (rest - D[u, start]) % 2 == 1):
            return
        for v in sorted(nb[u], key=lambda x: (zahl[x] > 0, sum(zahl[w] == 0 for w in nb[x]), x)):
            neu = zahl[v] == 0
            weg.append(v)
            zahl[v] += 1
            suche(offen - neu)
            weg.pop()
            zahl[v] -= 1

    suche(g.n - 1)
    return wege, len(wege) < grenze and knoten <= knotengrenze


def rundenweg(kreis, abstecher: int, runden: int) -> list:
    """`runden` Runden auf dem Kreis `kreis`, dazu einmal je Periode ein Abstecher von kreis[0] zum Platz `abstecher` und zurück."""
    return [kreis[0], abstecher] + list(kreis) * runden
