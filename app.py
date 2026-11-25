"""Zufall oder Rundtour? - Streife als Irrfahrt auf Netzen - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Ein Wächter läuft auf einem Netz. Wie gut entdeckt eine Rundtour, eine Zufallskette oder eine Kette mit Gedächtnis einen Angriff, je nachdem, was der Angreifer
weiß? Forschungsmodell. Aufbau und Regeln stehen im DEMO-PLAYBOOK.md (§2). Nichts wird in der App optimiert: Die optimierten Ketten sind vorgerechnet und
gespeichert (tools/vorrechnen.py); ihre Werte rechnet die App exakt neu.

Lauffähig mit: streamlit run app.py
"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # viele kleine Gleichungssysteme: mit mehreren BLAS-Threads sind sie um Größenordnungen langsamer

import streamlit as st  # noqa: E402

import stf_constants as C  # noqa: E402
import stf_daten as D  # noqa: E402
import stf_evaluation as E  # noqa: E402
import stf_simulation as Sim  # noqa: E402
import stf_strategien as S  # noqa: E402
import stf_szenario as Z  # noqa: E402
import stf_visualization as V  # noqa: E402
from stf_layout import dunkles_design, kopf_css  # noqa: E402
from stf_presets import (  # noqa: E402
    bounds,
    groesse_gewechselt,
    init_session_state_defaults,
    load_permalink_settings,
    netz_gewechselt,
    passe_netzregler_an,
    randomize_seed,
    sidebar_presets,
    sync_query_params,
)

st.set_page_config(page_title="Streife – Sebastian Hanisch", layout="wide")

KARTE_BLIND, KARTE_INFORMIERT = "blind: Besuch in τ Schritten", "informiert: ungünstigster Zustand"


@st.cache_data(show_spinner=False)
def _netzinfo(key):
    return E.netzinfo(key)


@st.cache_data(show_spinner=False)
def _ansicht(key, strategie, tau, q):
    return E.ansicht(_netzinfo(key), strategie, tau, q)


@st.cache_data(show_spinner=False)
def _weg_simuliert(key, strategie, tau, q, seed):
    s, _ = E.strategie(_netzinfo(key), strategie, tau, q)
    return Sim.plaetze(s, C.ANIMATION_SCHRITTE, seed)


@st.cache_data(show_spinner=False)
def _blind_zeilen(key, tau, q):
    return E.blind_zeilen(_netzinfo(key), tau, q)


@st.cache_data(show_spinner=False)
def _p_kurven(key):
    return E.p_kurven(_netzinfo(key))


@st.cache_data(show_spinner=False)
def _gespeicherte_blind(key):
    return E.gespeicherte_blind(_netzinfo(key))


@st.cache_data(show_spinner=False)
def _gewichtet():
    return E.gewichtet()


@st.cache_data(show_spinner=False)
def _huellen(key):
    return E.huellen(_netzinfo(key))


@st.cache_data(show_spinner=False)
def _kandidaten(key, tau, q):
    return E.kandidaten_zeilen(_netzinfo(key), tau, q)


@st.cache_data(show_spinner=False)
def _zaehlung():
    return E.zaehlung()


@st.cache_data(show_spinner=False)
def _zaehlung_ohne():
    return E.zaehlung_ohne_einsetzen()


@st.cache_data(show_spinner=False)
def _entropie(key, tau):
    return E.entropie_punkte(_netzinfo(key), tau)


@st.cache_data(show_spinner=False)
def _tripel():
    return E.handnetz_tripel()


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in stf_layout.py).
st.html(kopf_css(dunkles_design()))
st.html('<style>[data-testid="stMarkdownContainer"] table { display: block; overflow-x: auto; max-width: 100%; }</style>')   # breite Tabellen scrollen auf dem Telefon
with st.container(key="kopf"):
    st.title("🚨 Zufall oder Rundtour? – Streife als Irrfahrt auf Netzen")
st.markdown(
    """
Ein Wächter geht auf einem Netz von Platz zu Platz, und irgendwo wird eine Weile lang angegriffen. Hilft **Zufall** beim Weg der Streife, oder ist eine feste
**Rundtour** besser? Das hängt daran, was der Angreifer weiß: Ein **blinder** Angreifer wählt Zeitpunkt und Platz ohne Kenntnis der Streife, ein **informierter**
kennt Strategie und Zustand. Die Demo ist ein **Forschungsmodell, kein belegter Feldeinsatz**. Alle Kennzahlen sind Rechnungen ohne Stichproben; nur die
Animation ist ein simulierter Lauf.

Direkt darunter erklärt **💬 In einfachen Worten** die Idee ohne Formeln. Weiter unten: **❓ Kernfragen**, vier **🔬 Experimente**, **🚧 Wo die Annahmen enden** und die Expander **⚠️ Annahmen, Grenzen und bekannte Probleme** und
**📐 Mathematische Formulierung**.
"""
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/zufallsstreife-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Soll ein Wächter eine feste Runde gehen oder den Zufall entscheiden lassen? Das hängt davon ab, was ein Angreifer weiß. Weiß er nichts und sind alle Plätze gleich wahrscheinlich, ist eine Runde, die jeden Platz genau einmal besucht, nicht zu schlagen, wo es sie gibt. Kennt er dagegen die Regel und den Stand des Wächters, wartet er auf den günstigsten Augenblick. Dauert der Angriff weniger Schritte, als die zwei entferntesten Plätze auseinanderliegen, findet er gegen jede Regel mit begrenztem Gedächtnis einen Angriff, den sie nie entdeckt. Fehlt dem Angriff höchstens ein Schritt zur Länge der kürzesten Runde, entdeckt diese jeden. Dazwischen versagt jede solche Regel ohne Zufall, während passender Zufall eine Chance lässt. Mehr Zufall heißt aber nicht von selbst mehr Schutz. Alles ist ein Forschungsmodell.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/zufallsstreife-erklaert.html)
        """
    )
# erklaerseite:einfach:end

with st.expander("So funktioniert Streife: das Angreifermodell", expanded=True):
    st.markdown(
        """
**Forschungsmodell, kein belegter Feldeinsatz.**

1. **Wächter.** Ein Wächter auf einem ungerichteten, zusammenhängenden Netz; je Zeitschritt eine Kante (Zufallsketten dürfen auch stehen bleiben). Keine Fahrzeiten, keine Pausen, kein zweiter Wächter.
2. **Angriff.** An einem Platz v ab einem Zeitpunkt t₀, Dauer τ Schritte. **Entdeckt** ist er, wenn der Wächter zu irgendeinem Zeitpunkt t₀ … t₀ + τ an v ist (er hat also τ Züge). Die Entdeckung ist sicher; keine Fehlalarme, keine Abschreckung, genau ein Angriff.
3. **Blinder Angreifer.** Er kennt den Zustand nicht: t₀ liegt im eingeschwungenen Betrieb (bei Touren zufällige Phase), der Platz wird gleich wahrscheinlich gewählt. Kennzahlen: Wahrscheinlichkeit der Entdeckung und mittlere Schritte bis zum nächsten Besuch (0, wenn der Wächter schon dort ist).
4. **Informierter Angreifer.** Er kennt Strategie **und** Zustand (Platz, bei Gedächtnis auch die Herkunft, bei Touren die Phase), wartet beliebig lange auf den günstigsten Zustand und wählt dann den Platz. Die künftigen Zufallszüge kennt er nicht. Der **Wert** der Strategie ist die kleinste Entdeckungswahrscheinlichkeit, die er so erreichen kann.
5. **Strategie.** Eine Übergangsmatrix über Zustände; Übergänge bis 10⁻⁹ gelten als null (sonst würde der Angreifer auf beliebig seltene Zustände warten). Hat die Matrix mehrere abgeschlossene Klassen, wählt die Streife die für sie beste.
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()
passe_netzregler_an()

netz_jetzt = st.session_state["netz"]
key = C.netz_schluessel(netz_jetzt, st.session_state["a"])

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("🧩 Netz")
    st.selectbox("Netz", C.NETZE, key="netz", format_func=C.NETZ_TEXT.get, on_change=netz_gewechselt,
                 help="Zwei Handnetze zum Nachrechnen, eine Halle als Gitter, zwei Hallen mit zwei Türen und als Kontrast verzweigte Gänge (Baum).")
    st.slider("Hallenseite a (nur Halle)", *bounds("a"), key="a", disabled=netz_jetzt != C.NETZ_HALLE, on_change=groesse_gewechselt,
              help="Die Halle ist ein Gitter a×a mit 9 bis 36 Plätzen. Bei gerader Seite gibt es eine Rundtour ohne Wiederholung, bei ungerader nicht.")
    st.header("⏱️ Angriff")
    st.slider("Angriffsdauer τ (Schritte)", 1, C.UMLAUF_LAENGE[key], key="tau",
              help="So viele Züge hat der Wächter, um den angegriffenen Platz zu erreichen. Der Regler reicht bis zur Länge L des kürzesten Umlaufs.")
    st.header("👣 Strategie zum Ansehen")
    st.selectbox("Strategie", E.strategien_fuer(key), key="strategie", format_func=C.STRATEGIE_TEXT.get,
                 help="Für die Karte und die Animation. Die Experimente vergleichen alle Strategien. Ist die Angriffsdauer nicht vorgerechnet, zeigt die Demo bei einer "
                      "optimierten Klasse die dort beste vorliegende Strategie dieser Klasse und nennt sie über den Kennzahlen.")
    st.slider("Umkehr-Wahrscheinlichkeit q", *bounds("q"), key="q", step=C.Q_SCHRITT,
              help="Umkehr-Tour: Die Streife folgt dem kürzesten Umlauf und wechselt vor jedem Schritt mit Wahrscheinlichkeit q die Richtung. Wirkt auf die Karte (bei dieser Strategie) und auf die Tabellen der Experimente 1 und 3.")
    st.header("🔬 Vorgerechnete Ketten (Experimente 3 und 4)")
    st.select_slider("Angriffsdauer der Ketten", options=C.TAU_VORGERECHNET[key], key="tau_opt",
                     help="Für diese Angriffsdauern wurden Ketten optimiert und gespeichert.")
    st.selectbox("Kandidat (Experiment 3)", C.KANDIDATEN, key="kandidat", format_func=C.STRATEGIE_TEXT.get,
                 help="Welche Kette Experiment 3 als Pfeile zeigt.")
    st.header("🎲 Animation")
    st.number_input("Zufalls-Seed", *bounds("seed"), key="seed", step=1, help="Steuert nur den simulierten Wächterweg der Animation, keine Kennzahl.")
    st.button("🎲 Neuen Zufalls-Seed ziehen", width="stretch", on_click=randomize_seed)

sync_query_params({k: st.session_state[k] for k in ("netz", "a", "tau", "strategie", "q", "tau_opt", "kandidat", "seed")})

einst = E.Settings(netz=netz_jetzt, a=int(st.session_state["a"]), tau=int(st.session_state["tau"]), strategie=st.session_state["strategie"],
                   q=float(st.session_state["q"]), tau_opt=int(st.session_state["tau_opt"]), kandidat=st.session_state["kandidat"],
                   seed=int(st.session_state["seed"]))
tau, q, tau_opt = einst.tau, einst.q, einst.tau_opt
info = _netzinfo(key)
g, n, L, durchm = info.g, info.g.n, info.L, info.D

# --- Ergebnis: eine Strategie auf der Karte --------------------------------------------------------------------------------------------------------

st.markdown("## 🎯 Die Streife auf der Karte")
st.caption(f"{Z.anzeigename(key)}: {n} Plätze, {len(g.kanten)} Verbindungen, Durchmesser {durchm}, kürzester Umlauf L = {L} Schritte. "
           f"Angezeigt: {C.STRATEGIE_TEXT[einst.strategie]}" + (f", q = {E.de(q)}" if einst.strategie == C.STRATEGIE_UMKEHR else "") + f", τ = {tau}.")
an = _ansicht(key, einst.strategie, tau, q)
if an.fehler:
    st.error("Die angezeigte Strategie verletzt eine Regel: " + "; ".join(an.fehler))
if an.herkunft:
    st.caption(an.herkunft)
schlechtester_ort = int(an.s.ort[an.informiert.zustand])
wo = f"Angriff auf Platz {g.knoten[an.informiert.platz]} im Zustand „{an.s.namen[an.informiert.zustand]}“"
m1, m2, m3 = st.columns(3)
m1.metric("Wert (informiert)", E.zahl(an.informiert.wert), help="Kleinste Entdeckungswahrscheinlichkeit, die ein informierter Angreifer erzwingen kann.")
m2.metric("Blind: P(entdeckt)", E.zahl(an.blind.p), help="Zufälliger Zeitpunkt, gleich wahrscheinlicher Platz.")
m3.metric("Blind: Schritte bis zum Besuch", E.schritte(an.blind.zeit), help="Mittel über Zeitpunkt und Platz; 0, wenn der Wächter schon dort ist.")
art, text = E.verdict_ansicht(an.informiert.wert, an.blind.p, an.blind.zeit, tau, wo)
getattr(st, art)(text)

karte_art = st.radio("Karte zeigt je Platz die Entdeckungswahrscheinlichkeit", (KARTE_BLIND, KARTE_INFORMIERT), key="karte_art", horizontal=True)
if karte_art == KARTE_BLIND:
    st.plotly_chart(V.karte_erfassung(g, an.blind.p_je_platz, "P(Besuch), blind"), width="stretch", key="hauptkarte")
    st.caption("Je Platz: Wahrscheinlichkeit, dass der Wächter ab einem zufälligen Zeitpunkt innerhalb von τ Schritten dort ist (oder schon dort steht).")
else:
    st.plotly_chart(V.karte_erfassung(g, an.informiert.je_platz, "P(Besuch), ungünstigster Zustand", marken={schlechtester_ort: ("W", V.FARBE_WAECHTER), an.informiert.platz: ("A", "#4c78a8")}),
                    width="stretch", key="hauptkarte")
    st.caption("Je Platz: die kleinste Wahrscheinlichkeit eines Besuchs in τ Schritten über alle Zustände, in denen der Wächter woanders ist. W: Wächter, A: angegriffener Platz im ungünstigsten Fall.")

st.markdown("**Wächterweg abspielen** (ein simulierter Lauf, nur zur Anschauung)")
st.plotly_chart(V.animation(g, _weg_simuliert(key, einst.strategie, tau, q, einst.seed)), width="stretch", key="animation")
st.caption(f"{C.ANIMATION_SCHRITTE} Schritte mit Zufalls-Seed {einst.seed}. Roter Ring: Wächter; grün: schon besuchte Plätze.")

# --- Kernfragen ---------------------------------------------------------------------------------------------------------------------------------------

st.markdown("---")
st.markdown("## ❓ Kernfragen")
st.markdown("**1. Was weiß der Angreifer?**")
st.markdown("Beim blinden Angreifer zählt der Durchschnitt über Zeitpunkt und Platz. Beim informierten zählt nur der ungünstigste Zustand: Er wartet, bis die Streife "
            "so steht, dass ein Platz möglichst schlecht geschützt ist. Dieselbe Strategie kann gegen den einen sehr gut und gegen den anderen wertlos sein.")
st.markdown("**2. Ab welcher Angriffsdauer ist die Rundtour perfekt?**")
st.markdown(f"Ab τ = L − 1 = {L - 1} entdeckt der kürzeste Umlauf auf diesem Netz jeden Angriff sicher, auch den des informierten Angreifers. Darunter hat er gegen "
            f"diesen den Wert 0, wie jede Strategie ohne Zufall. Gegen den blinden Angreifer entdeckt er bei τ = {tau} mit Wahrscheinlichkeit "
            f"{E.zahl(_p_kurven(key)[C.STRATEGIE_TOUR][tau])}.")
st.markdown("**3. Wann hilft Zufall überhaupt gegen den informierten Angreifer?**")
lage = {"unter": f"Ihr τ = {tau} liegt darunter: Jede Strategie hat den Wert 0.",
        "fenster": f"Ihr τ = {tau} liegt im Fenster.",
        "ueber": f"Ihr τ = {tau} liegt darüber: Die Rundtour ist ohne Zufall perfekt."}[E.zone(tau, durchm, L)]
st.markdown(f"Nur im Fenster Durchmesser ≤ τ ≤ L − 2, hier {durchm} ≤ τ ≤ {L - 2}. {lage} Die Grenzen sind Sätze (Begründung im Expander 📐).")

st.markdown("---")

# --- Experiment 1: blinder Angreifer ----------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 1: Der blinde Angreifer")
st.caption("Zeitpunkt aus dem eingeschwungenen Betrieb, Platz gleich wahrscheinlich und unabhängig vom Weg des Wächters.")
zeilen = _blind_zeilen(key, tau, q)
umlauf_zeile = zeilen[0]
st.dataframe(
    [{"Strategie": C.STRATEGIE_TEXT[z["name"]] + (f" (q = {E.de(q)})" if z["name"] == C.STRATEGIE_UMKEHR else ""),
      "mittlere Schritte": E.schritte(z["zeit"]), "mal so viel wie der Umlauf": E.de(z["zeit"] / umlauf_zeile["zeit"], 2), f"P(entdeckt), τ = {tau}": E.de(z["p"], 4)}
     for z in zeilen],
    hide_index=True, width="stretch",
)
b1, b2 = st.columns(2)
b1.metric("Schranke mittlere Schritte (n − 1)/2", E.de(E.schranke_zeit(n)), help="Keine Strategie ist bei gleich wahrscheinlichen Zielplätzen schneller (Satz 1).")
b2.metric(f"Schranke P(entdeckt), τ = {tau}", E.zahl(E.schranke_p(n, tau)), help="(τ + 1)/n: τ + 1 Zeitpunkte sehen höchstens τ + 1 Plätze (Satz 1).")
kurven = _p_kurven(key)
rundenweg_p = kurven[C.STRATEGIE_RUNDENWEG][tau] if C.STRATEGIE_RUNDENWEG in kurven else None
irrfahrt_zeile = next(z for z in zeilen if z["name"] == C.STRATEGIE_IRRFAHRT)
p_max_alle = None if rundenweg_p is None else D.netze_daten()[key]["p_max_je_tau"][tau]
art, text = E.verdict_blind(info.wiederholung, n, umlauf_zeile["zeit"], irrfahrt_zeile["zeit"], tau, kurven[C.STRATEGIE_TOUR][tau], rundenweg_p, p_max_alle)
getattr(st, art)(text)
st.plotly_chart(V.p_kurven_figur(kurven, tau), width="stretch", key="p_kurven")
if C.STRATEGIE_RUNDENWEG in kurven:
    besser = E.rundenweg_besser(kurven)
    rundenweg_zeit = next(z for z in zeilen if z["name"] == C.STRATEGIE_RUNDENWEG)["zeit"]
    vor_allen = E.rundenweg_vor_allen(key, kurven)
    st.markdown(f"**Rundenweg:** {C.RUNDEN} Runden auf einem Kreis durch alle Plätze außer einer Ecke, dann einmal ein Abstecher dorthin und zurück, bei zufälliger "
                f"Phase. {E.satz_rundenweg(besser, L, 'der gespeicherte kürzeste Umlauf')} Gegen jeden der {D.netze_daten()[key]['gefunden']} kürzesten Umläufe "
                f"(Aufzählung vollständig): {E.satz_rundenweg(vor_allen, L, 'jeder von ihnen')} Bei der mittleren Zeit braucht er {E.de(rundenweg_zeit, 2)} Schritte, "
                f"der gespeicherte kürzeste Umlauf {E.de(umlauf_zeile['zeit'], 2)}.")
if info.wiederholung:
    st.markdown("**Besuchslücken** (nur die Plätze, die der Umlauf mehrfach besucht; die übrigen haben eine Lücke von L):")
    st.dataframe([{"Platz": z["platz"], "Lücken (Schritte)": ", ".join(str(x) for x in z["luecken"]), "mittlere Wartezeit dort": E.de(z["zeit"], 3)}
                  for z in E.luecken_zeilen(info)], hide_index=True, width="content")
    st.caption(f"Lückenformel für periodische Wege: Je Platz ist die mittlere Wartezeit die Summe von g·(g−1)/2 über seine Lücken g, geteilt durch die Periode L = {L}. "
               "Darum ist die blinde Zeit eines Umlaufs mit Wiederholung nicht (L − 1)/2.")
    daten_netz = D.netze_daten()[key]
    if daten_netz["blind_werte"] > 1:
        st.caption(f"Auf diesem Netz gibt es kürzeste Umläufe mit verschiedenen blinden Zeiten: Die Aufzählung aller geschlossenen Wege der Länge {L} ab einer Ecke "
                   f"ergibt {E.de(daten_netz['blind_min'], 2)} bis {E.de(daten_netz['blind_max'], 2)} Schritte. Gespeichert ist ein blind schnellster.")
with st.spinner("Rechne die blinden Zeiten der gespeicherten Ketten …"):
    gb = _gespeicherte_blind(key)
vergleich = ("keine im Mittel schneller als der kürzeste Umlauf" if gb["schneller"] == 0
             else f"{gb['schneller']} im Mittel schneller als der kürzeste Umlauf")
st.markdown(f"**Gespeicherte optimierte Ketten mit Zufall auf diesem Netz** (gegen den informierten Angreifer optimiert, nicht gegen den blinden): Von {gb['anzahl']} ist {vergleich} "
            f"({E.de(gb['umlauf'], 2)} Schritte; die schnellste Kette braucht {E.de(gb['beste_zeit'], 2)}).")
if not info.wiederholung:
    st.caption("Das ist auf diesem Netz kein Befund, sondern folgt aus Satz 1.")

with st.expander("Gewichtete Plätze: Häufigkeiten treffen heißt nicht schnell entdecken"):
    gw = _gewichtet()
    st.markdown(f"Ein eigenes Netz für diesen Kasten: Gitter 4×5, drei Plätze mit Gewicht {E.GEWICHT}, alle übrigen mit Gewicht 1. Der blinde Angreifer wählt den Platz "
                "nach diesen Gewichten.")
    st.dataframe([{"Strategie": z["name"], "mittlere Schritte (gewichtet)": E.de(z["zeit"], 2), "Abstand Besuchsanteile zu den Gewichten (TV)": E.de(z["abstand"], 3)}
                  for z in gw["zeilen"]], hide_index=True, width="stretch")
    st.markdown(f"Für jede eingeschwungene Strategie mit endlichem Gedächtnis ist die gewichtete mittlere Zeit mindestens **{E.de(gw['schranke'], 2)}** (Schranke "
                "((Σ √w)² − 1)/2, w als Anteile; erreicht würde sie nur mit Besuchsanteilen proportional zu √w). Metropolis-Hastings trifft die Gewichte "
                f"genau und ist trotzdem das langsamste der drei Verfahren. Der Umlauf ist hier nicht optimal: Ein längerer geschlossener Weg "
                f"({len(E.GEWICHT_LANGER_WEG)} Schritte), der jeden der drei schweren Plätze zweimal je Periode besucht, braucht gewichtet "
                f"{E.de(gw['langer_weg_zeit'], 3)} statt {E.de(gw['zeilen'][0]['zeit'], 3)} Schritte. Welche Strategie die beste ist, bestimmt die Demo nicht.")

st.markdown("---")

# --- Experiment 2: informierter Angreifer --------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 2: Der informierte Angreifer und das Fenster")
hamilton = not info.wiederholung
st.caption("Wert je Angriffsdauer. Linien der optimierten Klassen: an jedem τ das Beste aus den gespeicherten Ketten dieses Netzes (jede ist an jedem τ eine gültige "
           "Strategie) und aus allem, was die Klasse enthält. Platzabhängige Umkehr enthält den Umlauf und die Umkehr-Tour; gedächtnislos enthält Irrfahrt"
           + (", Metropolis-Hastings und den Umlauf" if hamilton else " und Metropolis-Hastings")
           + "; ein Schritt enthält den Umlauf und alle gedächtnislosen Ketten"
           + (", hier auch beide Umkehr-Touren" if hamilton else "")
           + ". Punkte: die Angriffsdauern, für die optimiert wurde. Alles sind gefundene Strategien, nicht das Optimum.")
with st.spinner("Rechne die Wertkurven (einige Sekunden) …"):
    h = _huellen(key)
st.plotly_chart(V.fenster_figur(h, durchm, L, tau, C.TAU_VORGERECHNET[key]), width="stretch", key="fenster")
beste_wert, beste_name = E.beste_gefundene(h, tau)
art, text = E.verdict_fenster(tau, durchm, L, beste_wert, beste_name)
getattr(st, art)(text)
st.dataframe(
    [{"Strategie": C.STRATEGIE_KURZ[name] + (f" (bestes q = {E.de(h['umkehr_q'][tau])})" if name == C.STRATEGIE_UMKEHR else ""), f"Wert bei τ = {tau}": E.zahl(float(h[name][tau]))}
     for name in (C.STRATEGIE_TOUR, C.STRATEGIE_IRRFAHRT, C.STRATEGIE_MH, C.STRATEGIE_UMKEHR) + C.OPTIMIERTE]
    + [{"Strategie": "obere Schranke τ/(n − 1), höchstens 1", f"Wert bei τ = {tau}": E.zahl(float(h["schranke"][tau]))}],
    hide_index=True, width="content",
)
st.markdown(f"**Wo greift der informierte Angreifer an?** Für die angesehene Strategie ({C.STRATEGIE_KURZ[einst.strategie]}): {wo}; Wert {E.zahl(an.informiert.wert)}.")
st.plotly_chart(V.karte_erfassung(g, an.informiert.je_platz, "P(Besuch), ungünstigster Zustand", marken={schlechtester_ort: ("W", V.FARBE_WAECHTER), an.informiert.platz: ("A", "#4c78a8")}),
                width="stretch", key="karte_informiert")
st.caption("W: Wächter, A: angegriffener Platz. Bei mehreren gleich guten Möglichkeiten zeigt die Demo den Zustand und dann den Platz mit der kleinsten Nummer.")

st.markdown("---")

# --- Experiment 3: Gedächtnis ----------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 3: Zufall mit oder ohne Gedächtnis")
st.markdown(
    """
* **Umkehr-Tour:** Die Streife folgt einem kürzesten Umlauf und wechselt mit Wahrscheinlichkeit q die Richtung; ein gemeinsames q oder **platzabhängig** (eigenes q je Stelle des Umlaufs und Richtung, optimiert).
* **Gedächtnislos:** Die Wahrscheinlichkeiten hängen nur vom aktuellen Platz ab; Stehenbleiben ist erlaubt.
* **Ein Schritt Gedächtnis:** Sie hängen vom aktuellen Platz **und** vom Platz davor ab. Jeder kürzeste Umlauf ist eine solche Kette ohne Zufall (Hilfssatz im Expander 📐).

Die letzten drei sind offline optimiert und gespeichert; die Suche ist nicht konvex, gezeigt wird die **beste gefundene** Kette.
"""
)
kand = _kandidaten(key, tau_opt, q)
st.markdown(f"**Alle Kandidaten bei τ = {tau_opt}** ({Z.anzeigename(key)}):")
st.dataframe(
    [{"Strategie": z["text"], "Wert (informiert)": E.zahl(z["wert"]), "blind: Schritte": E.schritte(z["zeit"]), "blind: P(entdeckt)": E.de(z["p"], 3),
      "Entropie (Bit je Schritt)": E.de(z["entropie"], 2)} for z in kand],
    hide_index=True, width="stretch",
)
with st.spinner("Zähle alle Fensterzellen …"):
    zae = _zaehlung()
art, text = E.verdict_gedaechtnis(zae, key, tau_opt, durchm, L, E.zellenwerte(key, tau_opt))
getattr(st, art)(text)
st.caption("**Wie viel davon folgt aus der Bauweise?** Die Kette mit einem Schritt enthält alle gedächtnislosen Ketten"
           + (" und, auf diesem Netz ohne doppelt besuchten Platz, beide Umkehr-Touren: Ihr Optimum kann dort nicht schlechter sein."
              if hamilton else "; die Umkehr-Touren sind auf diesem Netz mit doppelt besuchten Plätzen nicht allgemein darin enthalten, gegen sie ist "
                               "„dahinter“ hier nicht durch die Bauweise ausgeschlossen.")
           + " Von jeder enthaltenen Klasse ist die beste hier vorliegende Strategie eingesetzt: in die gespeicherten Ketten bei den vorgerechneten Angriffsdauern, "
             "in die Kurven und die Karte bei jeder dort gezeigten Angriffsdauer. „Dahinter“ kann der eine Schritt deshalb gegen eine enthaltene Klasse nicht "
             "liegen. Gemessen ist, wie groß der Abstand zwischen den gefundenen Ketten ist, und der hängt am Suchaufwand. " + E.satz_ohne_einsetzen(_zaehlung_ohne()))

st.markdown(f"**Die Kette als Pfeile:** {C.STRATEGIE_TEXT[einst.kandidat]}, τ = {tau_opt}.")
kette, _ = E.strategie(info, einst.kandidat, tau_opt, q)
zustand = st.selectbox("Zustand ansehen", range(kette.zustaende), format_func=lambda i: kette.namen[i], key=f"zustand_{key}_{tau_opt}_{einst.kandidat}",
                       help="Zeigt, wohin die Kette aus diesem Zustand mit welcher Wahrscheinlichkeit geht.")
nachfolger = {}
for j in range(kette.zustaende):
    if kette.P[zustand, j] > 0:
        nachfolger[int(kette.ort[j])] = nachfolger.get(int(kette.ort[j]), 0.0) + float(kette.P[zustand, j])
davor = None
if einst.kandidat == C.STRATEGIE_EINS:
    paare = S.kanten_zustaende(g, True)
    davor = paare[D.zelle(key, tau_opt)["klassen"]["eins"]["klasse"][zustand]][0]
st.plotly_chart(V.pfeile_figur(g, int(kette.ort[zustand]), sorted(nachfolger.items()), davor=davor), width="stretch", key="pfeile")
st.caption("Orange Pfeile: nächster Schritt mit Wahrscheinlichkeit (auf zwei Stellen). „bleibt“: Der Wächter steht einen Schritt lang. Bei den Umkehr-Touren "
           "führen die Pfeile zu den Plätzen davor und danach im Umlauf: Es sind zwei, oder nur einer, wenn beide derselbe Platz sind oder die Kette in diesem "
           "Zustand mit q = 0 oder q = 1 umkehrt. Hat eine optimierte Klasse bei dieser Angriffsdauer den Wert 0 oder 1, kann die gespeicherte "
           "Kette der Umlauf ohne Zufall selbst sein (ein Pfeil mit 1,00).")

st.markdown("**Wie sehr hängt das Ergebnis an der Suche?** Ein Punkt je Zufallsstart; Kreuze: Warmstarts und eingesetzte Kandidaten; roter Strich: bester gespeicherter Wert.")
startdaten = {k: E.starts(key, tau_opt, k) for k in C.OPTIMIERTE}
st.plotly_chart(V.starts_figur(startdaten), width="stretch", key="starts")
st.dataframe(
    [{"Klasse": C.STRATEGIE_KURZ[k], "beste Zufallsstarts nach …": " / ".join(f"{m}: {E.de(w, 3)}" for m, w in d["praefix"]), "bester gespeicherter Wert": E.zahl(d["wert"])}
     for k, d in startdaten.items()],
    hide_index=True, width="stretch",
)
ohne_p, zellen_p, treffer_p, gesamt_p = E.umlauf_aus_zufall(C.STRATEGIE_PLATZ)
ohne_e, zellen_e, treffer_e, gesamt_e = E.umlauf_aus_zufall(C.STRATEGIE_EINS)
st.caption(f"Beste Zufallsstarts nach …: der beste Wert unter den ersten so vielen Zufallsstarts (ohne Warmstarts). Aus Zufallsstarts fand der Optimierer den "
           f"Umlauf nicht in jedem Lauf. Bei τ = L − 1, wo die Klasse den Umlauf mit Wert 1 enthält, erreichten einen Wert ab 0,999: gedächtnislos {treffer_p} von "
           f"{gesamt_p} Zufallsstarts ({zellen_p} Netze mit Rundtour ohne Wiederholung), mit einem Schritt Gedächtnis {treffer_e} von {gesamt_e} ({zellen_e} Netze).")

with st.expander("Alle gemessenen Fensterzellen"):
    zeilen_f = []
    for k_, t_ in E.fensterzellen():
        w = E.zellenwerte(k_, t_)
        urteil, abstand = E.ordnung_der_zelle(w)
        zeilen_f.append({"Netz": Z.anzeigename(k_), "τ": t_, "Umkehr (bestes q)": E.de(w["umkehr"], 3), "platzabhängig": E.de(w["phase"], 3),
                         "gedächtnislos": E.de(w["platz"], 3), "ein Schritt": E.de(w["eins"], 3), "ein Schritt minus bester anderer": E.de(abstand, 3),
                         "Urteil": E.URTEIL_TEXT[urteil]})
    st.dataframe(zeilen_f, hide_index=True, width="stretch")
    st.markdown(f"„Vorn“: um mehr als 0,01 vor dem besten der drei anderen; „knapp oder gleichauf“: höchstens 0,01 davor und höchstens 0,001 dahinter. Einfache "
                f"Irrfahrt und Metropolis-Hastings erreichten in diesen {zae['gesamt']} Zellen höchstens das {E.de(zae['zufall_anteil_max'], 3)}-Fache des Werts der "
                "Kette mit einem Schritt.")

st.markdown("---")

# --- Experiment 4: Entropie -------------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 4: Zufälligkeit ist kein Schutzmaß")
st.caption(f"Entropie der Zustandsfolge in Bit je Schritt gegen den Schutz, τ = {tau_opt}. Bei Zuständen mit Richtung oder Herkunft ist das nicht ohne Weiteres die "
           "Entropie der Platzfolge: Zwei Zustände können zum selben Platz führen.")
punkte = _entropie(key, tau_opt)
art, text = E.verdict_entropie(punkte)
getattr(st, art)(text)
f1, f2 = st.columns(2)
f1.plotly_chart(V.entropie_figur(punkte, "wert", "Wert"), width="stretch", key="entropie_wert")
f2.plotly_chart(V.entropie_figur(punkte, "zeit", "blinde Schritte", log=True), width="stretch", key="entropie_zeit")
st.caption("Links der Wert gegen den informierten Angreifer, rechts die blinde mittlere Zeit in Schritten (Achse logarithmisch; Ketten, die einen Platz nie besuchen, fehlen rechts).")
st.markdown("**Drei Ketten auf dem Handnetz mit zwei Türen, τ = 3, zum Nachrechnen:**")
st.dataframe([{"Kette": z["text"], "Entropie (Bit)": E.de(z["entropie"], 3), "Wert": E.de(z["wert"], 4), "blind: Schritte": E.de(z["zeit"], 2)} for z in _tripel()],
             hide_index=True, width="stretch")
st.caption("An diesen drei Ketten ordnet die Entropie genau verkehrt: mehr Entropie, kleinerer Wert (2/27, 1/9, 1/4).")

st.markdown("---")

# --- Grenzen -------------------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.warning("**Eine Streife wird durch Zufall nicht automatisch besser.** Gegen den blinden Angreifer mit gleich wahrscheinlichen Plätzen ist auf Netzen mit Rundtour "
           "ohne Wiederholung nichts schneller als diese Tour (Satz), und die einfache Irrfahrt braucht auf den acht Netzen ein Mehrfaches der Zeit des Umlaufs. Gegen den "
           f"informierten Angreifer erreichten einfache Irrfahrt und Metropolis-Hastings in den {zae['gesamt']} gemessenen Fensterzellen höchstens das "
           f"{E.de(zae['zufall_anteil_max'], 3)}-Fache des Werts der besten gefundenen Kette mit einem Schritt Gedächtnis, und ab τ = L − 1 ist die Rundtour ohne "
           "Zufall perfekt.")
st.markdown(
    """
**Woher diese Demo kommt.** In der Demo „Trefferzeit“ sind die Übergänge vorgegeben: Von jedem Knoten geht es mit gleicher Wahrscheinlichkeit zu jedem Nachbarn.
Diese Demo wählt den Weg der Streife selbst (andere Kette, Kette mit einem Schritt Gedächtnis oder Rundtour) und misst in einem Forschungsmodell, wie gut sie einen
Angriff entdeckt.

| Grenze dieser Demo | Was das bedeutet |
|---|---|
| **Ein Wächter, ein Angriff, sichere Entdeckung** | Mehrere Wächter, wiederholte Angriffe, Fehlalarme, Abschreckung und Fahrzeiten sind nicht modelliert. |
| **Der Angreifer kennt alles oder nichts** | Ein Angreifer, der nur den aktuellen Platz sieht, ist gegen Strategien mit Richtung, Herkunft oder Phase im Zustand nicht gemessen. Bei gedächtnislosen Ketten und beim Umlauf ohne Wiederholung ist sein Wert der des informierten. |
| **Alle Angriffsorte sind gleich viel wert** | Gewichtete Plätze stehen nur im Kasten von Experiment 1; die Sätze der Seite zum blinden Angreifer gelten für gleich wahrscheinliche Plätze. |
| **Beste gefundene, nicht beste** | Zwischen den gefundenen Ketten und der Schranke τ/(n − 1) bleibt eine Lücke. Mehr Gedächtnis und Mischungen ganzer Touren sind nicht systematisch gemessen. Mehr Gedächtnis enthält alle Ketten mit einem Schritt und kann im Optimum nicht schlechter sein; ob es oder Mischungen auf diesen Netzen mehr erreichen, ist nicht gemessen. |
| **Kleine Netze** | Gemessen sind acht Netze mit 6 bis 36 Plätzen. Für größere Netze sagt die Demo nichts. |
"""
)
st.markdown(
    """
**Nachbarn im Portfolio** (jeweils eine eigene Demo):
* **„Trefferzeit“** erklärt die Zeit bis zu einem Ziel und die Identität, dass die Zeit zu einem stationär gezogenen Ziel von jedem Start gleich ist; hier zählt die längste Lücke je Platz.
* **„Überdeckungszeit“** fragt, wie lange es dauert, bis alle Plätze einmal besucht sind. Das ist eine andere Frage als die nach der längsten Lücke.
* **„Metropolis im kleinen Raum“** erklärt Metropolis-Hastings; hier ist es nur ein Gegner mit gleichverteiltem Ziel.
* **„Eine Kette mit gewünschtem Gleichgewicht“** baut viele Ketten mit derselben Verteilung π. Auf Netzen mit Rundtour ohne Wiederholung besuchen Rundtour und Metropolis-Hastings jeden Platz gleich oft: **gleiche Verteilung, völlig verschiedener Schutz.**
* **Mischzeit** (wie schnell der Start vergessen wird) ist hier nicht Thema, siehe die Demo „Mischzeit exakt“.
* **„Stackelberg“:** Der informierte Angreifer ist ein Nachzügler im Sinne eines Stackelberg-Spiels, der auf die festgelegte Strategie reagiert. Sicherheitsspiele mit ihren Lösern rechnet diese Demo nicht.
* Der kürzeste Umlauf ist eine Rundreise auf der Wegdistanz; Verfahren für große Rundreisen zeigt zum Beispiel die Demo „Lin-Kernighan“.
"""
)

st.markdown("---")

with st.expander("⚠️ Annahmen, Grenzen und bekannte Probleme"):
    st.markdown(
        """
**Annahmen.**
- Forschungsmodell, kein belegter Feldeinsatz. Ein Wächter, ein Angriff, sichere Entdeckung, eine Kante je Schritt auf einem ungerichteten, zusammenhängenden Netz.
- Der blinde Angreifer wählt den Platz gleich wahrscheinlich und den Zeitpunkt unabhängig von der Streife; der informierte kennt Strategie und Zustand, nicht die künftigen Zufallszüge.
- Übergänge bis 10⁻⁹ gelten als null; die Streife wählt ihre abgeschlossene Klasse.

**Grenzen.**
- Die Zahlen gelten für die gezeigten Netze. Die vier Sätze gelten mit den genannten Voraussetzungen auf jedem solchen Netz.
- „Beste gefundene“ Ketten: lokale Suche mit festen Zufalls-Seeds; wie groß der Abstand zwischen den Klassen ist, hängt am Suchaufwand.
- Die Umkehr-Tour und die platzabhängige Umkehr laufen auf dem einen gespeicherten kürzesten Umlauf; andere kürzeste Umläufe sind für die optimierten Ketten nicht durchprobiert.
- Auf Netzen mit doppelt besuchten Plätzen ist ein kürzester Umlauf bei der blinden mittleren Zeit nicht immer das Beste: Auf dem vollständigen Netz mit 16 Plätzen und je einem Blatt an 6 davon gibt es einen längeren geschlossenen Weg, der weniger Schritte braucht. Für die Netze dieser Demo entscheidet sie das nicht.
- Nicht alle Sätze der Seite sind in einem Lehrbuch nachgeschlagen (Einzelheiten im Expander 📐). Die Demo behauptet nicht, dass einer der Sätze neu ist.

**Bekannte Probleme und Unsicherheiten.**
- Die Optimierung ist plattformabhängig; deshalb sind die Ketten gespeichert, und die App rechnet nur ihre Werte neu.
- Die Animation ist ein einzelner simulierter Lauf; keine Kennzahl stammt aus ihr.
- Beim ersten Aufruf eines großen Netzes dauern die Wertkurven einige Sekunden.
        """
    )

# --- Formeln ------------------------------------------------------------------------------------------------------------------------------------------

with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/zufallsstreife-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind ein ungerichtetes, zusammenhängendes Netz mit $n \ge 2$ Plätzen, die Angriffsdauer $\tau$ und eine Strategie. Gesucht ist, wie wahrscheinlich ein Angriff entdeckt wird.

| Symbol | Bedeutung |
|---|---|
| $n$, $\tau$ | Zahl der Plätze, Angriffsdauer in Schritten |
| $s$, $P$ | Zustand der Streife, Übergangsmatrix über die Zustände |
| $o(s)$ | Platz des Wächters im Zustand $s$ |
| $K$ | abgeschlossene Klasse von Zuständen, die die Streife wählt |
| $\sigma_v$ | erster Zeitpunkt $\ge 0$ ab Angriffsbeginn, zu dem der Wächter an $v$ ist ($\infty$: nie) |
| $F_t(s,v)$ | Wahrscheinlichkeit, $v$ in den Schritten $1, \dots, t$ zu besuchen, ab Zustand $s$ |
| $G_t(s,v)$ | wie $F_t(s,v)$, aber $1$, wenn der Wächter schon an $v$ ist |
| $\mu$, $p$ | stationäre Verteilung der Klasse, Entdeckungswahrscheinlichkeit beim blinden Angreifer |
| $V(\tau)$ | Wert der Strategie gegen den informierten Angreifer |
| $E[\cdot]$, $w_v$ | Erwartungswert; Gewicht des Platzes $v$ bei gewichteten Plätzen (Summe 1) |
| $D$, $L$ | Durchmesser des Netzes, Länge eines kürzesten geschlossenen Weges durch alle Plätze |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/zufallsstreife-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown(
        r"""
**Erstbesuche.** Mit $F_0 = 0$ und dem Nachfolger $s'$ gilt, wobei die Klammer 1 ist, wenn $s'$ schon an $v$ ist:

$$
F_t(s,v) = \sum_{s'} P_{ss'} \, G_{t-1}(s',v)
$$

$$
G_{t}(s,v) = \begin{cases} 1 & o(s) = v \\ F_t(s,v) & \text{sonst} \end{cases}
$$

**Wert gegen den informierten Angreifer:**

$$
V(\tau) = \min_{s \in K,\; v \ne o(s)} F_\tau(s,v)
$$

Zulässige Strategien: $P_{ss'} \ge 0$, Zeilensumme 1, Übergänge nur entlang einer Kante oder als Stehenbleiben.

**Blinder Angreifer.** Mit der stationären Verteilung $\mu$ der Klasse und gleich wahrscheinlichem Platz:

$$
p = \frac1n \sum_{v} \sum_{s} \mu_s \, G_\tau(s,v)
$$

Die mittlere Zeit ist das Mittel über $\mu$ und $v$ der erwarteten Schritte bis zum nächsten Besuch (ein Gleichungssystem je Platz).

**Satz 1 (blind).** Ist der Zielplatz gleich wahrscheinlich und unabhängig vom Weg des Wächters gewählt, so gilt für **jede** Strategie (mit oder ohne Zufall,
mit beliebigem Gedächtnis, auch ohne eingeschwungenen Betrieb):

$$
\frac1n \sum_v E[\sigma_v] \ge \frac{n-1}{2}
$$

$$
p \le \frac{\tau+1}{n}
$$

*Beweis.* Zu jedem Zeitpunkt ist der Wächter an genau einem Platz, also sind die endlichen $\sigma_v$ paarweise verschieden. Der Größe nach sortiert sind sie
mindestens $0, 1, \dots, n-1$; ihr Mittel ist auf jedem einzelnen Weg mindestens $(n-1)/2$. Und höchstens $\tau+1$ Plätze haben $\sigma_v \le \tau$. Nun den
Erwartungswert bilden. Eine Rundtour ohne Wiederholung mit zufälliger Phase erreicht beide Schranken (für $p$: bei $\tau \le n-1$).

Verwandt ist die Schranke Kemeny-Konstante $\ge (n-1)/2$. Dort wird das Ziel nach der stationären Verteilung der Kette gewählt; dieselbe Aussage ist das nur, wenn
diese gleichverteilt ist.

**Gewichtete Plätze** (nur Kasten): Für eine eingeschwungene Strategie mit endlichem Gedächtnis und Besuchsanteilen $f_v > 0$ ist die mittlere Wartezeit auf $v$
mindestens $(1/f_v - 1)/2$ (Rückkehrzeit im Mittel $1/f_v$, dazu die Ungleichung von Jensen). Mit Cauchy-Schwarz und $\sum_v f_v = 1$ folgt für Gewichte $w_v$
mit Summe 1:

$$
\sum_v w_v E[\sigma_v] \ge \frac{\left(\sum_v \sqrt{w_v}\right)^2 - 1}{2}
$$

Wird ein Platz mit positivem Gewicht nie besucht, ist die linke Seite unendlich.

**Satz 2 (informiert, Schranke).** Für jede Strategie und $\tau \le n-1$ gilt:

$$
V(\tau) \le \frac{\tau}{n-1}
$$

*Beweis.* Aus jedem Zustand betritt der Wächter in $\tau$ Schritten höchstens $\tau$ andere Plätze. Die Summe der $F_\tau(s,v)$ über die $n-1$ anderen Plätze
ist daher höchstens $\tau$, und die kleinste Zahl liegt höchstens beim Mittel.

**Satz 3 (Fenster unten).** Für Strategien mit endlichem Gedächtnis gilt $V(\tau) = 0$, wenn $\tau < D$.
*Beweis.* Seien $a$, $b$ zwei Plätze mit Abstand $D$. Kommt die Klasse an $a$ vor, wartet der Angreifer auf einen solchen Zustand und greift $b$ an: In $\tau$
Schritten kommt der Wächter nicht so weit. Kommt sie nie an $a$ vor, greift er $a$ an.

**Satz 4 (Fenster oben).** „Ohne Zufall“ heißt: deterministisch mit endlichem Gedächtnis. In der Klasse ist das ein periodischer Weg, der Zustand ist die Phase.
Dann ist $V(\tau) \in \{0, 1\}$, und $V(\tau) = 1$ genau dann, wenn jede Lücke zwischen zwei Besuchen desselben Platzes höchstens $\tau+1$ ist. Die größte
Lücke ist mindestens $L$. Folge: Ein kürzester Umlauf hat den Wert 1 genau ab $\tau = L-1$, und darunter hat jede Strategie ohne Zufall den Wert 0.

*Beweis.* Sind alle Lücken höchstens $\tau+1$, liegt in jeder Phase der nächste Besuch jedes anderen Platzes höchstens $\tau$ Schritte entfernt. Ist eine Lücke
mindestens $\tau+2$ (oder ein Platz nie besucht), greift der Angreifer diesen Platz einen Schritt nach seinem Besuch an. Größte Lücke: Unter allen Zeitfenstern
$[a,b]$, die alle Plätze enthalten, sei eines am kürzesten. Dann kommt der Platz an Stelle $a$ darin nur einmal vor (sonst wäre $[a+1,b]$ kürzer). Sein nächster
Besuch $a'$ liegt also hinter $b$, und der Weg von $a$ bis $a'$ ist geschlossen und enthält alle Plätze: $a' - a \ge L$.

**Hilfssatz.** Ein kürzester geschlossener Weg durch alle Plätze eines ungerichteten Netzes benutzt keine gerichtete Kante zweimal.
*Beweis.* Käme $a \to b$ zweimal vor, hätte der Weg die Form „$a \to b$, $W_1$, $a \to b$, $W_2$“ mit Teilwegen $W_1$, $W_2$ von $b$ nach $a$. Dann ist
„$W_1$, dann $W_2$ rückwärts“ geschlossen, enthält alle Plätze und ist um 2 kürzer. Folge: Jeder kürzeste Umlauf ist eine Kette mit einem Schritt Gedächtnis
ohne Zufall.

**Quellen.** Nicht alle Sätze sind in einem Lehrbuch nachgeschlagen: Lehrbuchstellen gibt es hier nur für Bausteine von Satz 1 und der Kemeny-Schranke
(D. Aldous, J. Fill, *Reversible Markov Chains and Random Walks on Graphs*, unvollendete Monografie, Kapitel 2; C. Grinstead, J. Snell, *Introduction to
Probability*, Abschnitt 11.5). Für die Sätze 2 bis 4 wurde keine Lehrbuchstelle gefunden; das heißt nicht, dass es keine gibt. Im Kern bekannt aus Fachartikeln:
S. Alpern, A. Morton, K. Papadaki, *Patrolling Games* (Arbeitspapier der LSE), Lemma 2 und Satz 11 (der Wahrscheinlichkeitsteil von Satz 1, dort mit
Angriffsdauer $m = \tau+1$). S. Kirkland (Fassung des Repositoriums Maynooth), Bemerkung 2.14 (Kemeny-Schranke). X. Duan, D. Paccagnan, F. Bullo
(arXiv 2011.07604), Bemerkung 1 (Gedanke von Satz 3; kein Nutzen des Zufalls ab der Länge eines geschlossenen Weges durch alle Plätze) und Satz 4
(Wert $\le \tau/n$). **Dort gilt eine andere Konvention:** Treffer zählen erst ab Schritt 1, und der Eindringling darf den aktuellen Platz wählen; Zahlen und
Fenstergrenzen sind deshalb nicht übertragbar. Zur größten Lücke in Satz 4: P. Afshani und Mitautoren (SoCG 2022, arXiv 2203.07280, Abschnitt „Related Work“,
keine nummerierte Aussage) und S. Alamdari, E. Fata, S. Smith (arXiv 1202.5619, im Beweis von Satz 2.3), beide in einem anderen Modell mit Fahrzeiten und ohne
Angreifer.
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zur Reihe: [Irrfahrten auf Netzen: Trefferzeit bis Schnitt](https://sebastianhanisch.net/konzepte-irrfahrten.html)."
)
