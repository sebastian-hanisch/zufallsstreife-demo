"""Plotly-Abbildungen (alle Achsen gesperrt, ohne Streamlit)."""

import numpy as np
import plotly.graph_objects as go

import stf_constants as C
import stf_karte as KA
import stf_netze as N

FARBE_WAECHTER = "#d1495b"
FARBSKALA = [[0.0, "#fde0dd"], [0.5, "#74c4a8"], [1.0, "#1b6b5f"]]


def _sperren(fig: go.Figure) -> go.Figure:
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    fig.update_layout(dragmode=False)
    return fig


def karte_erfassung(g: N.Netz, werte, titel: str, marken=None, hoehe: int = 380):
    """Karte mit einer Wahrscheinlichkeit je Platz (Skala fest 0 bis 1)."""
    hover = [f"{g.knoten[i]}: {float(werte[i]):.3f}".replace(".", ",") for i in range(g.n)]
    return KA.karte(g, werte=werte, farbtitel=titel, farbskala=FARBSKALA, cmin=0.0, cmax=1.0, marken=marken, hover=hover, hoehe=hoehe)


def animation(g: N.Netz, weg: list, hoehe: int = 400) -> go.Figure:
    """Der simulierte Wächterweg als Plotly-Animation (läuft im Browser): Wächter rot, bereits besuchte Plätze gefüllt."""
    fig = go.Figure()
    xs, ys = [], []
    for a, b in g.kanten:
        xs += [g.pos[a][0], g.pos[b][0], None]
        ys += [g.pos[a][1], g.pos[b][1], None]
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=KA.FARBE_KANTE, width=1.4), hoverinfo="skip", showlegend=False))
    groesse = KA.knotengroesse(g.n)

    def farben(t):
        besucht = set(weg[: t + 1])
        return ["#74c4a8" if i in besucht else "#d9dde2" for i in range(g.n)]

    def waechter(t):
        v = weg[t]
        return go.Scatter(x=[g.pos[v][0]], y=[g.pos[v][1]], mode="markers",
                          marker=dict(size=groesse + 10, color="rgba(0,0,0,0)", line=dict(width=4, color=FARBE_WAECHTER)), hoverinfo="skip",
                          showlegend=False)

    def spur(t):
        teil = weg[max(0, t - 1): t + 1]
        return go.Scatter(x=[g.pos[v][0] for v in teil], y=[g.pos[v][1] for v in teil], mode="lines", line=dict(color=FARBE_WAECHTER, width=4),
                          hoverinfo="skip", showlegend=False)

    def plaetze(t):
        return go.Scatter(x=[p[0] for p in g.pos], y=[p[1] for p in g.pos], mode="markers",
                          marker=dict(size=groesse, color=farben(t), line=dict(width=1, color="rgba(60,60,60,0.7)")), text=list(g.knoten),
                          hovertemplate="%{text}<extra></extra>", showlegend=False)

    fig.add_trace(plaetze(0))
    fig.add_trace(spur(0))
    fig.add_trace(waechter(0))

    def titel(t):
        return f"Schritt {t}: {len(set(weg[: t + 1]))} von {g.n} Plätzen besucht"

    fig.frames = [go.Frame(name=str(t), data=[plaetze(t), spur(t), waechter(t)], traces=[1, 2, 3], layout=go.Layout(title=dict(text=titel(t))))
                  for t in range(len(weg))]
    rand = 0.35 if g.n <= 10 else 0.8
    fig.add_trace(go.Scatter(x=[min(p[0] for p in g.pos) - rand, max(p[0] for p in g.pos) + rand],
                             y=[min(p[1] for p in g.pos) - rand, max(p[1] for p in g.pos) + rand], mode="markers", marker=dict(size=1, opacity=0),
                             hoverinfo="skip", showlegend=False))
    if g.n <= 10:
        for i in range(g.n):
            fig.add_annotation(x=g.pos[i][0], y=g.pos[i][1], text=g.knoten[i], showarrow=False, font=dict(size=13, color="#111111"))
    knoepfe = dict(type="buttons", direction="left", x=0.0, y=-0.02, xanchor="left", yanchor="top", showactive=False, buttons=[
        dict(label="▶ Abspielen", method="animate",
             args=[None, dict(frame=dict(duration=350, redraw=True), fromcurrent=True, transition=dict(duration=0))]),
        dict(label="⏸ Halt", method="animate", args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")]),
    ])
    schieber = dict(active=0, x=0.0, y=-0.14, len=1.0, currentvalue=dict(visible=False),
                    steps=[dict(label=str(t), method="animate",
                                args=[[str(t)], dict(mode="immediate", frame=dict(duration=0, redraw=True), transition=dict(duration=0))])
                           for t in range(len(weg))])
    fig.update_layout(height=hoehe + 90, margin=dict(l=5, r=5, t=34, b=95), title=dict(text=titel(0), font=dict(size=14)), updatemenus=[knoepfe],
                      sliders=[schieber], plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, scaleanchor="x", scaleratio=1)
    return _sperren(fig)


def p_kurven_figur(kurven: dict, tau: int) -> go.Figure:
    """P(entdeckt) je Angriffsdauer: kürzester Umlauf, Rundenweg (falls vorhanden) und Schranke."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=kurven["tau"], y=kurven["schranke"], mode="lines", name="Schranke (τ+1)/n", line=dict(color="#999999", dash="dot")))
    for name in (C.STRATEGIE_TOUR, C.STRATEGIE_RUNDENWEG):
        if name in kurven:
            fig.add_trace(go.Scatter(x=kurven["tau"], y=kurven[name], mode="lines+markers", name=C.STRATEGIE_KURZ[name],
                                     line=dict(color=C.FARBEN[name]), marker=dict(size=5)))
    fig.add_vline(x=tau, line=dict(color="#d1495b", width=1, dash="dash"))
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.3), xaxis_title="Angriffsdauer τ",
                      yaxis_title="P(entdeckt), blind", yaxis_range=[0, 1.04])
    return _sperren(fig)


def fenster_figur(h: dict, durchmesser: int, L: int, tau: int, vorgerechnet) -> go.Figure:
    """Wert gegen den informierten Angreifer über τ, mit markiertem Fenster und Schranke."""
    fig = go.Figure()
    if durchmesser <= L - 2:
        fig.add_vrect(x0=durchmesser - 0.5, x1=L - 1.5, fillcolor="rgba(230,159,0,0.12)", line_width=0)
        fig.add_annotation(x=(durchmesser + L - 2) / 2, y=1.09, text="Fenster", showarrow=False, font=dict(size=12))
    fig.add_trace(go.Scatter(x=h["tau"], y=h["schranke"], mode="lines", name="Schranke τ/(n−1)", line=dict(color="#999999", dash="dot")))
    fig.add_trace(go.Scatter(x=h["tau"], y=h[C.STRATEGIE_TOUR], mode="lines", name="Umlauf", line=dict(color=C.FARBEN[C.STRATEGIE_TOUR], shape="hv")))
    for name in (C.STRATEGIE_IRRFAHRT, C.STRATEGIE_MH, C.STRATEGIE_UMKEHR):
        fig.add_trace(go.Scatter(x=h["tau"], y=h[name], mode="lines", name=C.STRATEGIE_KURZ[name] + (" (bestes q je τ)" if name == C.STRATEGIE_UMKEHR else ""),
                                 line=dict(color=C.FARBEN[name])))
    for name in C.OPTIMIERTE:
        fig.add_trace(go.Scatter(x=h["tau"], y=h[name], mode="lines", name=C.STRATEGIE_KURZ[name], line=dict(color=C.FARBEN[name])))
        fig.add_trace(go.Scatter(x=list(vorgerechnet), y=[h[name][t] for t in vorgerechnet], mode="markers", showlegend=False,
                                 marker=dict(color=C.FARBEN[name], size=7), hoverinfo="skip"))
    fig.add_vline(x=tau, line=dict(color="#d1495b", width=1, dash="dash"))
    fig.update_layout(height=430, margin=dict(l=10, r=10, t=20, b=10), legend=dict(orientation="h", y=-0.22), xaxis_title="Angriffsdauer τ",
                      yaxis_title="Wert gegen den informierten Angreifer", yaxis_range=[-0.02, 1.14])
    return _sperren(fig)


def starts_figur(daten: dict) -> go.Figure:
    """Punktreihen: je Klasse ein Punkt je Zufallsstart, Warmstarts als Kreuze, der beste Wert als Strich. `daten`: {Klasse: starts(...)}."""
    fig = go.Figure()
    namen = [C.STRATEGIE_KURZ[k] for k in daten]
    for klasse, d in daten.items():
        z = d["zufall"]
        versatz = [((i * 7919) % 41) / 41 - 0.5 for i in range(len(z))]          # fester Versatz, damit gleiche Werte sichtbar bleiben
        y = [namen.index(C.STRATEGIE_KURZ[klasse]) + 0.5 * v for v in versatz]
        fig.add_trace(go.Scatter(x=z, y=y, mode="markers", name="Zufallsstarts", marker=dict(color=C.FARBEN[klasse], size=6, opacity=0.6),
                                 showlegend=False, hovertemplate="Zufallsstart: %{x:.3f}<extra></extra>"))
        warm = list(d["warm"].values()) + list(d["exakt"].values())
        if warm:
            fig.add_trace(go.Scatter(x=warm, y=[namen.index(C.STRATEGIE_KURZ[klasse])] * len(warm), mode="markers", showlegend=False,
                                     marker=dict(color="#222222", size=8, symbol="x-thin", line=dict(width=1.5, color="#222222")),
                                     hovertemplate="Warmstart oder eingesetzter Kandidat: %{x:.3f}<extra></extra>"))
        i = namen.index(C.STRATEGIE_KURZ[klasse])
        fig.add_shape(type="line", x0=d["wert"], x1=d["wert"], y0=i - 0.4, y1=i + 0.4, line=dict(color="#d1495b", width=2))
    fig.update_yaxes(tickvals=list(range(len(namen))), ticktext=namen, range=[-0.6, len(namen) - 0.4])
    fig.update_xaxes(title="Wert gegen den informierten Angreifer", range=[-0.03, 1.04])
    fig.update_layout(height=90 + 70 * len(namen), margin=dict(l=10, r=10, t=10, b=10))
    return _sperren(fig)


def pfeile_figur(g: N.Netz, ort_jetzt: int, nachfolger: list, davor=None, hoehe: int = 380) -> go.Figure:
    """Von einem Zustand aus die Übergänge als Pfeile mit Wahrscheinlichkeiten. `nachfolger`: Liste (Platz, Wahrscheinlichkeit); Stehenbleiben ist der
    eigene Platz. Mehrere Nachfolgezustände desselben Platzes sind schon zusammengefasst."""
    marken = {ort_jetzt: ("jetzt", FARBE_WAECHTER)}
    if davor is not None and davor != ort_jetzt:
        marken[davor] = ("davor", "#4c78a8")
    fig = KA.karte(g, marken=marken, hoehe=hoehe, beschriftung=g.n <= 10)
    x0, y0 = g.pos[ort_jetzt]
    steht = sum(p for v, p in nachfolger if v == ort_jetzt)
    for v, p in nachfolger:
        if v == ort_jetzt:
            continue
        x1, y1 = g.pos[v]
        fig.add_annotation(x=x0 + 0.82 * (x1 - x0), y=y0 + 0.82 * (y1 - y0), ax=x0 + 0.12 * (x1 - x0), ay=y0 + 0.12 * (y1 - y0), xref="x", yref="y",
                           axref="x", ayref="y", text="", showarrow=True, arrowhead=2, arrowsize=1.0, arrowwidth=1 + 4 * p, arrowcolor="#e69f00")
        fig.add_annotation(x=x0 + 0.58 * (x1 - x0), y=y0 + 0.58 * (y1 - y0), text=f"{p:.2f}".replace(".", ","), showarrow=False,
                           font=dict(size=13, color="#111111"), bgcolor="rgba(255,255,255,0.9)")
    if steht > 0:
        fig.add_annotation(x=x0, y=y0, text="bleibt " + f"{steht:.2f}".replace(".", ","), showarrow=False, yshift=-30,
                           font=dict(size=13, color="#111111"), bgcolor="rgba(255,255,255,0.9)")
    return fig


def entropie_figur(punkte: list, feld: str, y_titel: str, log: bool = False) -> go.Figure:
    """Punktwolke Entropie der Zustandsfolge gegen `feld` („wert“ oder „zeit“)."""
    fig = go.Figure()
    arten = []
    for p in punkte:
        if p["art"] not in arten:
            arten.append(p["art"])
    for art in arten:
        teil = [p for p in punkte if p["art"] == art and np.isfinite(p[feld])]
        fig.add_trace(go.Scatter(x=[p["entropie"] for p in teil], y=[p[feld] for p in teil], mode="markers", name=C.STRATEGIE_KURZ[art],
                                 marker=dict(color=C.FARBEN[art], size=11, line=dict(width=1, color="#333333")), text=[p["text"] for p in teil],
                                 hovertemplate="%{text}<br>%{x:.2f} Bit, %{y:.3f}<extra></extra>"))
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.3), xaxis_title="Entropie der Zustandsfolge (Bit)",
                      yaxis_title=y_titel)
    if log:
        fig.update_yaxes(type="log", dtick=1)
    return _sperren(fig)
