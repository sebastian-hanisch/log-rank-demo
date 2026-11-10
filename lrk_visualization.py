"""Plotly-Abbildungen (Achsen gesperrt, damit Touch-Scrollen nicht am Diagramm hängen bleibt)."""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import lrk_constants as C
import lrk_evaluation as E


def _fix(fig, height=380, xtitle=None, ytitle=None, yrange=None, xrange=None):
    fig.update_xaxes(fixedrange=True, title=xtitle, range=xrange)
    fig.update_yaxes(fixedrange=True, title=ytitle, range=yrange)
    fig.update_layout(height=height, margin=dict(l=50, r=20, t=30, b=45), legend=dict(orientation="h", y=1.12, x=0))
    return fig


def _step_path(edges, levels):
    """Treppenzug als Linienzug: je Intervall (links, Wert) und (rechts, Wert)."""
    xs, ys = [], []
    for i, v in enumerate(levels):
        xs += [edges[i], edges[i + 1]]
        ys += [v, v]
    return xs, ys


def _sign_runs(d):
    """Zusammenhängende Stücke gleichen Vorzeichens der Differenz als (Anfang, Ende, Vorzeichen); Nullstücke gehören zum Nachbarstück."""
    eff = np.where(np.abs(d) <= 1e-12, 0, np.sign(d)).astype(int)
    last = 0
    for i in range(len(eff)):
        if eff[i] == 0:
            eff[i] = last
        else:
            last = eff[i]
    nonzero = np.nonzero(eff)[0]
    if nonzero.size:
        eff[:nonzero[0]] = eff[nonzero[0]]
    runs, start = [], 0
    for i in range(1, len(eff) + 1):
        if i == len(eff) or eff[i] != eff[start]:
            runs.append((start, i, int(eff[start])))
            start = i
    return runs


def _km_line(km: dict, c: int):
    """Kaplan–Meier-Treppe von 0 bis zum Fensterende (nach der letzten Ereigniszeit konstant)."""
    last = float(km["s"][-1]) if km["s"].size else 1.0
    return np.concatenate([[0.0], km["t"], [float(c)]]), np.concatenate([[1.0], km["s"], [last]])


def build_km_gap(a: E.Analysis, gap: dict, tau: float):
    """Beide Kaplan–Meier-Kurven mit der Fläche dazwischen (Gruppe B minus A, bis τ); die erste Kreuzung ist markiert."""
    edges, s0, s1 = gap["edges"], gap["s0"], gap["s1"]
    fig = go.Figure()
    shown = {1: False, -1: False}
    for start, stop, sg in _sign_runs(gap["gap"]):
        if sg == 0:
            continue
        e_seg = edges[start:stop + 1]
        xb, yb = _step_path(e_seg, s1[start:stop])
        xa, ya = _step_path(e_seg, s0[start:stop])
        fig.add_trace(go.Scatter(x=xb + xa[::-1], y=yb + ya[::-1], fill="toself", mode="none", fillcolor=C.COLOR_GAP_POS if sg > 0 else C.COLOR_GAP_NEG,
                                 hoverinfo="skip", name="B über A" if sg > 0 else "B unter A", showlegend=not shown[sg], legendgroup=f"gap{sg}"))
        shown[sg] = True
    for km, color, name in ((a.km0, C.COLOR_A, "Gruppe A"), (a.km1, C.COLOR_B, "Gruppe B")):
        x, y = _km_line(km, a.settings.c)
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(shape="hv", color=color, width=2.5), name=name))
    if gap["t_cross"] is not None:
        fig.add_vline(x=gap["t_cross"], line=dict(color="rgba(120,120,120,0.9)", dash="dash"))
        fig.add_annotation(x=gap["t_cross"], y=1.0, yref="y", text=f"erste Kreuzung {E.fmt(gap['t_cross'], 1)}", showarrow=False, xanchor="left", yanchor="top", bgcolor="rgba(255,255,255,0.85)",
                           font=dict(color="#333"))
    fig.add_vline(x=tau, line=dict(color="rgba(80,80,80,0.6)", dash="dot"))
    fig.add_annotation(x=tau, y=0.0, text=f"τ = {E.fmt_time(tau)}", showarrow=False, xanchor="right", yanchor="bottom", bgcolor="rgba(255,255,255,0.85)", font=dict(color="#333"))
    return _fix(fig, 420, "Tage seit Ankunft", "geschätztes Überleben Ŝ(t)", [0, 1.02], [0, a.settings.c])


def build_contributions(table: dict, c: int):
    """Oben: „beobachtet minus erwartet“ der Gruppe B je Ereigniszeit; unten die laufende Summe (Endwert = O − E)."""
    rows = table["rows"]
    t = [r["t"] for r in rows]
    contrib = [float(r["O_minus_E"]) for r in rows]
    cum = np.cumsum(contrib)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1, subplot_titles=("Beitrag je Ereigniszeit (B: beobachtet minus erwartet)", "laufende Summe der Beiträge"))
    fig.add_trace(go.Bar(x=t, y=contrib, marker_color=[C.COLOR_B if x >= 0 else C.COLOR_A for x in contrib], name="Beitrag", showlegend=False), row=1, col=1)
    fig.add_trace(go.Scatter(x=[0.0] + t, y=[0.0] + list(cum), mode="lines", line=dict(shape="hv", color=C.COLOR_LINE, width=2.5), name="Summe", showlegend=False), row=2, col=1)
    fig.add_hline(y=0, line=dict(color="rgba(120,120,120,0.7)", width=1), row=2, col=1)
    fig.update_xaxes(fixedrange=True, range=[0, c])
    fig.update_xaxes(title="Tage seit Ankunft", row=2, col=1)
    fig.update_yaxes(fixedrange=True)
    fig.update_layout(height=470, margin=dict(l=50, r=20, t=40, b=45), bargap=0.0)
    return fig


def build_rejection_bars(rows: list[dict], selected: str):
    """Verwerfensraten je Welt: Log-Rank gegen Test der mittleren Lebenszeit bis zum Standard-τ; Fehlerbalken ±1 Standardfehler; die gewählte Welt ist beschriftet."""
    names = [r["label"] + (" (gewählt)" if r["scenario"] == selected else "") for r in rows]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=names, y=[r["lr"] for r in rows], error_y=dict(type="data", array=[r["lr_se"] for r in rows]), name="Log-Rank-Test", marker_color=C.COLOR_LINE))
    fig.add_trace(go.Bar(x=names, y=[r["rm"] for r in rows], error_y=dict(type="data", array=[r["rm_se"] for r in rows]), name=f"mittlere Lebenszeit bis τ = {E.fmt_time(rows[0]['tau'])}", marker_color=C.COLOR_B))
    fig.add_hline(y=5, line=dict(color="rgba(120,120,120,0.9)", dash="dash"))
    fig.add_annotation(xref="paper", x=1.0, y=5, text="5 % (Niveau)", showarrow=False, xanchor="right", yanchor="bottom", font=dict(color="#555"))
    fig.update_layout(barmode="group")
    return _fix(fig, 360, None, "Läufe mit Befund (%)", [0, 105])


def build_tau_rates(rows_by_scenario: list[dict], taus: list[float], selected: str):
    """Verwerfensrate des Tests der mittleren Lebenszeit je τ, je Welt eine Linie."""
    fig = go.Figure()
    colors = {"gleich": "#888888", "proportional": C.COLOR_A, "kreuzung": C.COLOR_B}
    for r in rows_by_scenario:
        fig.add_trace(go.Scatter(x=taus, y=r["rates"], mode="lines+markers", name=r["label"], line=dict(color=colors[r["scenario"]], width=4 if r["scenario"] == selected else 2),
                                 marker=dict(size=8 if r["scenario"] == selected else 6)))
    fig.add_hline(y=5, line=dict(color="rgba(120,120,120,0.9)", dash="dash"))
    return _fix(fig, 360, "τ (Tage)", "Läufe mit Befund (%)", [0, 105])


def build_rmst_curve(rows: list[dict], tau: float, tau_std: float, c: int):
    """Differenz der mittleren Lebenszeit (B minus A) in Abhängigkeit von τ mit 95-%-Band, dazu das gewählte und das vorab festgelegte Standard-τ."""
    taus = [r["tau"] for r in rows]
    diff = np.array([r["diff"] for r in rows])
    half = C.Z_CRIT * np.array([r["se"] for r in rows])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=taus + taus[::-1], y=list(diff + half) + list((diff - half)[::-1]), fill="toself", mode="none", fillcolor="rgba(76,120,168,0.25)", hoverinfo="skip", name="95-%-Band"))
    fig.add_trace(go.Scatter(x=taus, y=diff, mode="lines", line=dict(color=C.COLOR_LINE, width=2.5), name="Differenz B − A"))
    fig.add_hline(y=0, line=dict(color="rgba(120,120,120,0.8)", width=1))
    fig.add_vline(x=tau, line=dict(color=C.COLOR_B, width=2))
    if abs(tau - tau_std) > 1e-9:
        fig.add_vline(x=tau_std, line=dict(color="rgba(80,80,80,0.6)", dash="dot"))
    fig.add_annotation(x=tau, y=1.0, yref="paper", text="gewähltes τ", showarrow=False, xanchor="right" if tau > 0.6 * c else "left", yanchor="top", bgcolor="rgba(255,255,255,0.85)", font=dict(color="#333"))
    return _fix(fig, 380, "τ (Tage)", "Differenz der mittleren Lebenszeit (Tage)", None, [0, c])
