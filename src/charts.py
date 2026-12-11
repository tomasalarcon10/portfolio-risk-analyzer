"""README charts: PNG (kaleido) and interactive HTML."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import plotly.graph_objects as go

import risk as K

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "charts"
INK, MUTED, GRID = "#1F2430", "#5B6475", "#E3E7EE"
TEAL, ORANGE, RED, LIGHT, PURPLE = "#00798C", "#D9822B", "#B3412E", "#7FB8C2", "#7A5CA8"
KIND_C = {"Market": INK, "Style": TEAL, "Sector": ORANGE, "Country": PURPLE, "Macro": "#9AA3B2", "Specific": LIGHT}


def style(fig, title, subtitle=None, h=560, w=1000):
    t = f"<b>{title}</b>" + (f"<br><span style='font-size:13px;color:{MUTED}'>{subtitle}</span>" if subtitle else "")
    fig.update_layout(title=dict(text=t, x=0.01, xanchor="left", y=0.96), font=dict(family="Calibri, Carlito, Arial", size=14, color=INK),
                      paper_bgcolor="white", plot_bgcolor="white", height=h, width=w, margin=dict(l=70, r=30, t=100, b=60))
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID)
    return fig


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.write_html(OUT / f"{name}.html", include_plotlyjs="cdn")
    fig.write_image(OUT / f"{name}.png", scale=2)


def contributions(m, app, name):
    r = m["main"]
    d, t = r["decomposition"], r["tail"]
    hold = r["holdings"]
    order = sorted(range(len(hold)), key=lambda i: d["pct"][i])
    y = [app["names"][hold[i]] for i in order]
    fig = go.Figure()
    fig.add_bar(y=y, x=[r["weights"][i] * 100 for i in order], orientation="h", name="Weight", marker_color=GRID)
    fig.add_bar(y=y, x=[d["pct"][i] * 100 for i in order], orientation="h", name="Share of volatility", marker_color=TEAL)
    fig.add_bar(y=y, x=[t["es_pct"][i] * 100 for i in order], orientation="h", name="Share of expected shortfall (97.5%)", marker_color=ORANGE)
    top = max(range(len(hold)), key=lambda i: d["pct"][i])
    style(fig, "Where the risk sits in the example portfolio",
          f"{app['names'][hold[top]]} is {r['weights'][top] * 100:.0f}% of the value and {d['pct'][top] * 100:.0f}% of the volatility; "
          f"annual volatility {d['vol_annual'] * 100:.1f}%, Ledoit-Wolf covariance of weekly USD returns", h=640)
    fig.update_layout(barmode="group", bargap=0.2, legend=dict(orientation="h", y=-0.08))
    fig.update_xaxes(ticksuffix="%")
    save(fig, name)


def factors(m, app, name):
    f = m["main"]["factor"]
    kinds = list(f["by_kind"])
    fig = go.Figure()
    names = {"MARKET": "World market", "SIZE": "Small minus large", "VALUE": "Value minus growth", "MOMENTUM": "Momentum", "QUALITY": "Quality", "LOW_VOL": "Low volatility"}
    idx = sorted(range(len(app["factors"])), key=lambda j: -abs(f["factor_pct"][j]))[:10][::-1]

    def nm(x):
        if x in names:
            return names[x]
        k = app["kinds"][x]
        return app["instrument_names"][x] + (" vs S&P 500" if k == "Sector" else " vs world" if k == "Country" else "")
    fig.add_bar(y=[f"{nm(app['factors'][j])} ({f['exposure'][j]:+.2f})" for j in idx], x=[f["factor_pct"][j] * 100 for j in idx], orientation="h",
                marker_color=[KIND_C[app["kinds"][app["factors"][j]]] for j in idx], showlegend=False)
    fig.add_bar(y=["Stock-specific"], x=[f["specific_pct"] * 100], orientation="h", marker_color=LIGHT, showlegend=False)
    for k in kinds:
        fig.add_bar(x=[None], y=[None], marker_color=KIND_C[k], name=f"{k}: {f['by_kind'][k] * 100:.1f}%", orientation="h")
    style(fig, "What drives the variance: factor model",
          "Share of portfolio variance by factor (Euler split of B F B' + D); in brackets, the portfolio's exposure (beta) to the factor", h=560)
    fig.update_layout(legend=dict(orientation="h", y=-0.12), margin=dict(l=300, r=40))
    fig.update_xaxes(ticksuffix="%")
    save(fig, name)


def hedges_oos(m, name):
    h = m["hedges_oos"]
    labels = ["No hedge", "S&P 500 beta hedge"] + [" + ".join(s["instruments"]) for s in h["steps"]]
    ins = [h["base_in_sample_vol"], None] + [s["in_sample_vol"] for s in h["steps"]]
    out = [h["base_out_of_sample_vol"], h["spy_out_of_sample_vol"]] + [s["out_of_sample_vol"] for s in h["steps"]]
    fig = go.Figure()
    fig.add_bar(x=labels, y=[None if v is None else v * 100 for v in ins], name=f"Fitted on {m['start'][:4]} to 2023 (in sample)", marker_color=LIGHT,
                text=[None if v is None else f"{v * 100:.1f}%" for v in ins], textposition="outside")
    fig.add_bar(x=labels, y=[v * 100 for v in out], name=f"Held fixed in 2024 to {m['end'][:4]} (out of sample)", marker_color=TEAL,
                text=[f"{v * 100:.1f}%" for v in out], textposition="outside")
    style(fig, "Do the hedges hold up out of sample?",
          f"Annualised volatility of the example portfolio; hedge sizes fitted on {h['weeks_in']} weeks, then frozen for {h['weeks_out']} weeks", h=520)
    fig.update_layout(barmode="group", legend=dict(orientation="h", y=-0.15))
    fig.update_yaxes(ticksuffix="%", title="Annualised volatility")
    save(fig, name)


def surface(m, app, extra, name):
    R, cols, n = extra["R"], extra["cols"], extra["n"]
    w = m["main"]["weights"]
    S = K.cov_ledoit_wolf(R)[0]
    steps = m["main"]["hedges"]["steps"]
    a, b = steps[1]["instruments"]
    ia, ib = cols.index(a), cols.index(b)
    ha = np.linspace(0, 1.4, 36)
    hb = np.linspace(0, 1.4, 36)
    Z = np.zeros((len(hb), len(ha)))  # clipped at 30% in the view
    for i, y in enumerate(hb):
        for j, x in enumerate(ha):
            full = list(w) + [0.0] * (len(cols) - n)
            full[ia] -= x
            full[ib] -= y
            v = math.sqrt(K.quad(full, S) * 52) * 100
            Z[i, j] = v if v <= 26.0 else np.nan
    opt = steps[1]["weights"]
    fig = go.Figure(go.Surface(x=ha * 100, y=hb * 100, z=Z, colorscale=[[0, TEAL], [0.5, "#E8EEF3"], [1, RED]], cmin=7, cmax=26, colorbar=dict(title="Vol (%)", len=0.6),
                               contours=dict(z=dict(show=True, usecolormap=False, color="white", width=1, start=8, end=26, size=1)),
                               hovertemplate=f"{a} short %{{x:.0f}}%<br>{b} short %{{y:.0f}}%<br>vol %{{z:.1f}}%<extra></extra>"))
    zopt = steps[1]["vol_annual"] * 100
    fig.add_scatter3d(x=[-opt[0] * 100], y=[-opt[1] * 100], z=[zopt + 0.4], mode="markers", marker=dict(size=8, color=ORANGE),
                      name=f"Minimum-variance hedge ({zopt:.1f}%)")
    z0 = math.sqrt(K.quad(list(w) + [0.0] * (len(cols) - n), S) * 52) * 100
    fig.add_scatter3d(x=[0], y=[0], z=[z0], mode="markers", marker=dict(size=7, color=INK), name=f"Unhedged ({z0:.1f}%)")
    style(fig, "The hedge valley", f"Annual volatility (shown up to 26%) for every short position in {a} ({app['instrument_names'][a]}) and "
          f"{b} ({app['instrument_names'][b]}), as % of portfolio value", h=660)
    fig.update_layout(scene=dict(xaxis_title=f"{a} short (% of value)", yaxis_title=f"{b} short (% of value)", zaxis_title="Annual volatility (%)",
                                 camera=dict(eye=dict(x=1.7, y=1.7, z=1.0)), zaxis=dict(range=[5, 27])), legend=dict(x=0.01, y=0.9), margin=dict(t=90, b=10))
    save(fig, name)


def forecasts(m, extra, name):
    R, n = extra["R"], extra["n"]
    w = m["main"]["weights"]
    Rp = [r[:n] for r in R]
    dates = [d for d in extra["dates"]]
    fig = go.Figure()
    xs, ret, vol = [], [], {k: [] for k in ("sample", "ewma", "ledoit_wolf")}
    for t in range(104, len(Rp)):
        xs.append(dates[t])
        ret.append(K.dot(Rp[t], w) * 100)
        for k in vol:
            vol[k].append(math.sqrt(K.quad(w, K.covariance(Rp[t - 104:t], k))) * 100)
    q = K.inv_norm(0.975)
    fig.add_bar(x=xs, y=ret, marker_color=[RED if r < -q * v else "#B9C2CF" for r, v in zip(ret, vol["ledoit_wolf"])], name="Weekly return", showlegend=True)
    for k, c, lab in (("ledoit_wolf", TEAL, "Ledoit-Wolf"), ("ewma", ORANGE, "EWMA"), ("sample", INK, "Sample")):
        fig.add_scatter(x=xs, y=[-q * v for v in vol[k]], mode="lines", line=dict(color=c, width=2 if k == "ledoit_wolf" else 1.3), name=f"97.5% VaR, {lab}")
    fc = m["forecast_test"]
    style(fig, "Do the risk forecasts hold up?",
          f"Each week's VaR from the previous 104 weeks; red bars break the Ledoit-Wolf VaR ({fc['ledoit_wolf']['var_exceptions']} of {fc['ledoit_wolf']['weeks']}, "
          f"{fc['ledoit_wolf']['var_expected']:.1f} expected; Kupiec p = {fc['ledoit_wolf']['kupiec_p']:.2f})", h=500, w=1100)
    fig.update_yaxes(ticksuffix="%", title="Weekly return")
    fig.update_layout(legend=dict(orientation="h", y=-0.15), bargap=0.1)
    save(fig, name)


def stresses(m, name):
    r = m["main"]
    rows = [(k + f" ({v['weeks']} wk)", v["portfolio"], v["acwi"]) for k, v in r["stress_history"].items()] + [(k, v, None) for k, v in r["stress_factor"].items()]
    rows = rows[::-1]
    fig = go.Figure()
    fig.add_bar(y=[a for a, _, _ in rows], x=[b * 100 for _, b, _ in rows], orientation="h", name="Portfolio", marker_color=[RED if b < 0 else TEAL for _, b, _ in rows],
                text=[f"{b * 100:+.1f}%" for _, b, _ in rows], textposition="outside", cliponaxis=False)
    fig.add_scatter(y=[a for a, _, c in rows if c is not None], x=[c * 100 for _, _, c in rows if c is not None], mode="markers", name="World equities (ACWI)",
                    marker=dict(symbol="line-ns-open", size=18, color=INK, line=dict(width=3, color=INK)))
    style(fig, "Stress tests", "Historical windows (actual returns; factor-model proxy before a stock listed) and correlated factor shocks", h=540)
    fig.update_layout(legend=dict(orientation="h", y=-0.12), margin=dict(l=270, r=70))
    fig.update_xaxes(ticksuffix="%", range=[min(b for _, b, _ in rows) * 100 - 9, 5])
    save(fig, name)


def make(m, app, extra):
    contributions(m, app, "risk_contributions")
    factors(m, app, "factor_attribution")
    hedges_oos(m, "hedges_out_of_sample")
    surface(m, app, extra, "hedge_bowl_3d")
    forecasts(m, extra, "var_backtest")
    stresses(m, "stress_tests")
