"""Everything that depends on the holdings, on the app's data structure (plain lists). app/engine.js has the same
analyze(); the app runs it on whatever portfolio the user types, the report runs it on data/portfolio.csv."""
from __future__ import annotations

import math

import risk as K

PUT_MONEYNESS, PUT_YEARS = 0.9, 0.25
INDEX_SHOCKS = [-0.1, -0.2, -0.3, -0.4]
TRIM = 0.25


def window(app, cols):
    """Weeks where every column has a return: the common history of the holdings and the instruments."""
    rows, dates = [], []
    for t, d in enumerate(app["dates"]):
        r = [app["returns"][c][t] for c in cols]
        if all(v is not None for v in r):
            rows.append(r)
            dates.append(d)
    return rows, dates


def analyze(app, values, method="ledoit_wolf"):
    hold = [s for s in values if s in app["returns"] and values[s] > 0]
    total = sum(values[s] for s in hold)
    w = [values[s] / total for s in hold]
    n = len(hold)
    cols = hold + app["instruments"]
    R, dates = window(app, cols)
    Rp = [r[:n] for r in R]
    S = K.covariance(Rp, method)
    dec = K.decompose(w, S)
    tl = K.tail(Rp, w, 0.975)
    B = [app["B"][s] for s in hold]
    d = [app["d"][s] for s in hold]
    fr = K.factor_risk(w, B, app["F"], d)
    by_kind = {}
    for f, v in zip(app["factors"], fr["factor_var"]):
        k = app["kinds"][f]
        by_kind[k] = by_kind.get(k, 0.0) + v / fr["var"]
    by_kind["Specific"] = fr["specific_pct"]

    S_all = K.cov_ledoit_wolf(R)[0]
    cand = list(range(n, len(cols)))
    gh = K.greedy_hedges(S_all, n, w, cand, 3)
    for st in gh["steps"]:
        st["instruments"] = [cols[j] for j in st["instruments"]]
    spy = cols.index("SPY")
    beta = -K.min_var_hedge(S_all, n, w, [spy])[0]

    order = sorted(range(n), key=lambda i: (-dec["pct"][i], i))
    trims = [{"ticker": hold[i], "risk_share": dec["pct"][i], "weight": w[i], "vol_after_trim": K.trim_effect(S, w, i, TRIM)} for i in order[:5]]
    erc = K.erc_weights(S)

    fidx = {f: i for i, f in enumerate(app["factors"])}
    fstress = {name: K.stress(w, B, app["F"], {fidx[k]: v for k, v in sh.items()})["pnl"] for name, sh in app["factor_shocks"].items()}

    hist = {}
    for name, (a, b) in app["stress_windows"].items():
        idx = [t for t, dt in enumerate(app["dates"]) if a < dt <= b]
        cum, proxied = [], []
        for s, Bi in zip(hold, B):
            g = 1.0
            for t in idx:
                r = app["returns"][s][t]
                if r is None:   # before listing: factor-model return without the stock's own alpha
                    r = sum(b_ * app["factor_returns"][f][t] for b_, f in zip(Bi, app["factors"]))
                    if s not in proxied:
                        proxied.append(s)
                g *= 1 + r
            cum.append(g - 1)
        acwi = 1.0
        for t in idx:
            acwi *= 1 + app["returns"]["ACWI"][t]
        hist[name] = {"weeks": len(idx), "portfolio": K.dot(cum, w), "acwi": acwi - 1, "proxied": proxied,
                      "contrib": {s: c * x for s, c, x in zip(hold, cum, w)}}

    puts = K.put_hedge(beta, PUT_MONEYNESS, PUT_YEARS, app["rate"], app["vix"], INDEX_SHOCKS)
    return {"holdings": hold, "weights": w, "start": dates[0], "end": dates[-1], "weeks": len(R), "method": method,
            "decomposition": dec, "tail": tl, "normal_var": K.normal_var(dec["vol"]), "factor": {**fr, "by_kind": by_kind},
            "hedges": gh, "beta_spy": beta, "trims": trims, "erc": {"weights": erc, "vol_annual": math.sqrt(max(K.quad(erc, S), 0)) * math.sqrt(K.WEEKS)},
            "stress_factor": fstress, "stress_history": hist, "puts": puts}
