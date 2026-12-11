"""Run the full analysis on data/portfolio.csv and write outputs/metrics.json, the app data and the charts.

    python src/report.py [path/to/portfolio.csv]
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import data as D  # noqa: E402
import pipeline as P  # noqa: E402
import risk as K  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
METHODS = ["sample", "ewma", "ledoit_wolf"]
SPLIT = "2024-01-01"            # hedges fitted before, tested after
STRESS_WINDOWS = {"COVID crash": ("2020-02-14", "2020-03-20"), "2022 rate shock": ("2021-12-31", "2022-10-14"),
                  "2025 tariff sell-off": ("2025-02-14", "2025-04-04")}
FACTOR_SHOCKS = {"World equities -20%": {"MARKET": -0.20}, "Tech sells off vs the market (-10%)": {"XLK": -0.10},
                 "Long Treasuries -10% (rates up)": {"TLT": -0.10}, "Oil -30%": {"USO": -0.30}, "Dollar +5%": {"UUP": 0.05},
                 "Latin America -20% vs world": {"ILF": -0.20}, "Brazil -20% vs world": {"EWZ": -0.20}}


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not math.isfinite(float(o)) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def mat(df):
    return df.to_numpy().tolist()


def kupiec(n, x, p):
    """Kupiec (1995) proportion-of-failures likelihood ratio and its chi-square(1) p-value."""
    if x == 0:
        lr = -2 * n * math.log(1 - p)
    elif x == n:
        lr = -2 * n * math.log(p)
    else:
        ph = x / n
        lr = -2 * ((n - x) * math.log(1 - p) + x * math.log(p) - (n - x) * math.log(1 - ph) - x * math.log(ph))
    return lr, math.erfc(math.sqrt(lr / 2))


def forecast_test(R, w, window=104):
    """Each week from the 105th: estimate on the previous 104 weeks, forecast next week's portfolio vol, compare."""
    out = {}
    for m in METHODS:
        z, ql, exc = [], [], 0
        for t in range(window, len(R)):
            S = K.covariance(R[t - window:t], m)
            vol = math.sqrt(K.quad(w, S))
            r = K.dot(R[t], w)
            z.append(r / vol)
            ql.append(math.log(vol * vol) + r * r / (vol * vol))
            exc += r < -K.normal_var(vol, 0.975)
        n = len(z)
        lr, pv = kupiec(n, exc, 0.025)
        out[m] = {"weeks": n, "bias_stat": float(np.std(z, ddof=1)), "qlike": float(np.mean(ql)), "var_exceptions": exc,
                  "var_expected": 0.025 * n, "kupiec_lr": lr, "kupiec_p": pv}
    return out


def run(port_path=ROOT / "data" / "portfolio.csv"):
    uni = json.loads((ROOT / "data" / "universe.json").read_text())
    ins = json.loads((ROOT / "data" / "instruments.json").read_text())
    px, log = D.load_prices()
    ret, dropped = D.weekly_usd(px, uni)
    fac = D.factor_returns(ret, ins)
    stocks = [c["yahoo"] for c in uni["companies"] if c["yahoo"] in ret]
    instruments = [i["symbol"] for i in ins["instruments"] if i["symbol"] in ret]
    model = D.fit_factor_model(ret, fac, ins, stocks)

    port = pd.read_csv(port_path)
    yahoo_of = {c["ticker"]: c["yahoo"] for c in uni["companies"]}
    port["yahoo"] = port["ticker"].map(lambda t: yahoo_of.get(t, t))
    missing = port.loc[~port["yahoo"].isin(stocks), "ticker"].tolist()
    port = port[port["yahoo"].isin(stocks)]
    values = dict(zip(port["yahoo"], port["value_usd"].astype(float)))

    def col(c):
        return [None if not np.isfinite(v) else round(float(v), 10) for v in ret[c].to_numpy()]
    app = {"asof": str(ret.index[-1].date()), "stocks": stocks, "names": {c["yahoo"]: c["ticker"] for c in uni["companies"]}, "instruments": instruments,
           "instrument_names": {i["symbol"]: i["name"] for i in ins["instruments"]}, "dates": [str(d.date()) for d in ret.index],
           "returns": {c: col(c) for c in stocks + instruments},
           "factors": model["factors"], "kinds": {f: D.factor_kind(f, ins) for f in model["factors"]},
           "factor_returns": {f: [round(float(v), 10) for v in fac[f].to_numpy()] for f in model["factors"]},
           "B": dict(zip(stocks, model["B"])), "d": dict(zip(stocks, model["d"])), "F": model["F"], "r2": dict(zip(stocks, model["r2"])),
           "factor_shocks": FACTOR_SHOCKS, "stress_windows": STRESS_WINDOWS, "vix": float(px["^VIX"].dropna().iloc[-1] / 100),
           "rate": float(px["^IRX"].dropna().iloc[-1] / 100), "portfolio": values}
    app = clean(app)

    res = {m: P.analyze(app, values, m) for m in METHODS}
    main = res["ledoit_wolf"]
    hold, w, n = main["holdings"], main["weights"], len(main["holdings"])

    # research on the example portfolio: covariance forecasts and out-of-sample hedges
    cols = hold + instruments
    R, dates = P.window(app, cols)
    Rp = [r[:n] for r in R]
    fc = forecast_test(Rp, w)
    cut = sum(1 for d in dates if d < SPLIT)
    S_in = K.cov_ledoit_wolf(R[:cut])[0]
    gh_in = K.greedy_hedges(S_in, n, w, list(range(n, len(cols))), 3)
    R_out = np.array(R[cut:])
    base_out = float(np.std(R_out[:, :n] @ np.array(w), ddof=1) * math.sqrt(52))
    oos = []
    for st in gh_in["steps"]:
        h = np.zeros(len(cols))
        h[:n] = w
        for j, v in zip(st["instruments"], st["weights"]):
            h[j] += v
        oos.append({"instruments": [cols[j] for j in st["instruments"]], "weights": st["weights"], "in_sample_vol": st["vol_annual"],
                    "out_of_sample_vol": float(np.std(R_out @ h, ddof=1) * math.sqrt(52))})
    spy = cols.index("SPY")
    h1 = -K.min_var_hedge(S_in, n, w, [spy])[0]
    spy_oos = float(np.std(R_out[:, :n] @ np.array(w) - h1 * R_out[:, spy], ddof=1) * math.sqrt(52))

    metrics = {"asof": app["asof"], "downloaded": log["downloaded"], "start": main["start"], "end": main["end"], "weeks": main["weeks"],
               "dropped_series": dropped + log["missing"], "missing_holdings": missing, "value_total": float(sum(values.values())),
               "holdings": hold, "weights": w,
               "by_method": {m: {"vol_annual": r["decomposition"]["vol_annual"], "pct": r["decomposition"]["pct"],
                                 "diversification_ratio": r["decomposition"]["diversification_ratio"],
                                 "effective_n_risk": r["decomposition"]["effective_n_risk"]} for m, r in res.items()},
               "ledoit_wolf_shrinkage": K.cov_ledoit_wolf(Rp)[1], "main": main,
               "factor_r2_holdings": {s: app["r2"][s] for s in hold}, "factor_r2_median_universe": float(np.median(model["r2"])),
               "hedges_oos": {"split": SPLIT, "weeks_in": cut, "weeks_out": len(R) - cut, "base_in_sample_vol": gh_in["base_vol_annual"],
                              "base_out_of_sample_vol": base_out, "steps": oos, "spy_beta_in": h1, "spy_out_of_sample_vol": spy_oos},
               "forecast_test": fc, "vix": app["vix"], "rate": app["rate"]}
    return metrics, app, {"ret": ret, "fac": fac, "model": model, "R": R, "dates": dates, "cols": cols, "n": n, "res": res}


if __name__ == "__main__":
    res, app, extra = run(*(Path(a) for a in sys.argv[1:2]))
    OUT.mkdir(exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps(clean(res), indent=1))
    (OUT / "app_data.json").write_text(json.dumps(app, separators=(",", ":")))
    import build_app
    import charts
    import parity
    build_app.build(clean(app))
    parity.write(res, app, extra)
    charts.make(res, app, extra)
    print(json.dumps({k: res[k] for k in ("asof", "start", "weeks", "value_total")}, indent=1))
