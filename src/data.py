"""Weekly USD returns, factor returns and the per-stock factor model."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
STYLES = {"SIZE": ("IWM", "SPY"), "VALUE": ("VTV", "VUG"), "MOMENTUM": ("MTUM", "SPY"), "QUALITY": ("QUAL", "SPY"), "LOW_VOL": ("USMV", "SPY")}
MACRO = ["TLT", "GLD", "USO", "UUP"]
MIN_WEEKS = 104


def load_prices():
    px = pd.read_csv(RAW / "prices.csv.gz", index_col=0, parse_dates=True).sort_index()
    log = json.loads((RAW / "fetch_log.json").read_text())
    cut = pd.Timestamp(log["downloaded"][:10])
    return px[px.index < cut], log   # the download day's close may be intraday


def weekly_usd(px, uni):
    """Friday closes in USD (local prices times <CCY>USD=X), simple weekly returns. Weeks are kept only when complete;
    series with fewer than two years of weekly returns are dropped."""
    usd = {}
    for c in uni["companies"]:
        s = c["yahoo"]
        if s not in px:
            continue
        p = px[s]
        if c["currency"] != "USD":
            fx = px.get(f"{c['currency']}USD=X")
            if fx is None:
                continue
            p = p * fx.ffill()
        usd[s] = p
    ins = json.loads((ROOT / "data" / "instruments.json").read_text())
    for i in ins["instruments"]:
        if i["symbol"] in px:
            usd[i["symbol"]] = px[i["symbol"]]
    df = pd.DataFrame(usd)
    last = df.dropna(how="all").index.max()
    wk = df.ffill(limit=5).resample("W-FRI").last()
    wk = wk[wk.index <= last]                      # a week that has not ended yet is dropped
    ret = wk.pct_change(fill_method=None).iloc[1:]
    keep = [c for c in ret if ret[c].notna().sum() >= MIN_WEEKS]
    return ret[keep], [c for c in ret if c not in keep]


def factor_returns(ret, ins):
    f = {"MARKET": ret["ACWI"]}
    for k, (a, b) in STYLES.items():
        f[k] = ret[a] - ret[b]
    for s in sorted(set(ins["sector"].values())):
        if s in ret:
            f[s] = ret[s] - ret["SPY"]
    for r in sorted(set(ins["region"].values()) - {"US"}):
        if r in ret:
            f[r] = ret[r] - ret["ACWI"]
    for m in MACRO:
        f[m] = ret[m]
    return pd.DataFrame(f)


def factor_kind(name, ins):
    if name == "MARKET":
        return "Market"
    if name in STYLES:
        return "Style"
    if name in MACRO:
        return "Macro"
    if name in set(ins["sector"].values()):
        return "Sector"
    return "Country"


def fit_factor_model(ret, fac, ins, stocks):
    """OLS of each stock on market, styles, macro, its own sector spread (US listings and ADRs alike) and its own country
    spread (non-US). Exposures to other sectors and countries are zero. Returns B (stocks x factors), specific variance
    d, R^2 and the factor covariance F."""
    names = list(fac.columns)
    B, d, r2, nobs = [], [], [], []
    for s in stocks:
        cols = ["MARKET", *STYLES, *MACRO]
        sec, reg = ins["sector"].get(s), ins["region"].get(s, "US")
        if sec in names:
            cols.append(sec)
        if reg != "US" and reg in names:
            cols.append(reg)
        df = pd.concat([ret[s], fac[cols]], axis=1).dropna()
        y = df[s].to_numpy()
        X = np.column_stack([np.ones(len(df)), df[cols].to_numpy()])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        res = y - X @ coef
        row = [0.0] * len(names)
        for c, b in zip(cols, coef[1:]):
            row[names.index(c)] = float(b)
        B.append(row)
        d.append(float(res @ res / (len(y) - X.shape[1])))
        r2.append(float(1 - (res @ res) / ((y - y.mean()) @ (y - y.mean()))))
        nobs.append(len(y))
    F = fac.cov().to_numpy().tolist()
    return {"factors": names, "B": B, "d": d, "r2": r2, "nobs": nobs, "F": F}
