"""Download prices on your own computer (Yahoo Finance through yfinance).

    python src/fetch.py

Gets daily total-return prices (dividends reinvested) from 2019 for:
  * the 85 companies in data/universe.json;
  * the factor and hedge instruments in data/instruments.json (ETFs for market, style, sector, region, rates,
    commodities and currencies, plus VIX and Treasury yields);
  * the exchange rates that turn local-currency stocks into USD.
Writes data/raw/prices.csv.gz (wide: one column per symbol) and data/raw/fetch_log.json.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

try:
    import pandas as pd
    import yfinance as yf
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", "yfinance", "pandas"])
    import pandas as pd
    import yfinance as yf

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
START = "2019-01-01"


def symbols():
    uni = json.loads((ROOT / "data" / "universe.json").read_text())
    ins = json.loads((ROOT / "data" / "instruments.json").read_text())
    stocks = [c["yahoo"] for c in uni["companies"]]
    fx = sorted({f"{c['currency']}USD=X" for c in uni["companies"] if c["currency"] != "USD"})
    return stocks, [i["symbol"] for i in ins["instruments"]] + ins["market_data"], fx


def history(sym):
    for attempt in range(4):
        try:
            h = yf.Ticker(sym).history(start=START, auto_adjust=True)
            if len(h):
                s = h["Close"].copy()
                s.index = s.index.tz_localize(None).normalize()
                return s[~s.index.duplicated(keep="last")]
            return None
        except Exception as e:
            print(f"  retry {attempt + 1} for {sym}: {e}")
            time.sleep(5 * (attempt + 1))
    return None


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    stocks, inst, fx = symbols()
    cols, log = {}, {"missing": [], "first": {}}
    for group, syms in (("stocks", stocks), ("instruments", inst), ("fx", fx)):
        print(f"--- {group} ({len(syms)})")
        for s in syms:
            h = history(s)
            if h is None or len(h) < 100:
                log["missing"].append(s)
                print(f"{s:16s} MISSING")
                continue
            cols[s] = h
            log["first"][s] = str(h.index[0].date())
            print(f"{s:16s} {h.index[0].date()} to {h.index[-1].date()}  {len(h):5d} days")
            time.sleep(0.3)
    df = pd.DataFrame(cols).sort_index()
    df.index.name = "date"
    df.to_csv(RAW / "prices.csv.gz")
    log["downloaded"] = time.strftime("%Y-%m-%d %H:%M")
    (RAW / "fetch_log.json").write_text(json.dumps(log, indent=1))
    print(f"saved {df.shape[1]} series, {len(df)} dates; missing: {log['missing']}")
