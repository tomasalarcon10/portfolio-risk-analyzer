"""Expected outputs for tests/parity_test.js: the example portfolio under each covariance method, plus random portfolios
drawn with the same Mulberry32 generator the JavaScript test uses."""
from __future__ import annotations

import json
from pathlib import Path

import pipeline as P

ROOT = Path(__file__).resolve().parents[1]


class Mulberry32:
    def __init__(self, seed):
        self.a = seed & 0xFFFFFFFF

    def random(self):
        self.a = (self.a + 0x6D2B79F5) & 0xFFFFFFFF
        t = self.a
        t = ((t ^ (t >> 15)) * (t | 1)) & 0xFFFFFFFF
        t ^= (t + (((t ^ (t >> 7)) * (t | 61)) & 0xFFFFFFFF)) & 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296


def random_portfolios(app, k=4, seed=42):
    r = Mulberry32(seed)
    out = []
    for _ in range(k):
        n = 3 + int(r.random() * 10)
        names, vals = [], {}
        while len(names) < n:
            s = app["stocks"][int(r.random() * len(app["stocks"]))]
            if s not in names:
                names.append(s)
                vals[s] = round(1000 + r.random() * 9000, 2)
        out.append(vals)
    return out


def write(metrics, app, extra):
    from report import clean
    cases = [{"values": app["portfolio"], "method": m, "expected": clean(extra["res"][m])} for m in ("sample", "ewma", "ledoit_wolf")]
    for vals in random_portfolios(app):
        cases.append({"values": vals, "method": "ledoit_wolf", "expected": clean(P.analyze(app, vals, "ledoit_wolf"))})
    p = ROOT / "outputs" / "parity_cases.json"
    p.write_text(json.dumps({"mulberry_first": Mulberry32(42).random(), "cases": cases}))
    return p
