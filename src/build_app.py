"""Inline the engine and the data into one self-contained page: outputs/risk_app.html."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build(data=None, out=ROOT / "outputs" / "risk_app.html"):
    data = data if data is not None else json.loads((ROOT / "outputs" / "app_data.json").read_text())
    html = (ROOT / "app" / "index.html").read_text(encoding="utf-8")
    js = (ROOT / "app" / "engine.js").read_text(encoding="utf-8")
    html = html.replace("/*ENGINE_JS*/", js).replace("/*DATA*/null", json.dumps(data, separators=(",", ":")).replace("</", "<\\/"))
    out.write_text(html, encoding="utf-8")
    return out


if __name__ == "__main__":
    print(build())
