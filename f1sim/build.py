"""Inject data/simulation.json into viewer/template.html and write site/index.html (one self-contained page)."""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def build():
    with open(os.path.join(ROOT, "data", "simulation.json")) as f:
        data = json.load(f)
    wk = os.path.join(ROOT, "data", "weekend.json")
    if os.path.exists(wk):
        with open(wk) as f:
            data["weekend"] = json.load(f)
    lg = os.path.join(ROOT, "data", "ledger.json")
    if os.path.exists(lg):
        with open(lg) as f:
            data["ledger"] = json.load(f)
    st = os.path.join(ROOT, "data", "stats.json")
    if os.path.exists(st):
        with open(st) as f:
            data["stats"] = json.load(f)
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    with open(os.path.join(ROOT, "viewer", "template.html")) as f:
        html = f.read()
    assert "__DATA__" in html
    out = os.path.join(ROOT, "site", "index.html")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        f.write(html.replace("__DATA__", payload))
    return out


if __name__ == "__main__":
    p = build()
    print(f"wrote {p} ({os.path.getsize(p) / 1024:.0f} KB)")
