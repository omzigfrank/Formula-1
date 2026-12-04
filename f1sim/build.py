"""Inject data/simulation.json into viewer/template.html and write site/index.html (one self-contained page)."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def build():
    with open(os.path.join(ROOT, "data", "simulation.json")) as f:
        payload = f.read().replace("</", "<\\/")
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
