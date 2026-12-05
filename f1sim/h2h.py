"""Team-mate head-to-heads: which driver of each team sets the faster best lap in a session.

Each projection averages two estimates, both measured on 2026 data:
  (a) the session model (season pace for that session type plus this weekend's practice, as in weekend.py),
      pulled toward 50% by the shrink factor that best calibrated it on 2026 sessions of that type;
  (b) a model-free rate: how often the faster team-mate in the latest session also won the target session,
      by size of the margin; or, if one of them did not drive it, how often the driver who sat out won.
Projections are frozen at session start in data/ledger.json and scored once the session is run."""
import json
import math
import os
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np

from . import ledger as LG
from . import openf1 as o
from . import practice
from . import weekend as W

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAL = os.path.join(ROOT, "data", "h2h_calibration.json")
YAS = 70
KINDS = ["Practice 1", "Practice 2", "Practice 3", "Qualifying"]
BINS = [(0.0, 0.1), (0.1, 0.6), (0.6, 99.0)]     # FP margin between team-mates, % of lap time
PRIOR_N = 10   # small bins are pulled toward 50% as if they had 10 extra coin-flip pairs
Phi = lambda z: 0.5 * (1 + math.erf(z / math.sqrt(2)))


def _history(kind):
    out = {}
    for s in W._sessions(2026):
        if s["session_name"] == kind and s["circuit_key"] != YAS and s["date_start"] < "2026-12-04":
            t, g, b, top = W._best_times(s)
            if len(t) >= 15:
                teams = {d["driver_number"]: d["team_name"] for d in o.get("drivers", f"session_key={s['session_key']}")}
                out[s["meeting_key"]] = dict(t=t, g=g, teams=teams, date=s["date_start"])
    return out


def _pairs(teams, present):
    by = defaultdict(list)
    for n, t in teams.items():
        by[t].append(n)
    return [tuple(v) for v in by.values() if len(v) == 2 and all(x in present for x in v)]


def model_free(base, target):
    """2026 rates: the faster team-mate in `base` also faster in `target`, by margin; sit-out driver's win rate."""
    hb, ht = _history(base), _history(target)
    bins = {b: [0, 0] for b in BINS}
    sit = [0, 0]
    for mk, x in ht.items():
        y = hb.get(mk)
        if not y:
            continue
        for a, b in _pairs(x["teams"], x["t"]):
            if a in y["t"] and b in y["t"]:
                w, l = (a, b) if y["t"][a] < y["t"][b] else (b, a)
                m = (y["t"][l] - y["t"][w]) / y["t"][w] * 100
                k = next(bb for bb in BINS if bb[0] <= m < bb[1])
                bins[k][0] += x["t"][w] < x["t"][l]; bins[k][1] += 1
            elif (a in y["t"]) != (b in y["t"]):
                out_ = a if a not in y["t"] else b
                other = b if out_ == a else a
                sit[0] += x["t"][out_] < x["t"][other]; sit[1] += 1
    rate = lambda w, n: (w + PRIOR_N * 0.5) / (n + PRIOR_N)
    return dict(bins=[dict(lo=lo, hi=hi, won=int(w), n=n, rate=rate(w, n)) for (lo, hi), (w, n) in bins.items()],
                sit_out=dict(won=int(sit[0]), n=sit[1], rate=rate(sit[0], sit[1])))


def calibrate_shrink(kind):
    """Walk-forward on 2026 sessions of this type: the session model's team-mate probabilities are too confident;
    find the pull toward 50% that minimizes log loss."""
    done = sorted(_history(kind).values(), key=lambda x: x["date"])
    rows = []
    for i in range(4, len(done)):
        obs = defaultdict(list)
        for j, x in enumerate(done[:i]):
            for n, v in x["g"].items():
                if v is not None:
                    obs[n].append((j, v))
        x = done[i]
        ent = {n: t for n, t in x["teams"].items() if n in x["t"]}
        mu, tsd, dsd = W._fit(obs, [d["teams"] for d in done[:i]], i, ent, 1.0 if kind == "Qualifying" else 1.2)
        for a, b in _pairs(ent, x["t"]):
            p = Phi((mu[b] - mu[a]) / (math.sqrt(2) * dsd))
            rows.append((p, x["t"][a] < x["t"][b]))
    p, y = np.array(rows).T
    best = None
    for c in np.arange(0.2, 1.01, 0.05):
        q = np.clip(0.5 + c * (p - 0.5), 1e-6, 1 - 1e-6)
        ll = -float(np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))
        if best is None or ll < best[1]:
            best = (float(round(c, 2)), ll)
    return dict(shrink=best[0], log_loss=best[1], coin_flip=math.log(2), pairs=len(rows))


def calibration():
    if os.path.exists(CAL):
        with open(CAL) as f:
            return json.load(f)
    cal = {k: calibrate_shrink(k) for k in ["Practice 2", "Practice 3", "Qualifying"]}
    with open(CAL, "w") as f:
        json.dump(cal, f, indent=1)
    return cal


def project(target):
    """Head-to-head projections for every team in `target`, using everything run so far this weekend."""
    with open(os.path.join(ROOT, "data", "weekend.json")) as f:
        wk = {s["kind"]: s for s in json.load(f)["sessions"]}
    with open(os.path.join(ROOT, "data", "simulation.json")) as f:
        drivers = json.load(f)["drivers"]
    team = {d["code"]: d["team"] for d in drivers}
    s = wk[target]
    mu, dsd = s["gap_all"], s["driver_sd"]
    shrink = calibration()[target]["shrink"]
    done = [k for k in KINDS[:KINDS.index(target)] if practice.session_today(k)]
    today = {k: practice.session_today(k) for k in done}
    rates = {k: model_free(k, target) for k in done}
    base = done[-1] if done else None
    out = []
    by = defaultdict(list)
    for c, t in team.items():
        by[t].append(c)
    for t, (a, b) in ((t, sorted(v)) for t, v in by.items() if len(v) == 2):
        pm = Phi((mu[b] - mu[a]) / (math.sqrt(2) * dsd))
        pm_s = 0.5 + shrink * (pm - 0.5)
        basis, pf = "model only", None
        full = lambda k, c: c in today[k]["laps"] and c not in today[k]["short_run"]
        both = [k for k in done if full(k, a) and full(k, b)]
        if both:
            k = both[-1]                     # latest session in which both team-mates had a full run
            laps = today[k]["laps"]
            ta, tb = laps[a]["soft_equiv"], laps[b]["soft_equiv"]
            m = abs(ta - tb) / min(ta, tb) * 100
            r = next(x for x in rates[k]["bins"] if x["lo"] <= m < x["hi"])
            pf = r["rate"] if ta < tb else 1 - r["rate"]
            lab = k.replace("Practice ", "FP")
            basis = f"{a if ta < tb else b} {abs(ta - tb):.3f}s quicker in {lab} ({r['won']} of {r['n']} repeated at that margin)"
            if k != base:
                miss = [c for c in (a, b) if not full(base, c)]
                basis += f"; {', '.join(miss)} had no full run in {base.replace('Practice ', 'FP')}"
        elif base and (full(base, a) != full(base, b)):
            out_ = a if not full(base, a) else b
            sr = rates[base]["sit_out"]
            pf = sr["rate"] if out_ == a else 1 - sr["rate"]
            basis = f"{out_} had no full run in {base.replace('Practice ', 'FP')} (such drivers won {sr['won']} of {sr['n']})"
        p = pm_s if pf is None else (pm_s + pf) / 2
        fav, dog = (a, b) if p >= 0.5 else (b, a)
        out.append(dict(team=t, pick=fav, other=dog, p=round(max(p, 1 - p), 3), model=round(pm_s if fav == a else 1 - pm_s, 3),
                        free=None if pf is None else round(pf if fav == a else 1 - pf, 3), basis=basis))
    out.sort(key=lambda x: -x["p"])
    return dict(target=target, base=base, shrink=shrink, rates=rates.get(base), pairs=out)


def record(proj, published_at=None):
    """Store a head-to-head projection in the ledger unless the session has started."""
    led = LG._load()
    s = LG._session(proj["target"])
    h = led.setdefault("h2h", {})
    e = h.get(proj["target"])
    if e and e.get("frozen"):
        return led
    if datetime.now(timezone.utc) >= datetime.fromisoformat(s["date_start"]):
        if e:
            e["frozen"] = True
        with open(LG.OUT, "w") as f:
            json.dump(led, f, indent=1)
        return led
    h[proj["target"]] = dict(published_at=published_at or datetime.now(timezone.utc).isoformat(timespec="seconds"),
                             frozen=False, base=proj["base"], pairs=proj["pairs"])
    with open(LG.OUT, "w") as f:
        json.dump(led, f, indent=1)
    return led


def score():
    """Score every frozen head-to-head projection whose session has a result."""
    led = LG._load()
    for kind, e in led.get("h2h", {}).items():
        s = LG._session(kind)
        if datetime.now(timezone.utc) < datetime.fromisoformat(s["date_start"]):
            continue
        e["frozen"] = True
        res = o.get("session_result", f"session_key={s['session_key']}")
        if len(res) < 15:
            continue
        drv = {d["driver_number"]: d["name_acronym"] for d in o.get("drivers", f"session_key={s['session_key']}")}
        t = {drv[n]: v for n, v in W._best_times(s)[0].items() if n in drv}
        if kind == "Qualifying":   # knockout: who qualified ahead is decided by the classification, not by last-segment times
            pos = {drv[x["driver_number"]]: x["position"] for x in res if isinstance(x.get("position"), int) and x["driver_number"] in drv}
            t = {c: 80.0 + pos[c] * 0.001 for c in pos} | {c: v for c, v in t.items() if c not in pos}
        hits, brier, n = 0, 0.0, 0
        for pr in e["pairs"]:
            if pr["pick"] in t and pr["other"] in t:
                won = t[pr["pick"]] < t[pr["other"]]
                pr["result"] = dict(won=bool(won), pick_time=t[pr["pick"]], other_time=t[pr["other"]])
                if kind == "Qualifying":
                    pr["result"] = dict(won=bool(won), pick_pos=pos.get(pr["pick"]), other_pos=pos.get(pr["other"]))
                hits += won; brier += (pr["p"] - won) ** 2; n += 1
            else:
                pr["result"] = dict(won=None, note="one of them set no time")
        e["score"] = dict(hits=int(hits), n=n, brier=brier / n if n else None, coin_flip_brier=0.25,
                          expected_hits=float(sum(p["p"] for p in e["pairs"] if p.get("result", {}).get("won") is not None)))
    with open(LG.OUT, "w") as f:
        json.dump(led, f, indent=1)
    return led


if __name__ == "__main__":
    import sys
    for k in sys.argv[1:] or ["Practice 3"]:
        pj = project(k)
        print(k, "base", pj["base"], "shrink", pj["shrink"])
        for p in pj["pairs"]:
            print(f"  {p['pick']} over {p['other']}: {p['p']:.0%}  (model {p['model']}, model-free {p['free']}; {p['basis']})")
