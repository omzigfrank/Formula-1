"""Projection ledger: what was projected for each session before it started, and how far off it was.

A session's projection keeps being overwritten by each re-run until the session starts; from then on it is
frozen, so every session is scored against the last projection published before it."""
import json
import math
import os
from datetime import datetime, timezone

import numpy as np

from . import openf1 as o
from . import weekend as W

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "ledger.json")
YAS = 70
SESSIONS = ["Practice 1", "Practice 2", "Practice 3", "Qualifying", "Race"]


def _now():
    return datetime.now(timezone.utc)


def _load():
    if os.path.exists(OUT):
        with open(OUT) as f:
            return json.load(f)
    return {"sessions": {}}


def _session(kind):
    return next((s for s in W._sessions(2026) if s["circuit_key"] == YAS and s["session_name"] == kind), None)


def snapshot(published_at=None, log=print):
    """Record the current projection of every session that has not started yet."""
    led = _load()
    with open(os.path.join(ROOT, "data", "weekend.json")) as f:
        wk = {s["kind"]: s for s in json.load(f)["sessions"]}
    with open(os.path.join(ROOT, "data", "simulation.json")) as f:
        sim = json.load(f)
    codes = [d["code"] for d in sim["drivers"]]
    mc = sim["mc"]
    stamp = published_at or _now().isoformat(timespec="seconds")
    for kind in SESSIONS:
        s = _session(kind)
        if not s:
            continue
        e = led["sessions"].get(kind)
        if e and e.get("frozen"):
            continue
        if _now() >= datetime.fromisoformat(s["date_start"]):
            if e:
                e["frozen"] = True
            continue
        if kind == "Race":
            proj = dict(
                win={c: mc["win"][i] for i, c in enumerate(codes)}, mean_pos={c: mc["mean_pos"][i] for i, c in enumerate(codes)},
                time=mc["t_win"]["median"], time_lo=mc["t_win"]["p10"], time_hi=mc["t_win"]["p90"], range_kind="10th to 90th percentile",
                p_sc=mc["p_sc"], sc_dist=mc["sc_dist"], p_vsc=mc["p_vsc"], p_red=mc["p_red"], classified=mc["classified"])
        else:
            w = wk[kind]
            odds = {x["code"]: x["p"] for x in w["odds"]}
            extra = {}
            if kind == "Qualifying" and sim.get("grid_source") != "qualifying":
                odds = {c: mc["pole"][i] for i, c in enumerate(codes)}   # what the page shows
                if mc.get("quali"):
                    qq = mc["quali"]
                    odds = {c: qq["pole"][i] for i, c in enumerate(codes)}   # the qualifying simulation's own pole odds
                    extra = dict(q3={c: qq["q3"][i] for i, c in enumerate(codes)}, q1_out={c: qq["q1_out"][i] for i, c in enumerate(codes)},
                                 mean_grid={c: qq["mean"][i] for i, c in enumerate(codes)}, front={c: qq["front"][i] for i, c in enumerate(codes)})
            proj = dict(fastest=odds, gap=w.get("gap_all") or {x["code"]: x["gap"] for x in w["odds"]}, excluded=w.get("excluded", []),
                        time=w["time"], time_lo=w["time_lo"], time_hi=w["time_hi"], range_kind=w.get("range_kind", "middle half"), **extra)
        led["sessions"][kind] = dict(kind=kind, start_utc=s["date_start"], session_key=s["session_key"], published_at=stamp,
                                     frozen=False, projection=proj)
        log(f"ledger: {kind} projection recorded ({stamp})")
    with open(OUT, "w") as f:
        json.dump(led, f, indent=1)
    return led


def add_note(after, text):
    """Record what was changed in the model after a session (shown in the scorecard)."""
    led = _load()
    notes = led.setdefault("notes", [])
    notes[:] = [n for n in notes if not (n["after"] == after and n["text"] == text)]
    notes.append(dict(after=after, text=text, at=_now().isoformat(timespec="seconds")))
    with open(OUT, "w") as f:
        json.dump(led, f, indent=1)


def _spearman(a, b):
    ks = [k for k in a if k in b]
    if len(ks) < 3:
        return None
    ra = {k: r for r, k in enumerate(sorted(ks, key=lambda k: a[k]))}
    rb = {k: r for r, k in enumerate(sorted(ks, key=lambda k: b[k]))}
    return float(np.corrcoef([ra[k] for k in ks], [rb[k] for k in ks])[0, 1])


def score(log=print):
    """Attach actual results and error measures to every frozen session that has a result."""
    led = _load()
    with open(os.path.join(ROOT, "data", "simulation.json")) as f:
        racers = {d["code"] for d in json.load(f)["drivers"]}
    for kind, e in led["sessions"].items():
        s = _session(kind)
        if not s or _now() < datetime.fromisoformat(s["date_start"]):
            continue
        e["frozen"] = True
        res = o.get("session_result", f"session_key={s['session_key']}", refresh=not e.get("actual"))
        if len(res) < 15:
            continue
        drv = {d["driver_number"]: d["name_acronym"] for d in o.get("drivers", f"session_key={s['session_key']}")}
        p = e["projection"]
        if kind == "Race":
            e["actual"] = _score_race(s, res, drv, p, racers)
            continue
        times, gaps, best, top = W._best_times(s)
        a_gap = {drv[n]: g for n, g in gaps.items() if n in drv and g is not None}
        a_time = {drv[n]: t for n, t in times.items() if n in drv}
        ran = [c for c in a_gap if c in racers and c in p["gap"]]
        top_c = drv.get(top)
        # centre both on the field median so only relative pace is compared
        pm = float(np.median([p["gap"][c] for c in ran])); am = float(np.median([a_gap[c] for c in ran]))
        err = {c: ((a_gap[c] - am) - (p["gap"][c] - pm)) / 100 * best for c in ran}   # seconds, + = slower than projected
        prank = {c: r + 1 for r, c in enumerate(sorted(ran, key=lambda c: p["gap"][c]))}
        arank = {c: r + 1 for r, c in enumerate(sorted(ran, key=lambda c: a_gap[c]))}
        if kind == "Qualifying":   # knockout: the classification, not the last segment's gap, decides the order
            off = {drv[x["driver_number"]]: x["position"] for x in res if isinstance(x.get("position"), int) and x["driver_number"] in drv}
            arank = {c: r + 1 for r, c in enumerate(sorted(ran, key=lambda c: off.get(c, 99)))}
            if p.get("mean_grid"):
                prank = {c: r + 1 for r, c in enumerate(sorted(ran, key=lambda c: p["mean_grid"].get(c, 99)))}
        within = p["time_lo"] <= best <= p["time_hi"]
        e["actual"] = dict(
            best=best, fastest=top_c, time_error=best - p["time"], within_range=within,
            p_actual_fastest=p["fastest"].get(top_c, 0.0), favourite=max(p["fastest"], key=p["fastest"].get),
            rank_corr=_spearman(p["gap"], {c: a_gap[c] for c in ran}) if kind != "Qualifying" else _spearman({c: prank[c] for c in ran}, {c: arank[c] for c in ran}),
            mean_pos_error=float(np.mean([abs(prank[c] - arank[c]) for c in ran])),
            gap_mae=float(np.median([abs(v) for v in err.values()])),
            drivers=[dict(code=c, proj_pos=prank[c], pos=arank[c], err=round(err[c], 3), time=a_time.get(c)) for c in sorted(ran, key=lambda c: arank[c])],
            reserves=[dict(code=drv[n], time=t) for n, t in sorted(times.items(), key=lambda kv: kv[1]) if n in drv and drv[n] not in racers],
            scored_at=_now().isoformat(timespec="seconds"))
        if kind == "Qualifying" and p.get("q3"):
            pos = {drv[x["driver_number"]]: x["position"] for x in res if x.get("position") and x["driver_number"] in drv}
            cs = [c for c in p["q3"] if c in pos]
            o3 = np.array([1.0 if pos[c] <= 10 else 0.0 for c in cs]); p3 = np.array([p["q3"][c] for c in cs])
            o1 = np.array([1.0 if pos[c] > len(pos) - 6 else 0.0 for c in cs]); p1 = np.array([p["q1_out"][c] for c in cs])
            e["actual"]["knockout"] = dict(
                q3_brier=float(np.mean((p3 - o3) ** 2)), q3_brier_base=float(np.mean((10 / len(cs) - o3) ** 2)),
                q1_brier=float(np.mean((p1 - o1) ** 2)), q1_brier_base=float(np.mean((6 / len(cs) - o1) ** 2)),
                q3_hits=int(sum(1 for c in cs if pos[c] <= 10 and p["q3"][c] >= 0.5)), q3_called=int(sum(1 for c in cs if p["q3"][c] >= 0.5)),
                grid_rank_corr=_spearman(p["mean_grid"], {c: pos[c] for c in cs}),
                front_row_p=[p["front"].get(c, 0.0) for c in cs if pos[c] <= 2])
        log(f"ledger: {kind} scored: best {best:.3f} vs {p['time']:.3f} ({best - p['time']:+.3f}s), fastest {top_c} "
            f"(given {e['actual']['p_actual_fastest']:.0%}), rank corr {e['actual']['rank_corr']:.2f}")
    with open(OUT, "w") as f:
        json.dump(led, f, indent=1)
    return led


def _score_race(s, res, drv, p, racers):
    order = [drv[x["driver_number"]] for x in sorted(res, key=lambda x: x.get("position") or 99) if x["driver_number"] in drv]
    win = order[0]
    durs = [x.get("duration") for x in res if x.get("position") == 1]
    t_win = durs[0] if durs and isinstance(durs[0], (int, float)) else None
    from . import data as D
    ne = D.neutralisations(s["session_key"])
    n_cls = sum(1 for x in res if not x.get("dns") and not x.get("dsq") and (x.get("number_of_laps") or 0) >= 52)
    pos = {c: i + 1 for i, c in enumerate(order) if c in racers}
    return dict(winner=win, p_actual_winner=p["win"].get(win, 0.0), favourite=max(p["win"], key=p["win"].get),
                time=t_win, time_error=(t_win - p["time"]) if t_win else None,
                within_range=(p["time_lo"] <= t_win <= p["time_hi"]) if t_win else None,
                sc=sum(e["kind"] == "SC" for e in ne), vsc=sum(e["kind"] == "VSC" for e in ne), red=sum(e["kind"] == "RED" for e in ne),
                p_sc_given=p["p_sc"], classified=n_cls, rank_corr=_spearman(p["mean_pos"], pos),
                drivers=[dict(code=c, proj=round(p["mean_pos"][c], 1), pos=pos[c]) for c in order if c in pos],
                scored_at=_now().isoformat(timespec="seconds"))


if __name__ == "__main__":
    snapshot()
    score()
