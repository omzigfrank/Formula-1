"""Fold Friday practice at Yas Marina into the model.

Three things practice tells us, each sized from 2026 data rather than assumed:
  1. Circuit pace: a circuit's FP1 2026/2025 lap-time ratio predicts its race ratio (r = 0.89 over 16
     circuits), so the Yas Marina reference lap is re-estimated from today's FP1.
  2. Driver form: a driver's FP1 gap relative to their usual FP1 gap carries partly into race pace and
     qualifying. The carry-over (beta) and the uncertainty it removes (r) come from 2026 weekends.
  3. Tyres: FP1 best laps set on the Medium are converted to Soft-equivalent with the Soft-Medium gap
     measured in the same session, with track evolution removed."""
import math
from collections import defaultdict
from datetime import datetime

import numpy as np

from . import data, openf1 as o
from . import model as M
from . import weekend as W

YAS = 70
MIN_LAPS = 10   # an FP1 run shorter than this (a stoppage, a problem) says little about pace


def _session(kind):
    return next((s for s in W._sessions(2026) if s["circuit_key"] == YAS and s["session_name"] == kind), None)


def compound_offsets(session_key):
    """Lap-time offsets of MEDIUM and HARD against SOFT in one practice session, track evolution removed."""
    laps = o.get("laps", f"session_key={session_key}")
    comp = {}
    for s in o.get("stints", f"session_key={session_key}"):
        if s.get("lap_start") and s.get("lap_end"):
            for lap in range(s["lap_start"], s["lap_end"] + 1):
                comp[(s["driver_number"], lap)] = s["compound"]
    pb = {}
    for lp in laps:
        t = lp.get("lap_duration")
        if t and not lp.get("is_pit_out_lap"):
            pb[lp["driver_number"]] = min(pb.get(lp["driver_number"], 1e9), t)
    rows = []
    for lp in laps:
        t, c = lp.get("lap_duration"), comp.get((lp["driver_number"], lp["lap_number"]))
        if t and not lp.get("is_pit_out_lap") and c in ("SOFT", "MEDIUM", "HARD") and t <= pb[lp["driver_number"]] * 1.012:
            rows.append((lp["driver_number"], c, datetime.fromisoformat(lp["date_start"]).timestamp(), t))
    if len({r[1] for r in rows}) < 2:
        return {"SOFT": 0.0}, comp, laps
    drivers = sorted({r[0] for r in rows}); t0 = min(r[2] for r in rows)
    X = np.array([[1.0 if d == dd else 0.0 for dd in drivers] + [c == "MEDIUM", c == "HARD", (ts - t0) / 600] for d, c, ts, _ in rows], float)
    b, *_ = np.linalg.lstsq(X, np.array([r[3] for r in rows]), rcond=None)
    return {"SOFT": 0.0, "MEDIUM": float(b[-3]), "HARD": float(b[-2]), "evolution_per_10min": float(b[-1]), "push_laps": len(rows)}, comp, laps


def fp1_today():
    """Today's FP1: each car's best lap converted to Soft-equivalent, as a % gap to the fastest."""
    s = _session("Practice 1")
    if not s:
        return None
    res = o.get("session_result", f"session_key={s['session_key']}")
    if len(res) < 15:
        return None
    off, comp, laps = compound_offsets(s["session_key"])
    drv = {d["driver_number"]: d for d in o.get("drivers", f"session_key={s['session_key']}")}
    n_laps = {x["driver_number"]: x.get("number_of_laps") or 0 for x in res}
    # each car's best is its official classified time (deleted laps, e.g. for track limits, stay in the lap
    # data but not in the classification); the compound is that of the lap matching the official time
    best = {}
    for x in res:
        n, t = x["driver_number"], x.get("duration")
        if not isinstance(t, (int, float)):
            continue
        match = [lp for lp in laps if lp["driver_number"] == n and lp.get("lap_duration") and abs(lp["lap_duration"] - t) < 0.005]
        c = comp.get((n, match[0]["lap_number"]), "SOFT") if match else "SOFT"
        best[n] = (t - off.get(c, 0.0), t, c)
    raw_best = min(x["duration"] for x in res if isinstance(x.get("duration"), (int, float)))
    fast = min(v[0] for v in best.values())
    return dict(session_key=s["session_key"], raw_best=raw_best, offsets=off,
                gap={n: (v[0] - fast) / fast * 100 for n, v in best.items() if n_laps.get(n, 0) >= MIN_LAPS},
                short_run=[drv[n]["name_acronym"] for n in best if n_laps.get(n, 0) < MIN_LAPS and n in drv],
                laps={drv[n]["name_acronym"]: dict(time=v[1], compound=v[2], soft_equiv=round(v[0], 3)) for n, v in best.items() if n in drv},
                drivers={n: drv[n]["name_acronym"] for n in drv}, teams={n: drv[n]["team_name"] for n in drv},
                result=[dict(pos=x.get("position"), code=drv.get(x["driver_number"], {}).get("name_acronym"),
                             team=drv.get(x["driver_number"], {}).get("team_name"), time=x.get("duration"))
                        for x in sorted(res, key=lambda x: x.get("position") or 99)])


def _fp1_history():
    """FP1 % gaps by meeting for 2026 (before Abu Dhabi) and each driver's usual FP1 gap."""
    fp1 = {}
    for s in W._sessions(2026):
        if s["session_name"] == "Practice 1" and s["circuit_key"] != YAS:
            t, g, b, _ = W._best_times(s)
            if len(t) >= 15:
                teams = {d["driver_number"]: d["team_name"] for d in o.get("drivers", f"session_key={s['session_key']}")}
                fp1[s["meeting_key"]] = dict(g=g, best=b, teams=teams, circuit=s["circuit_key"], name=s["circuit_short_name"])
    pool = defaultdict(list)
    for v in fp1.values():
        for n, g in v["g"].items():
            pool[n].append(g)
    return fp1, {n: float(np.median(v)) for n, v in pool.items()}


def _link(xs, ys):
    xs, ys = np.asarray(xs), np.asarray(ys)
    return dict(beta=float(np.polyfit(xs, ys, 1)[0]), r=float(np.corrcoef(xs, ys)[0, 1]), n=int(len(xs)))


def links(model, fp1=None, usual=None):
    """How FP1 over/under-performance carries into race pace, qualifying, FP2 and FP3 (own car and team-mate's)."""
    if fp1 is None:
        fp1, usual = _fp1_history()
    s26 = W._sessions(2026)
    pace = {d["number"]: d["pace"] for d in model["drivers"]}
    quali = {d["number"]: d["quali"] for d in model["drivers"]}
    races = M.completed_races(2026)
    target = {"race": defaultdict(list), "quali": defaultdict(list)}
    for r in races:
        mk, f = r["session"]["meeting_key"], r["fit"]
        if mk not in fp1 or not f:
            continue
        ref = float(np.median(list(f["driver"].values())))
        q = M.quali_for(mk, s26)
        qg = W._best_times(q)[1] if q else {}
        for n, v in f["driver"].items():
            if n in pace:
                target["race"][mk].append((n, (v - ref) / ref * 100 - pace[n]))
        for n, g in qg.items():
            if g is not None and n in quali:
                target["quali"][mk].append((n, g - quali[n]))
    for kind, key in (("Practice 2", "fp2"), ("Practice 3", "fp3")):
        target[key] = defaultdict(list)
        sess = [s for s in s26 if s["session_name"] == kind and s["circuit_key"] != YAS]
        pool = defaultdict(list); per = {}
        for s in sess:
            t, g, _, _ = W._best_times(s)
            if len(t) >= 15:
                per[s["meeting_key"]] = g
                for n, v in g.items():
                    pool[n].append(v)
        usual_k = {n: float(np.median(v)) for n, v in pool.items()}
        for mk, g in per.items():
            for n, v in g.items():
                if n in usual_k:
                    target[key][mk].append((n, v - usual_k[n]))
    out = {}
    for key, per in target.items():
        own_x, own_y, mate_x, mate_y = [], [], [], []
        for mk, rows in per.items():
            a = fp1.get(mk)
            if not a:
                continue
            racers = {n for n, _ in rows}
            res = centred_residuals(a["g"], usual, racers)
            ys = centred({n: y for n, y in rows})
            for n, y in ys.items():
                if n in res:
                    own_x.append(res[n]); own_y.append(y)
                tm = [m for m in res if m != n and a["teams"].get(m) == a["teams"].get(n)]
                if tm:
                    mate_x.append(res[tm[0]]); mate_y.append(y)
        out[key] = dict(own=_link(own_x, own_y), mate=_link(mate_x, mate_y))
    return out


def centred(d, clip=1.5):
    """Clip, then remove the field median, so only relative over/under-performance remains."""
    if not d:
        return {}
    v = {k: float(np.clip(x, -clip, clip)) for k, x in d.items()}
    med = float(np.median(list(v.values())))
    return {k: x - med for k, x in v.items()}


def centred_residuals(gaps, usual, racers):
    """FP1 gap minus usual FP1 gap, for race drivers only, centred on the field median."""
    return centred({n: g - usual[n] for n, g in gaps.items() if n in usual and n in racers and g is not None})


def circuit_ratio(model, fp1_hist, today):
    """Re-estimate the Yas Marina 2026/2025 race lap-time ratio from today's FP1 ratio."""
    fp1_25 = {s["circuit_key"]: W._best_times(s)[2] for s in W._sessions(2025) if s["session_name"] == "Practice 1"}
    race_ratio = {x["circuit"]: x["ratio"] for x in model["circuit"]["car_ratio_circuits"]}
    pts = [(v["best"] / fp1_25[v["circuit"]], race_ratio[v["name"]]) for v in fp1_hist.values()
           if fp1_25.get(v["circuit"]) and v["name"] in race_ratio]
    a = np.array(pts)
    slope, icpt = np.polyfit(a[:, 0], a[:, 1], 1)
    resid = a[:, 1] - (slope * a[:, 0] + icpt)
    yas = today["raw_best"] / fp1_25[YAS]
    return dict(fp1_ratio=float(yas), predicted=float(slope * yas + icpt), resid_sd=float(resid.std()),
                prior=model["circuit"]["car_ratio"], circuits=len(pts), corr=float(np.corrcoef(a.T)[0, 1]),
                slope=float(slope), intercept=float(icpt))


def apply(model, log=print):
    """Return a copy of the model updated with today's FP1, or the model unchanged if FP1 has not been run."""
    import copy
    today = fp1_today()
    if not today:
        return model, None
    m = copy.deepcopy(model)
    fp1_hist, usual = _fp1_history()
    lk = links(m, fp1_hist, usual)
    cr = circuit_ratio(m, fp1_hist, today)
    c = m["circuit"]
    c["ref_lap_before_fp1"], c["car_ratio_before_fp1"] = c["ref_lap"], c["car_ratio"]
    c["car_ratio"] = cr["predicted"]
    c["ref_lap"] = c["ref_lap_2025"] * cr["predicted"]
    shifts = []
    gap, teams = today["gap"], today["teams"]
    racers = {d["number"] for d in m["drivers"]}
    res = centred_residuals(gap, usual, racers)       # reserves' laps are left out
    for d in m["drivers"]:
        n = d["number"]
        if n in res:
            x, src = res[n], "own"
        else:   # a reserve drove this car: use the team-mate's run, if the team-mate drove
            tm = [k for k in res if k != n and teams.get(k) == d["team"]]
            x, src = (res[tm[0]], "mate") if tm else (0.0, "none")
        dr = lk["race"][src]["beta"] * x if src != "none" else 0.0
        dq = lk["quali"][src]["beta"] * x if src != "none" else 0.0
        d["pace_before_fp1"], d["quali_before_fp1"] = d["pace"], d["quali"]
        d["pace"] += dr; d["quali"] += dq
        d["fp1"] = dict(gap=gap.get(n), usual=usual.get(n), resid=x, source=src, race_shift=dr, quali_shift=dq)
        shifts.append((d["code"], src, round(x, 2), round(dr, 3), round(dq, 3)))
    # information gained shrinks weekend-form uncertainty
    fr = math.sqrt(1 - lk["race"]["own"]["r"] ** 2); fq = math.sqrt(1 - lk["quali"]["own"]["r"] ** 2)
    m["form"] = {k: v * fr for k, v in m["form"].items()}
    m["quali_form"] = {k: v * fq for k, v in m["quali_form"].items()}
    m["practice_update"] = dict(fp1=today, links=lk, circuit=cr, form_scale=dict(race=fr, quali=fq), shifts=shifts)
    log(f"FP1 folded in: ref lap {c['ref_lap_before_fp1']:.3f}s -> {c['ref_lap']:.3f}s (ratio {cr['prior']:.4f} -> {cr['predicted']:.4f}); "
        f"race beta {lk['race']['own']['beta']:.2f}, quali beta {lk['quali']['own']['beta']:.2f}; Medium vs Soft {today['offsets'].get('MEDIUM', 0):.3f}s")
    return m, m["practice_update"]


if __name__ == "__main__":
    import json
    from .run import MODEL
    with open(MODEL) as f:
        mm = json.load(f)
    m2, pu = apply(mm)
    if pu:
        for k, v in pu["links"].items():
            print(k, v)
        print(pu["circuit"])
        for s in pu["shifts"]:
            print(s)
