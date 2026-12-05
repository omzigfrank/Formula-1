"""Fold this weekend's practice sessions (FP1, FP2, FP3) at Yas Marina into the model.

Three things practice tells us, each sized from 2026 data rather than assumed:
  1. Circuit pace: a circuit's practice 2026/2025 lap-time ratio predicts its race ratio, so the Yas Marina
     reference lap is re-estimated from the practice session whose ratio has tracked the race best.
  2. Driver form: a driver's gap in a session, relative to their usual gap in that session type and centred on
     the field, carries partly into later sessions, qualifying and race pace. The weights come from a
     regression over 2026 weekends on the sessions run so far; the share of variance they explain shrinks
     the weekend-form uncertainty.
  3. Tyres: best laps set on the Medium or Hard are converted to Soft-equivalent with the gaps measured in the
     same session, with track evolution removed. Best laps are the official classified times."""
import copy
import math
from collections import defaultdict
from datetime import datetime

import numpy as np

from . import openf1 as o
from . import model as M
from . import season
from . import weekend as W

YAS = 70
MIN_LAPS = 10   # a run shorter than this (a stoppage, a problem) says little about pace
PRACTICE = ["Practice 1", "Practice 2", "Practice 3"]
SHORT = {"Practice 1": "fp1", "Practice 2": "fp2", "Practice 3": "fp3"}
ORDER = {"Practice 1": 1, "Practice 2": 2, "Practice 3": 3, "Qualifying": 4, "Race": 5}
TARGET_KIND = {"fp2": "Practice 2", "fp3": "Practice 3", "quali": "Qualifying", "race": "Race"}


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
    used = {r[1] for r in rows}
    if len(used) < 2 or "SOFT" not in used:
        return {"SOFT": 0.0}, comp, laps
    drivers = sorted({r[0] for r in rows}); t0 = min(r[2] for r in rows)
    X = np.array([[1.0 if d == dd else 0.0 for dd in drivers] + [c == "MEDIUM", c == "HARD", (ts - t0) / 600] for d, c, ts, _ in rows], float)
    b, *_ = np.linalg.lstsq(X, np.array([r[3] for r in rows]), rcond=None)
    out = {"SOFT": 0.0, "evolution_per_10min": float(b[-1]), "push_laps": len(rows)}
    if "MEDIUM" in used:
        out["MEDIUM"] = float(b[-3])
    if "HARD" in used:
        out["HARD"] = float(b[-2])
    return out, comp, laps


def session_today(kind):
    """One of this weekend's practice sessions: each car's official best lap, converted to Soft-equivalent,
    as a % gap to the fastest. None if the session has no result yet."""
    s = _session(kind)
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
    if not best:
        return None
    raw_best = min(v[1] for v in best.values())
    fast = min(v[0] for v in best.values())
    return dict(kind=kind, session_key=s["session_key"], raw_best=raw_best, offsets=off,
                gap={n: (v[0] - fast) / fast * 100 for n, v in best.items() if n_laps.get(n, 0) >= MIN_LAPS},
                short_run=[drv[n]["name_acronym"] for n in best if n_laps.get(n, 0) < MIN_LAPS and n in drv],
                laps={drv[n]["name_acronym"]: dict(time=v[1], compound=v[2], soft_equiv=round(v[0], 3)) for n, v in best.items() if n in drv},
                drivers={n: drv[n]["name_acronym"] for n in drv}, teams={n: drv[n]["team_name"] for n in drv},
                result=[dict(pos=x.get("position"), code=drv.get(x["driver_number"], {}).get("name_acronym"),
                             team=drv.get(x["driver_number"], {}).get("team_name"), time=x.get("duration"))
                        for x in sorted(res, key=lambda x: x.get("position") or 99)])


def fp1_today():
    return session_today("Practice 1")


def _history(kind):
    """2026 sessions of one type (Abu Dhabi excluded): % gaps by meeting, and each driver's usual gap."""
    per = {}
    for s in W._sessions(2026):
        if s["session_name"] == kind and s["circuit_key"] != YAS:
            t, g, b, _ = W._best_times(s)
            if len(t) >= 15:
                teams = {d["driver_number"]: d["team_name"] for d in o.get("drivers", f"session_key={s['session_key']}")}
                per[s["meeting_key"]] = dict(g=g, best=b, teams=teams, circuit=s["circuit_key"], name=s["circuit_short_name"])
    pool = defaultdict(list)
    for v in per.values():
        for n, g in v["g"].items():
            if g is not None:
                pool[n].append(g)
    return per, {n: float(np.median(v)) for n, v in pool.items()}


def _fp1_history():
    return _history("Practice 1")


def centred(d, clip=1.5):
    """Clip, then remove the field median, so only relative over/under-performance remains."""
    if not d:
        return {}
    v = {k: float(np.clip(x, -clip, clip)) for k, x in d.items()}
    med = float(np.median(list(v.values())))
    return {k: x - med for k, x in v.items()}


def centred_residuals(gaps, usual, racers):
    """Gap minus the driver's usual gap in this session type, race drivers only, centred on the field median."""
    return centred({n: g - usual[n] for n, g in gaps.items() if n in usual and n in racers and g is not None})


def _targets(model):
    """Centred over/under-performance by meeting for each thing practice is used to predict."""
    s26 = W._sessions(2026)
    pace = {d["number"]: d["pace"] for d in model["drivers"]}
    quali = {d["number"]: d["quali"] for d in model["drivers"]}
    tgt = {"race": {}, "quali": {}}
    for r in M.completed_races(2026):
        mk, f = r["session"]["meeting_key"], r["fit"]
        if f:
            ref = float(np.median(list(f["driver"].values())))
            tgt["race"][mk] = centred({n: (v - ref) / ref * 100 - pace[n] for n, v in f["driver"].items() if n in pace})
        q = M.quali_for(mk, s26)
        if q:
            qg = W._best_times(q)[1]
            tgt["quali"][mk] = centred({n: g - quali[n] for n, g in qg.items() if g is not None and n in quali})
    for kind in ("Practice 2", "Practice 3"):
        per, usual = _history(kind)
        tgt[SHORT[kind]] = {mk: centred({n: g - usual[n] for n, g in v["g"].items() if g is not None and n in usual}) for mk, v in per.items()}
    return tgt


def long_run_residuals(kinds):
    """meeting -> each driver's long-run pace in the practice sessions run so far, against that driver's usual
    long-run pace this season, centred on the field. Also returns the combined long runs by meeting."""
    wl = season.weekend_long_runs(tuple(kinds))
    yas_mk = _session(kinds[0])["meeting_key"]
    pool = defaultdict(list)
    for mk, w in wl.items():
        if mk != yas_mk:
            for n, v in w["delta"].items():
                pool[n].append(v)
    usual = {n: float(np.median(v)) for n, v in pool.items()}
    return {mk: centred({n: v - usual[n] for n, v in w["delta"].items() if n in usual}) for mk, w in wl.items()}, wl, yas_mk


def long_run_stage(rows, lr_res):
    """Second step of the race link: what is left of race form after the best-lap link, regressed on the
    weekend's long-run residual. Kept only if it predicts weekends it was not fitted on (leave one weekend out)."""
    pts = [(mk, lr_res[mk][n], e) for mk, n, e in rows if n in lr_res.get(mk, {})]
    out = dict(slope=0.0, used=False, n=len(pts), weekends=len({p[0] for p in pts}))
    if len(pts) < 60:
        return out
    mks = np.array([p[0] for p in pts]); x = np.array([p[1] for p in pts]); y = np.array([p[2] for p in pts])
    slope = float((x * y).sum() / (x * x).sum())
    sse0 = sse1 = 0.0
    for mk in set(mks.tolist()):
        tr = mks != mk
        b = (x[tr] * y[tr]).sum() / (x[tr] ** 2).sum()
        sse0 += float((y[~tr] ** 2).sum()); sse1 += float(((y[~tr] - b * x[~tr]) ** 2).sum())
    used = bool(sse1 < sse0 and slope > 0)
    out.update(slope=slope if used else 0.0, fitted_slope=slope, used=used, corr=float(np.corrcoef(x, y)[0, 1]),
               out_of_sample_gain=1 - sse1 / sse0)
    return out


def tyre_from_long_runs(m, wl, yas_mk):
    """Tire wear at Yas Marina from this weekend's long runs. Across 2026 weekends the lap-time slope inside a
    race stint (wear plus fuel burn) is regressed on the slope inside that weekend's practice long runs; the
    Yas Marina long runs then give a wear estimate, which is averaged with the estimate from last year's race
    in proportion to how well each has predicted this season."""
    pts = []
    for r in M.completed_races(2026):
        f, mk = r["fit"], r["session"]["meeting_key"]
        if not f or mk not in wl:
            continue
        ref = float(np.median(list(f["driver"].values())))
        for c, (sl, nl) in wl[mk]["slope"].items():
            if c in f["deg"] and nl >= 30:
                pts.append((sl / wl[mk]["ref"] * 100, (f["fuel"] + f["deg"][c]) / ref * 100, c, r["session"]["circuit_short_name"]))
    out = dict(pairs=len(pts), used=False, compounds={})
    if len(pts) < 10 or yas_mk not in wl:
        return out
    a = np.array([(p[0], p[1]) for p in pts])
    b, a0 = np.polyfit(a[:, 0], a[:, 1], 1)
    resid_sd = float((a[:, 1] - (b * a[:, 0] + a0)).std())
    out.update(slope=float(b), intercept=float(a0), resid_sd=resid_sd, corr=float(np.corrcoef(a.T)[0, 1]))
    if b <= 0:
        return out
    c_ = m["circuit"]
    fuel_lap = c_["fuel_total_pct"] / c_["laps"]
    for c in ("MEDIUM", "HARD"):
        sl, nl = wl[yas_mk]["slope"].get(c, (None, 0))
        t = c_["tyre"][c]
        if sl is None or nl < 20:
            out["compounds"][c] = dict(laps=int(nl), used=False)
            continue
        fp = float(b * sl / wl[yas_mk]["ref"] * 100 + a0 - fuel_lap)
        s0 = t.get("prior_resid_sd") or resid_sd
        wgt = s0 ** 2 / (s0 ** 2 + resid_sd ** 2)
        lo, hi = sorted((0.5 * t["yas25_deg_pct"], 2.0 * t["yas25_deg_pct"]))
        post = float(np.clip(t["deg_pct"] + wgt * (fp - t["deg_pct"]), lo, hi))
        out["compounds"][c] = dict(laps=int(nl), long_run_slope_s=float(sl), from_practice=fp, before=t["deg_pct"], weight=float(wgt), after=post, used=True)
        t["deg_pct_before_practice"], t["deg_pct"] = t["deg_pct"], post
        out["used"] = True
    return out


def fit_links(model, kinds, hist, lr_res=None):
    """Regression weights from this weekend's practice residuals to each later target, fitted on 2026 weekends.

    hist: kind -> (per-meeting history, usual gaps). Returns target -> dict(sessions, coef, r2, n), plus the
    slope used to stand in for a driver who did not drive a session (own residual on team-mate's)."""
    tgt = _targets(model)
    racers_by_mk = {}
    res = {}
    for kind in kinds:
        per, usual = hist[kind]
        res[kind] = {}
        for mk, v in per.items():
            res[kind][mk] = centred_residuals(v["g"], usual, set(v["g"]))
            racers_by_mk.setdefault(mk, v["teams"])
    impute = {}
    for kind in kinds:
        xs, ys = [], []
        for mk, rr in res[kind].items():
            teams = hist[kind][0][mk]["teams"]
            for n, v in rr.items():
                tm = [m for m in rr if m != n and teams.get(m) == teams.get(n)]
                if tm:
                    xs.append(rr[tm[0]]); ys.append(v)
        impute[kind] = float(np.polyfit(xs, ys, 1)[0]) if len(xs) > 20 else 0.0
    out = {}
    for key, per in tgt.items():
        used = [k for k in kinds if ORDER[k] < ORDER[TARGET_KIND[key]]]
        if not used:
            continue
        X, y, rows = [], [], []
        for mk, ys in per.items():
            if not all(mk in res[k] for k in used):
                continue
            for n, v in ys.items():
                if all(n in res[k][mk] for k in used):
                    X.append([res[k][mk][n] for k in used]); y.append(v); rows.append((mk, n))
        X, y = np.array(X), np.array(y)
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        e = y - X @ coef
        r2 = 1 - float((e ** 2).sum() / (y ** 2).sum())
        out[key] = dict(sessions=used, coef=[float(c) for c in coef], r2=max(r2, 0.0), n=int(len(y)))
        if key == "race" and lr_res is not None:
            st = long_run_stage([(mk, n, float(v)) for (mk, n), v in zip(rows, e)], lr_res)
            if st["used"]:
                e2 = np.array([v - st["slope"] * lr_res.get(mk, {}).get(n, 0.0) for (mk, n), v in zip(rows, e)])
                st["r2_before"] = out[key]["r2"]
                out[key]["r2"] = max(1 - float((e2 ** 2).sum() / (y ** 2).sum()), out[key]["r2"])
            out[key]["long_run"] = st
    return out, impute


def circuit_ratio(model, kinds, hist, today):
    """Re-estimate the Yas Marina 2026/2025 race lap-time ratio from this weekend's practice. For each session
    run so far, the race ratio is regressed on that session's ratio across 2026 circuits; the session whose
    ratio has tracked the race most closely is used."""
    race_ratio = {x["circuit"]: x["ratio"] for x in model["circuit"]["car_ratio_circuits"]}
    by = {}
    for kind in kinds:
        b25 = {s["circuit_key"]: W._best_times(s)[2] for s in W._sessions(2025) if s["session_name"] == kind}
        if not b25.get(YAS):
            continue
        pts = [(v["best"] / b25[v["circuit"]], race_ratio[v["name"]]) for v in hist[kind][0].values()
               if b25.get(v["circuit"]) and v["name"] in race_ratio]
        if len(pts) < 8:
            continue
        a = np.array(pts)
        slope, icpt = np.polyfit(a[:, 0], a[:, 1], 1)
        resid = a[:, 1] - (slope * a[:, 0] + icpt)
        ratio = today[kind]["raw_best"] / b25[YAS]
        by[kind] = dict(session_ratio=float(ratio), predicted=float(slope * ratio + icpt), resid_sd=float(resid.std()),
                        circuits=len(pts), corr=float(np.corrcoef(a.T)[0, 1]), slope=float(slope), intercept=float(icpt))
    chosen = min(by, key=lambda k: by[k]["resid_sd"])
    return dict(chosen=chosen, by_session=by, prior=model["circuit"]["car_ratio"], **by[chosen])


def apply(model, log=print):
    """Return a copy of the model updated with this weekend's practice, or the model unchanged if none has run."""
    today = {k: t for k in PRACTICE if (t := session_today(k))}
    if not today:
        return model, None
    kinds = [k for k in PRACTICE if k in today]
    m = copy.deepcopy(model)
    hist = {k: _history(k) for k in kinds}
    lr_res, wl, yas_mk = long_run_residuals(kinds)
    links, impute = fit_links(m, kinds, hist, lr_res)
    cr = circuit_ratio(m, kinds, hist, today)
    c = m["circuit"]
    c["ref_lap_before_fp1"], c["car_ratio_before_fp1"] = c["ref_lap"], c["car_ratio"]
    c["car_ratio"] = cr["predicted"]
    c["ref_lap"] = c["ref_lap_2025"] * cr["predicted"]
    c["ref_lap_sd_pct"] = cr["resid_sd"] * 100
    racers = {d["number"] for d in m["drivers"]}
    code = {d["number"]: d["code"] for d in m["drivers"]}
    xs = {}
    for kind in kinds:
        res = centred_residuals(today[kind]["gap"], hist[kind][1], racers)   # reserves' laps are left out
        teams = today[kind]["teams"]
        for d in m["drivers"]:
            n = d["number"]
            if n in res:
                v, src = res[n], "own"
            else:   # a reserve drove this car, or a short run: stand in with the team-mate's run
                tm = [k for k in res if k != n and teams.get(k) == d["team"]]
                v, src = (impute[kind] * res[tm[0]], "mate") if tm else (0.0, "none")
            xs.setdefault(d["code"], {})[kind] = (float(v), src)
    shift = {}
    for key, lk in links.items():
        shift[key] = {cd: float(sum(cf * xs[cd][k][0] for cf, k in zip(lk["coef"], lk["sessions"]))) for cd in xs}
    # this weekend's long runs: the second step of the race link, and tire wear
    st = links["race"].get("long_run", dict(used=False, slope=0.0))
    lr_today = {code[n]: float(v) for n, v in lr_res.get(yas_mk, {}).items() if n in racers}
    lr_shift = {cd: st["slope"] * lr_today.get(cd, 0.0) for cd in xs}
    for cd in xs:
        shift["race"][cd] += lr_shift[cd]
    tyres = tyre_from_long_runs(m, wl, yas_mk)
    long_run = dict(link=st, today={cd: round(v, 3) for cd, v in lr_today.items()}, shift={cd: round(v, 3) for cd, v in lr_shift.items()},
                    sessions=wl.get(yas_mk, {}).get("sessions", []), weekends=len(wl) - (yas_mk in wl),
                    yas_slopes={c: dict(s_per_lap=v[0], laps=v[1]) for c, v in wl.get(yas_mk, {}).get("slope", {}).items()}, tyres=tyres)
    shifts = []
    for d in m["drivers"]:
        cd = d["code"]
        d["pace_before_practice"], d["quali_before_practice"] = d["pace"], d["quali"]
        d["pace"] += shift["race"][cd]; d["quali"] += shift["quali"][cd]
        shifts.append((cd, {k: [round(v, 3), s] for k, (v, s) in xs[cd].items()}, round(shift["race"][cd], 3), round(shift["quali"][cd], 3)))
    fr = math.sqrt(1 - links["race"]["r2"]); fq = math.sqrt(1 - links["quali"]["r2"])
    m["form"] = {k: v * fr for k, v in m["form"].items()}
    m["quali_form"] = {k: v * fq for k, v in m["quali_form"].items()}
    latest = today[kinds[-1]]
    m["practice_update"] = dict(sessions=kinds, today=today, fp1=today.get("Practice 1"), latest=latest, links=links,
                                impute=impute, x={cd: {k: v for k, v in d.items()} for cd, d in xs.items()}, shift=shift,
                                circuit=cr, form_scale=dict(race=fr, quali=fq), shifts=shifts, long_run=long_run)
    log(f"practice folded in ({', '.join(SHORT[k].upper() for k in kinds)}): ref lap {c['ref_lap_before_fp1']:.3f}s -> {c['ref_lap']:.3f}s "
        f"(ratio {cr['prior']:.4f} -> {cr['predicted']:.4f} from {cr['chosen']}); "
        + ", ".join(f"{k} r2 {v['r2']:.2f}" for k, v in links.items())
        + f"; long runs {'used' if st['used'] else 'not used'} (slope {st.get('fitted_slope', 0):.2f}, n {st.get('n', 0)}); "
        + "tires " + (", ".join(f"{c} {v['before']:.4f} -> {v['after']:.4f} %/lap" for c, v in tyres["compounds"].items() if v.get("used")) or "unchanged"))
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
        print("impute", pu["impute"])
        print({k: v for k, v in pu["circuit"].items() if k != "by_session"})
        for s in pu["shifts"]:
            print(s)
