"""Projections for the sessions before the race: fastest driver and lap time in FP1, FP2, FP3 and qualifying.

Who is fastest: per session type, each driver's gap to the session-best lap in every 2026 session of that
type, recency-weighted, with car and driver noise as observed; 200,000 draws give the odds of topping it.
Lap time: the best lap of the same session at Yas Marina in 2025, scaled by the median 2026/2025 ratio of
that session type at the most recent circuits run in both seasons."""
import json
import math
import os
from collections import defaultdict
from datetime import datetime, timedelta, timezone

import numpy as np

from . import openf1 as o, season

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "weekend.json")
YAS = 70
KINDS = ["Practice 1", "Practice 2", "Practice 3", "Qualifying"]
HALF_LIFE = 5.0
NOW = datetime.now(timezone.utc).isoformat()
# Abu Dhabi FP1: race drivers who hand their car to a reserve.
# Confirmed by team announcements (1-3 Dec 2026):
FP1_CONFIRMED_OUT = {"RUS": "Frederik Vesti", "HAD": "Ayumu Iwasa", "ALO": "Jak Crawford", "STR": "Stoffel Vandoorne"}
# Inferred from the rookie-session rule, and wrong: both drove in FP1. Kept only so the FP1 projection
# shown on the page is the one that was published before the session.
FP1_REQUIRED_OUT = {"HAM": "Ferrari reserve", "BEA": "Haas reserve"}
FP1_SIT_OUT = {**FP1_CONFIRMED_OUT, **FP1_REQUIRED_OUT}


def _sessions(year):
    return sorted(o.get("sessions", f"year={year}"), key=lambda s: s["date_start"])


def _best_times(session):
    """driver -> best lap (s) and the session-best lap. Qualifying: time in the last segment a driver ran,
    measured against the best of that segment."""
    res = o.get("session_result", f"session_key={session['session_key']}")
    times, gaps = {}, {}
    best = None
    for x in res:
        d = x.get("duration")
        if isinstance(d, list):
            g = x.get("gap_to_leader") or []
            seg = [(t, gg) for t, gg in zip(d, g) if isinstance(t, (int, float)) and isinstance(gg, (int, float))]
            if not seg:
                continue
            t, gg = seg[-1]
            times[x["driver_number"]] = t
            gaps[x["driver_number"]] = gg / (t - gg) * 100 if t - gg > 0 else None
            if x.get("position") == 1:
                best = t
        elif isinstance(d, (int, float)) and d > 30:
            times[x["driver_number"]] = d
    top = next((x["driver_number"] for x in res if x.get("position") == 1 and x["driver_number"] in times), None)
    if best is None and times:
        best = min(times.values())
    if not gaps:
        gaps = {n: (t - best) / best * 100 for n, t in times.items()}
        top = min(times, key=times.get) if times else None
    return times, gaps, best, top


def _fit(obs, teams, n_sessions, entry, clip=1.2, w=None):
    """obs: driver -> [(session idx, gap%)]. Returns per-driver mean gap and the team / driver noise.
    w: weight of each session index; by default recency over n_sessions."""
    if w is None:
        w = [0.5 ** ((n_sessions - 1 - i) / HALF_LIFE) for i in range(n_sessions)]

    def rmean(v):
        x = np.array([b for _, b in v]); ww = np.array([w[a] for a, _ in v])
        order = np.argsort(x); c = np.cumsum(ww[order]) / ww.sum()
        med = x[order][np.searchsorted(c, 0.5)]
        xc = np.clip(x, med - clip, med + clip)
        return float((xc * ww).sum() / ww.sum()), float(ww.sum()), xc

    t_obs = defaultdict(list)
    for n, v in obs.items():
        for i, g in v:
            t_obs[teams[i].get(n)].append((i, g))
    t_mu = {t: rmean(v)[0] for t, v in t_obs.items() if t and v}
    mu, resid = {}, defaultdict(dict)
    for n, team in entry.items():
        v = obs.get(n, [])
        tm = t_mu.get(team, float(np.median(list(t_mu.values()))) if t_mu else 1.0)
        if v:
            m, ws, xc = rmean(v)
            mu[n] = (m * ws + tm * 1.5) / (ws + 1.5)
            for (i, _), xv in zip(v, xc):
                resid[i][n] = xv - m
        else:
            mu[n] = tm
    s_list, d_list = [], []
    for i, rr in resid.items():
        by = defaultdict(list)
        for n, v in rr.items():
            by[teams[i].get(n)].append(v)
        for v in by.values():
            if len(v) == 2:
                s_list.append((v[0] + v[1]) / 2); d_list.append((v[0] - v[1]) / 2)
    if len(s_list) < 8:
        return mu, 0.35, 0.40
    return mu, float(np.sqrt(max(np.var(s_list) - np.var(d_list), 0.01))), float(np.sqrt(2 * np.var(d_list)))


def _odds(mu, team_sd, driver_sd, entry, exclude=(), draws=200000, seed=5):
    rng = np.random.default_rng(seed)
    nums = [n for n in entry if n not in exclude]
    teams = sorted({entry[n] for n in nums})
    ti = np.array([teams.index(entry[n]) for n in nums])
    g = np.array([mu[n] for n in nums])[None, :] + rng.normal(0, team_sd, (draws, len(teams)))[:, ti] + rng.normal(0, driver_sd, (draws, len(nums)))
    top = np.bincount(g.argmin(1), minlength=len(nums)) / draws
    return dict(zip(nums, top.tolist()))


Z80 = 1.2816   # half-width of an 80% interval, in standard deviations


_SPREAD = {}


def spread_slope(kind):
    """How spread out actual gaps are relative to the projected ones, walk-forward over 2026 sessions of this type
    (actual centred gap regressed on projected centred gap). Below 1 means the projections are too spread out."""
    if kind in _SPREAD:
        return _SPREAD[kind]
    done = []
    for s in _sessions(2026):
        if s["session_name"] == kind and s["circuit_key"] != YAS and s["date_start"] < "2026-12-04":
            t, g, b, top = _best_times(s)
            if len(t) >= 15:
                done.append(dict(g=g, teams={d["driver_number"]: d["team_name"] for d in o.get("drivers", f"session_key={s['session_key']}")}))
    clip = 1.0 if kind == "Qualifying" else 1.2
    slopes = []
    for i in range(6, len(done)):
        obs = defaultdict(list)
        for j, x in enumerate(done[:i]):
            for n, v in x["g"].items():
                if v is not None:
                    obs[n].append((j, v))
        ent = {n: t for n, t in done[i]["teams"].items() if done[i]["g"].get(n) is not None}
        mu, _, _ = _fit(obs, [x["teams"] for x in done[:i]], i, ent, clip)
        ks = [n for n in ent if n in mu]
        x = np.array([mu[n] for n in ks]); y = np.array([done[i]["g"][n] for n in ks])
        x, y = x - np.median(x), y - np.median(y)
        m = np.abs(y - x) < 1.5
        slopes.append(float(np.polyfit(x[m], y[m], 1)[0]))
    _SPREAD[kind] = dict(slope=float(np.clip(np.mean(slopes), 0.7, 1.0)), sessions=len(slopes), by_session=[round(v, 3) for v in slopes])
    return _SPREAD[kind]


def compress(mu, k):
    med = float(np.median(list(mu.values())))
    return {n: med + k * (v - med) for n, v in mu.items()}


def _has_result(session):
    return len(o.get("session_result", f"session_key={session['session_key']}")) >= 15


def _ratio_change_sd(kind, base):
    """How much the best-lap ratio between two session types at the same circuit moves from one year to the
    next (2025 to 2026, every circuit that ran both), as a standard deviation: the honest error of using
    last years' Yas Marina ratio for this year."""
    def ratios(year):
        by = defaultdict(dict)
        for s in _sessions(year):
            if s["session_name"] in (kind, base):
                b = _best_times(s)[2]
                if b:
                    by[s["circuit_key"]][s["session_name"]] = b
        return {c: v[kind] / v[base] for c, v in by.items() if kind in v and base in v}
    r26, r25 = ratios(2026), ratios(2025)
    ch = np.array([r26[c] - r25[c] for c in r26 if c in r25 and c != YAS])
    med = np.median(ch); mad = np.median(np.abs(ch - med)) * 1.4826
    ch = ch[np.abs(ch - med) <= 3 * mad]          # wet or red-flagged sessions
    return float(ch.std())


def _yas_ratio(kind, base):
    """Best lap of one session divided by the best lap of an earlier one, at Yas Marina 2023-25."""
    out = []
    for yr in (2023, 2024, 2025):
        b = {}
        for s in _sessions(yr):
            if s["circuit_key"] == YAS and s["session_name"] in (base, kind):
                b[s["session_name"]] = _best_times(s)[2]
        if b.get(base) and b.get(kind):
            out.append(b[kind] / b[base])
    return out


def _yas_ratio_to_fp1(kind):
    """Best lap of a session divided by FP1's best lap, at Yas Marina 2023-25."""
    out = []
    for yr in (2023, 2024, 2025):
        b = {}
        for s in _sessions(yr):
            if s["circuit_key"] == YAS and s["session_name"] in ("Practice 1", kind):
                b[s["session_name"]] = _best_times(s)[2]
        if b.get("Practice 1") and b.get(kind):
            out.append(b[kind] / b["Practice 1"])
    return out


def build(log=print):
    from . import practice
    from .run import MODEL
    with open(MODEL) as f:
        base_model = json.load(f)
    _, pu = practice.apply(base_model, log=lambda *_: None)
    s26, s25 = _sessions(2026), _sessions(2025)
    last_race = [s for s in s26 if s["session_name"] == "Race" and s["date_start"] < NOW and o.get("laps", f"session_key={s['session_key']}")][-1]
    entry_d = {d["driver_number"]: d for d in o.get("drivers", f"session_key={last_race['session_key']}")}
    entry = {n: d["team_name"] for n, d in entry_d.items()}
    code = {n: d["name_acronym"] for n, d in entry_d.items()}
    out = dict(generated=NOW, sessions=[])
    for kind in KINDS:
        done = []
        for s in s26:
            if s["session_name"] != kind or s["date_start"] > NOW or s["circuit_key"] == YAS:
                continue   # history only: this weekend's own sessions are folded in by practice.py
            times, gaps, best, top = _best_times(s)
            if len(times) < 15:
                continue
            teams = {d["driver_number"]: d["team_name"] for d in o.get("drivers", f"session_key={s['session_key']}")}
            done.append(dict(s=s, times=times, gaps=gaps, best=best, teams=teams, top=top))
        n = len(done)
        teams = [x["teams"] for x in done]
        # sprint qualifying: extra evidence for qualifying, at the weight the walk-forward test chose
        extra = []
        k_sq = season.weights()["sprint_quali"] if kind == "Qualifying" else 0.0
        if k_sq > 0:
            for s in s26:
                if s["session_name"] == "Sprint Qualifying" and s["date_start"] < NOW:
                    t_, g_, _, _ = _best_times(s)
                    if len(t_) >= 15:
                        extra.append(dict(gaps=g_, gp=sum(1 for x in done if x["s"]["date_start"] < s["date_start"]),
                                          teams={d["driver_number"]: d["team_name"] for d in o.get("drivers", f"session_key={s['session_key']}")}))
        teams = teams + [x["teams"] for x in extra]

        def observations(upto):
            obs = defaultdict(list)
            for i, x in enumerate(done[:upto]):
                for num, g in x["gaps"].items():
                    if g is not None and num in x["teams"]:
                        obs[num].append((i, g))
            for e, x in enumerate(extra):
                if x["gp"] < upto:   # earlier weekends only (the weekend being predicted is index upto)
                    for num, g in x["gaps"].items():
                        if g is not None and num in x["teams"]:
                            obs[num].append((n + e, g))
            return obs

        def weights(upto):
            return ([0.5 ** ((upto - 1 - i) / HALF_LIFE) if i < upto else 0.0 for i in range(n)]
                    + [k_sq * 0.5 ** ((upto - 1 - (x["gp"] - 0.5)) / HALF_LIFE) if x["gp"] < upto else 0.0 for x in extra])

        clip = 1.0 if kind == "Qualifying" else 1.2   # qualifying uses the same setting as the grid model
        mu, tsd, dsd = _fit(observations(n), teams, n, entry, clip, weights(n))
        exclude = [num for num, c in code.items() if kind == "Practice 1" and c in FP1_SIT_OUT]
        odds = _odds(mu, tsd, dsd, entry, exclude)
        odds_all = _odds(mu, tsd, dsd, entry)
        # walk-forward check: predict each past session from the ones before it
        fav_hit, fav_p, p_actual, k, top2, top3 = 0, 0.0, 0.0, 0, 0, 0
        fav_p_c, p_actual_c, fav_hit_c = 0.0, 0.0, 0
        for i in range(6, n):
            ent = {num: t for num, t in done[i]["teams"].items() if num in done[i]["gaps"] and done[i]["gaps"][num] is not None}
            m2, t2, d2 = _fit(observations(i), teams, i, ent, clip, weights(i))
            od = _odds(m2, t2, d2, ent, draws=20000, seed=i)
            actual = done[i]["top"]
            fav = max(od, key=od.get)
            rank = sorted(od, key=od.get, reverse=True)
            top2 += actual in rank[:2]; top3 += actual in rank[:3]
            fav_hit += fav == actual; fav_p += od[fav]; p_actual += od.get(actual, 0.0); k += 1
            odc = _odds(compress(m2, spread_slope(kind)["slope"]), t2, d2, ent, draws=20000, seed=i)
            favc = max(odc, key=odc.get); fav_p_c += odc[favc]; p_actual_c += odc.get(actual, 0.0); fav_hit_c += favc == actual
        # tally of who actually topped this session type in 2026
        tally = defaultdict(int)
        for x in done:
            tally[x["top"]] += 1
        names = {}
        for x in done:
            for d in o.get("drivers", f"session_key={x['s']['session_key']}"):
                names[d["driver_number"]] = d["name_acronym"]
        # lap time: Yas 2025 best of this session x median 2026/2025 ratio at shared circuits
        b25 = {}
        for s in s25:
            if s["session_name"] == kind:
                _, _, b, _ = _best_times(s)
                if b:
                    b25[s["circuit_key"]] = b
        ratios = [dict(circuit=x["s"]["circuit_short_name"], ratio=x["best"] / b25[x["s"]["circuit_key"]]) for x in done if x["s"]["circuit_key"] in b25]
        r_all = np.array([r["ratio"] for r in ratios])
        med = np.median(r_all)
        dry = [r for r in ratios if abs(r["ratio"] / med - 1) < 0.03]      # drop wet / disrupted sessions
        recent = np.array([r["ratio"] for r in dry[-8:]])
        ratio = float(np.median(recent))
        lo, hi = (float(np.percentile(recent, q)) for q in (25, 75))
        yas25 = b25.get(YAS)
        target = next((s for s in s26 if s["circuit_key"] == YAS and s["session_name"] == kind), None)
        local = None
        if target:
            hh, mm, _ = (int(v) for v in target["gmt_offset"].split(":"))
            local = (datetime.fromisoformat(target["date_start"]) + timedelta(hours=hh, minutes=mm)).strftime("%a %H:%M")
        before = dict(odds=[dict(code=code[num], p=round(p, 4)) for num, p in sorted(odds.items(), key=lambda kv: -kv[1])][:8],
                      time=yas25 * ratio if yas25 else None)
        actual, s_time, s_lo, s_hi, basis = None, None, None, None, None
        today = (pu or {}).get("today", {})
        if kind in today:
            fp = today[kind]
            actual = dict(result=fp["result"], laps=fp["laps"], best=fp["raw_best"])
        elif target and _has_result(target):
            t_, g_, b_, top_ = _best_times(target)
            dn = {d["driver_number"]: d["name_acronym"] for d in o.get("drivers", f"session_key={target['session_key']}")}
            actual = dict(result=[dict(pos=i + 1, code=dn.get(k), time=t_[k]) for i, k in enumerate(sorted(t_, key=t_.get))], best=b_)
        elif pu:
            key = {"Practice 2": "fp2", "Practice 3": "fp3", "Qualifying": "quali"}[kind]
            lk = pu["links"].get(key)
            if lk:
                mu = {num: v + pu["shift"][key].get(code[num], 0.0) for num, v in mu.items()}
                f = math.sqrt(1 - lk["r2"])
                tsd, dsd = tsd * f, dsd * f
                odds = _odds(mu, tsd, dsd, entry)
            base_kind = [k_ for k_ in pu["sessions"] if KINDS.index(k_) < KINDS.index(kind)][-1]
            rs = _yas_ratio(kind, base_kind)
            if rs:
                sd = _ratio_change_sd(kind, base_kind)
                fb, r_ = today[base_kind]["raw_best"], float(np.median(rs))
                s_time, s_lo, s_hi = fb * r_, fb * (r_ - Z80 * sd), fb * (r_ + Z80 * sd)
                basis = dict(base=base_kind, base_best=fb, yas_ratios=[float(x) for x in rs], ratio=r_, sd=sd)
        ranked = sorted(odds.items(), key=lambda kv: -kv[1])
        out["sessions"].append(dict(before=before, actual=actual, updated=bool(pu and kind != "Practice 1"),
            kind=kind, start_utc=target["date_start"] if target else None, start_local=local, sessions_2026=n,
            sprint_qualifying=dict(sessions=len(extra), weight=k_sq) if kind == "Qualifying" else None,
            odds=[dict(code=code[num], team=entry[num], p=round(p, 4), gap=round(mu[num], 3)) for num, p in ranked],
            odds_full_entry=[dict(code=code[num], p=round(p, 4)) for num, p in sorted(odds_all.items(), key=lambda kv: -kv[1])][:8],
            excluded=[code[num] for num in exclude], team_sd=tsd, driver_sd=dsd,
            gap_all={code[num]: round(v, 3) for num, v in mu.items()},   # expected % gap to the session best, every entrant
            tally=sorted(([names.get(num, str(num)), c] for num, c in tally.items()), key=lambda kv: -kv[1]),
            backtest=dict(sessions=k, favorite_hits=int(fav_hit), top2_hits=int(top2), top3_hits=int(top3),
                          favorite_hit_rate=fav_hit / k if k else None, favorite_mean_p=fav_p / k if k else None,
                          mean_p_actual=p_actual / k if k else None,
                          compressed=dict(favorite_hits=int(fav_hit_c), favorite_mean_p=fav_p_c / k if k else None, mean_p_actual=p_actual_c / k if k else None)),
            confirmed_out=[c for c in FP1_CONFIRMED_OUT] if kind == "Practice 1" else [],
            required_out=[c for c in FP1_REQUIRED_OUT] if kind == "Practice 1" else [],
            yas_2025_best=yas25, ratio=ratio, ratio_iqr=[lo, hi], ratio_circuits=dry[-8:], dropped=len(ratios) - len(dry),
            time=s_time if s_time else (yas25 * ratio if yas25 else None),
            time_lo=s_lo if s_time else (yas25 * lo if yas25 else None),
            time_hi=s_hi if s_time else (yas25 * hi if yas25 else None), time_basis=basis,
            range_kind="80% interval" if s_time else "middle half of 8 circuits",
        ))
        s = out["sessions"][-1]
        fmt = lambda t: f"{int(t // 60)}:{t % 60:06.3f}" if t else "n/a"
        log(f"{kind:<11} n={n} top: " + ", ".join(f"{x['code']} {x['p']:.1%}" for x in s["odds"][:5]) + f" | time {fmt(s['time'])} ({fmt(s['time_lo'])}-{fmt(s['time_hi'])}) "
            f"yas25 {fmt(yas25)} x{ratio:.4f} | backtest fav hit {s['backtest']['favorite_hit_rate']} mean p {s['backtest']['favorite_mean_p']} | tally {s['tally'][:5]}")
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    return out


if __name__ == "__main__":
    build()
